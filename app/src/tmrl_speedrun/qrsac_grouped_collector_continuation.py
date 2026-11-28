"""Prospective startup adapter for an explicitly admitted FULL continuation.

Not imported by any current launcher. The admission producer must independently
verify the full learner source, actual grouped RNG final pair and source proof.
This adapter installs that actual RNG in a NEW collector generation, never a
copied/reopened legacy journal. It requires the FULL final actor's first fresh
publication, not the lagging actor used by the last historical sampled action.

The existing collector's sampler / reservations / grouped WAL are reused. A
small explicit provenance-dispatch hook is required in the base policy BEFORE
this adapter can enable custody; until then it fails closed, without claiming
that runtime integration or historical run success has already happened.
"""

from __future__ import annotations

import hashlib
import re
import stat
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from tmrl_speedrun import distributed_collector as shared
from tmrl_speedrun.async_ipc import ActorSnapshotMetadata, canonical_json_bytes
from tmrl_speedrun.config import ProjectConfig
from tmrl_speedrun.distributed_collector import (
    CollectorNotReady,
    CollectorPolicySample,
    DistributedCollectorError,
    DistributedCollectorPolicy,
)
from tmrl_speedrun.distributed_migration import (
    TARGET_TRUNCATION_BRANCH_KIND,
    DistributedMigrationBundle,
    state_digest,
)

PROVENANCE_KIND = "tmrl_grouped_rng_full_continuation_source_v1"
ADMISSION_KIND = "tmrl_qrsac_grouped_incident_bounded_continuation_admission_v1"
SUCCESSOR_ADMISSION_KIND = "tmrl_qrsac_grouped_successor_bounded_continuation_admission_v1"
PROVENANCE_HOOK_VERSION = 1


def _digest(value: Any, label: str) -> str:
    if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise DistributedCollectorError(label + " must be lowercase SHA-256")
    return value


def _integer(value: Any, label: str) -> int:
    if type(value) is not int or not 0 <= value < 10**20 - 1:
        raise DistributedCollectorError(label + " must be a bounded exact integer")
    return value


@dataclass(frozen=True, slots=True)
class GroupedCollectorContinuationBoundary:
    """Strongly typed output of the separate full-source admission verifier.

    Construction alone does NOT verify external files or grant training scope.
    The next launcher must obtain this object from its independent admission
    loader, pin its source proof, and provide a fresh verified physical race.
    Original migration parent and admitted resume checkpoint remain distinct.
    """

    identity_sha256: str
    config_sha256: str
    bundle_sha256: str
    original_parent_checkpoint_sha256: str
    source_checkpoint_sha256: str
    source_core_state_sha256: str
    source_actor_sha256: str
    source_transition_sha256: str
    source_transition_id: int
    source_training_updates: int
    source_actor_revision: int
    actual_sample_counter: int
    generator_state: bytes
    generator_state_sha256: str
    last_sampled_actor: ActorSnapshotMetadata
    custody_final_sha256: str | None
    custody_physical_final_sha256: str | None
    custody_storage_sha256: str | None
    source_proof_sha256: str
    source_proof_kind: str
    source_production_run_success: bool
    source_run_id: str
    target_run_id: str
    source_lineage_id: str
    target_collector_root: Path
    target_collector_rng_root: Path
    target_grouped_custody_root: Path
    source_profile_case: str | None = None
    source_custody: bytes | None = None
    initial_preparation: bytes | None = None
    grouped_custody_max_total_bytes: int = 512 * 1024 * 1024
    bounded_dose_provenance: bytes | None = None

    def __post_init__(self) -> None:
        from tmrl_speedrun import qrsac_grouped_successor_continuation_admission as admission

        explicit = self.source_profile_case is not None
        profile = admission.resolve_source_profile(self.source_profile_case)
        custody = (admission._decode(self.source_custody)
                   if self.source_custody is not None else None)
        preparation = (admission._decode(self.initial_preparation)
                       if self.initial_preparation is not None else None)
        legacy = (explicit and custody is not None
                  and custody.get("kind") == "legacy_collector_rng_v2_donor")
        self._validate_custody_budget()
        for item in fields(self):
            if item.name.endswith("sha256"):
                if legacy and item.name in {
                    "custody_final_sha256", "custody_physical_final_sha256",
                    "custody_storage_sha256",
                } and getattr(self, item.name) is None:
                    continue
                _digest(getattr(self, item.name), item.name)
        for name in ("source_transition_id", "source_training_updates",
                     "source_actor_revision", "actual_sample_counter"):
            _integer(getattr(self, name), name)
        if self.source_actor_revision >= 10**12 - 1:
            raise DistributedCollectorError("first resumed actor revision cannot fit its schema")
        if type(self.generator_state) is not bytes or not 0 < len(self.generator_state) <= 65536:
            raise DistributedCollectorError(
                "actual generator state must be bounded immutable bytes"
            )
        if hashlib.sha256(self.generator_state).hexdigest() != self.generator_state_sha256:
            raise DistributedCollectorError("actual generator state differs from its admitted pin")
        if type(self.last_sampled_actor) is not ActorSnapshotMetadata:
            raise DistributedCollectorError("last sampled actor must be typed custody provenance")
        actor = self.last_sampled_actor
        if (actor.continuation_identity_sha256 != self.identity_sha256
                or actor.actor_revision > self.source_actor_revision
                or actor.source_transition_id > self.source_transition_id
                or actor.source_training_updates > self.source_training_updates):
            raise DistributedCollectorError("last sampled actor exceeds the FULL source boundary")
        if self.source_proof_kind not in {ADMISSION_KIND, SUCCESSOR_ADMISSION_KIND}:
            raise DistributedCollectorError("old diagnostic evidence is not continuation admission")
        if explicit:
            if self.source_proof_kind != SUCCESSOR_ADMISSION_KIND:
                raise DistributedCollectorError("registered source requires successor admission")
            for actual, expected in (
                (self.identity_sha256, profile.identity_sha256),
                (self.config_sha256, profile.config_sha256),
                (self.bundle_sha256, profile.bundle_sha256),
                (self.original_parent_checkpoint_sha256, profile.parent_sha256),
                (self.source_run_id, profile.run_id), (self.source_lineage_id, profile.lineage_id),
            ):
                if actual != expected:
                    raise DistributedCollectorError("registered continuation profile differs")
            source = {
                "checkpoint_sha256": self.source_checkpoint_sha256,
                "core_sha256": self.source_core_state_sha256,
                "actor_sha256": self.source_actor_sha256,
                "transition_id": self.source_transition_id,
                "training_updates": self.source_training_updates,
                "transition_sha256": self.source_transition_sha256,
                "actor_revision": self.source_actor_revision,
                "service_generation": 1, "actual_sample_counter": self.actual_sample_counter,
                "generator_state_sha256": self.generator_state_sha256,
                "last_sampled_actor": self.last_sampled_actor.to_payload(),
            }
            if legacy:
                admission.validate_legacy_source_custody(custody, source, profile)
            elif custody != {"kind": "grouped_rng_v2_final_pair"}:
                raise DistributedCollectorError("explicit actual donor custody is required")
            admission._validate_initial_preparation(preparation, source, profile)
        elif custody is not None or preparation is not None:
            raise DistributedCollectorError(
                "legacy boundary cannot hide new source/preparation fields"
            )
        expected_success = profile.source_production_run_success if explicit else False
        if self.source_production_run_success is not expected_success:
            raise DistributedCollectorError(
                "continuation must retain its actual registered source status"
            )
        for name in ("source_run_id", "target_run_id", "source_lineage_id"):
            value = getattr(self, name)
            if type(value) is not str or re.fullmatch(r"[A-Za-z0-9_.-]{1,256}", value) is None:
                raise DistributedCollectorError("continuation run/lineage identifier is malformed")
        if self.target_run_id != self.source_run_id:
            raise DistributedCollectorError("FULL resume must preserve the admitted logical run")
        for path in (self.target_collector_root, self.target_collector_rng_root,
                     self.target_grouped_custody_root):
            if not isinstance(path, Path) or not path.is_absolute() or ".." in path.parts:
                raise DistributedCollectorError("granted collector paths must be absolute Paths")
        if (self.target_collector_rng_root != self.target_collector_root / "collector-rng"
                or self.target_grouped_custody_root
                != self.target_collector_root / "collector-rng-grouped-v2"):
            raise DistributedCollectorError(
                "granted RNG roots must be exact canonical children of target collector"
            )

    def _validate_custody_budget(self) -> None:
        from tmrl_speedrun import qrsac_grouped_successor_continuation_admission as admission

        budget = self.grouped_custody_max_total_bytes
        if type(budget) is not int:
            raise DistributedCollectorError("grouped custody byte budget must be exact integer")
        encoded = self.bounded_dose_provenance
        if encoded is None:
            if budget != 512 * 1024 * 1024:
                raise DistributedCollectorError("legacy custody budget must remain512MiB")
            return
        if type(encoded) is not bytes or not 0 < len(encoded) <= 4096:
            raise DistributedCollectorError("bounded dose provenance requires canonical bytes")
        content = admission._decode(encoded)
        if (
            canonical_json_bytes(content) != encoded
            or set(content) != {"schema_version", "source_evidence_schema_version", "long_dose"}
            or type(content.get("schema_version")) is not int
            or content["schema_version"] != 4
            or self.source_profile_case is None
            or self.source_proof_kind != SUCCESSOR_ADMISSION_KIND
            or admission.transition_budget_for_content(content) != 250000
            or admission.grouped_custody_limit_for_content(content) != 8 * 1024 * 1024 * 1024
            or budget != 8 * 1024 * 1024 * 1024
        ):
            raise DistributedCollectorError("extended custody requires exact schema4 long dose")

    @property
    def first_actor_revision(self) -> int:
        return self.source_actor_revision + 1

    @property
    def initial_actor_sha256(self) -> str:
        if self.initial_preparation is None:
            return self.source_actor_sha256
        from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import _decode
        return str(_decode(self.initial_preparation)["initial_actor_sha256"])

    def provenance(self) -> dict[str, Any]:
        """New authenticated header content; no historical record is relabeled."""
        result = {
            "schema_version": 1, "kind": PROVENANCE_KIND, "legacy_bootstrap_only": False,
            "bundle_sha256": self.bundle_sha256,
            "parent_checkpoint_sha256": self.original_parent_checkpoint_sha256,
            "config_sha256": self.config_sha256, "identity_sha256": self.identity_sha256,
            "torch_version": "2.9.1+cpu",
            "sampler": "portable_qrsac_joint_residual_v1_batch1_float32_cpu",
            "observation_dim": 106,
            "source_checkpoint_sha256": self.source_checkpoint_sha256,
            "source_core_state_sha256": self.source_core_state_sha256,
            "source_actor_sha256": self.source_actor_sha256,
            "source_transition_id": self.source_transition_id,
            "source_transition_sha256": self.source_transition_sha256,
            "source_training_updates": self.source_training_updates,
            "source_actor_revision": self.source_actor_revision,
            "first_actor_revision": self.first_actor_revision,
            "actual_sample_counter": self.actual_sample_counter,
            "actual_generator_state_sha256": self.generator_state_sha256,
            "last_sampled_actor": self.last_sampled_actor.to_payload(),
            "last_sampled_actor_is_resume_actor": False,
            "custody_final_sha256": self.custody_final_sha256,
            "custody_physical_final_sha256": self.custody_physical_final_sha256,
            "custody_storage_sha256": self.custody_storage_sha256,
            "source_proof_sha256": self.source_proof_sha256,
            "source_proof_kind": self.source_proof_kind,
            "source_production_run_success": self.source_production_run_success,
            "source_run_id": self.source_run_id, "target_run_id": self.target_run_id,
            "source_lineage_id": self.source_lineage_id,
            "target_collector_root": str(self.target_collector_root),
            "target_collector_rng_root": str(self.target_collector_rng_root),
            "target_grouped_custody_root": str(self.target_grouped_custody_root),
            "unused_reservations_counted_as_actual_draws": False,
            "original_actor_freeze_restarted": False,
        }
        if self.source_profile_case is not None:
            from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import _decode
            result.update(
                schema_version=2, source_profile=self.source_profile_case,
                source_custody=(_decode(self.source_custody)
                                if self.source_custody is not None else None),
                initial_preparation=(_decode(self.initial_preparation)
                                     if self.initial_preparation is not None else None),
                initial_actor_sha256=self.initial_actor_sha256,
            )
        if self.bounded_dose_provenance is not None:
            from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import _decode
            self._validate_custody_budget()
            result.update(
                bounded_dose_provenance=_decode(self.bounded_dose_provenance),
                grouped_custody_max_total_bytes=self.grouped_custody_max_total_bytes,
            )
        return result


def _fresh_root(path: Path) -> None:
    if not isinstance(path, Path) or not path.is_absolute() or ".." in path.parts:
        raise DistributedCollectorError("continuation RNG root must be an absolute fresh Path")
    if path.exists() or path.is_symlink():
        raise DistributedCollectorError("continuation must not copy/reopen an existing RNG root")
    for parent in path.parents:
        if parent.is_symlink():
            raise DistributedCollectorError("continuation RNG parent is a filesystem alias")
        if not parent.exists():
            continue
        info = parent.lstat()
        if (not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise DistributedCollectorError("continuation RNG parent is a filesystem alias")


class GroupedContinuationCollectorPolicy(DistributedCollectorPolicy):
    """Fresh startup only; actual sampling stays in the existing policy."""

    def __init__(
        self, *, boundary: GroupedCollectorContinuationBoundary, config: ProjectConfig,
        bundle: DistributedMigrationBundle, bundle_sha256: str, config_sha256: str,
        rng_root: Path,
    ) -> None:
        if type(boundary) is not GroupedCollectorContinuationBoundary:
            raise DistributedCollectorError("exact admitted continuation boundary is required")
        if rng_root != boundary.target_collector_rng_root:
            raise DistributedCollectorError("collector RNG root differs from exact admitted target")
        from tmrl_speedrun.qrsac_grouped_successor_continuation_admission import (
            resolve_source_profile,
        )
        expected_kind = (TARGET_TRUNCATION_BRANCH_KIND if boundary.source_profile_case is None
                         else resolve_source_profile(boundary.source_profile_case).migration_kind)
        if (boundary.config_sha256 != _digest(config_sha256, "runtime config")
                or boundary.bundle_sha256 != _digest(bundle_sha256, "runtime bundle")
                or bundle.kind != expected_kind
                or bundle.provenance.get("parent_checkpoint_sha256")
                != boundary.original_parent_checkpoint_sha256
                or bundle.distributed_continuation_identity.get("sha256")
                != boundary.identity_sha256
                or shared._continuation_identity(config, observation_dim=106)
                != bundle.distributed_continuation_identity):
            raise DistributedCollectorError("continuation runtime/source identity mismatch")
        _fresh_root(rng_root)
        # Establish attempt ownership atomically; the legacy store's exist_ok
        # mkdir must not silently turn a precheck race into a shared RNG root.
        if not rng_root.parent.is_dir():
            raise DistributedCollectorError("continuation RNG parent must already exist")
        try:
            rng_root.mkdir(exist_ok=False)
        except OSError as exc:
            raise DistributedCollectorError(
                "could not exclusively create continuation RNG root"
            ) from exc
        self._continuation_boundary = boundary
        self._continuation_first_actor_applied = False
        super().__init__(config=config, bundle=bundle, bundle_sha256=bundle_sha256,
                         observation_dim=106, rng_root=rng_root, read_only_rng=False)
        # A fresh base initialization may inspect the ORIGINAL397b seed. No
        # actor was active and no sampling/reservations occurred. Replace that
        # seed with the independently verified LAST ACTUAL state atomically.
        with self._lock:
            if (self._restored_rng is not None or self._reservations is not None
                    or self._reserved_store is not None or self.actors.metrics().ready):
                raise DistributedCollectorError("continuation startup was already active/restored")
            state = self.torch.from_numpy(np.frombuffer(boundary.generator_state,
                                                       dtype=np.uint8).copy())
            probe = self.torch.Generator(device="cpu")
            probe.set_state(state.clone())
            self.generator.set_state(state.clone())
            if self._generator_bytes() != boundary.generator_state:
                raise DistributedCollectorError("continuation generator installation changed state")
            self._sample_counter = boundary.actual_sample_counter
            self._branch_rebind = None
            self._required_actor = None

    @property
    def continuation_boundary(self) -> GroupedCollectorContinuationBoundary:
        return self._continuation_boundary

    def _rng_custody_provenance(self) -> dict[str, Any]:
        # Prospective base hook. Old defaults must remain byte-identical.
        return self._continuation_boundary.provenance()

    def apply_actor(self, metadata: ActorSnapshotMetadata, payload: bytes) -> bool:
        with self._lock:
            if not self._continuation_first_actor_applied:
                source = self._continuation_boundary
                if (metadata.actor_revision != source.first_actor_revision
                        or metadata.source_transition_id != source.source_transition_id
                        or metadata.source_training_updates != source.source_training_updates
                        or metadata.continuation_identity_sha256 != source.identity_sha256):
                    raise DistributedCollectorError(
                        "first continuation publication is not FULL final"
                    )
                # The serialized blob SHA and tensor-tree digest are DIFFERENT
                # protocols. Reuse the strict portable safe decoder, then pin
                # the decoded weights before the shared apply can activate them.
                decoded = self.actors._decode_payload(metadata, payload)
                if state_digest(decoded) != source.initial_actor_sha256:
                    raise DistributedCollectorError(
                        "first continuation actor weights differ from FULL"
                    )
                applied = super().apply_actor(metadata, payload)
                if not applied:
                    raise DistributedCollectorError("FULL continuation actor did not initialize")
                self._required_actor = metadata
                self._continuation_first_actor_applied = True
                return True
            return super().apply_actor(metadata, payload)

    def ensure_ready(self) -> None:
        if not self._continuation_first_actor_applied:
            raise CollectorNotReady("continuation awaits the verified FULL final actor publication")
        super().ensure_ready()

    def enable_reserved_rng(self, *args: Any, **kwargs: Any) -> None:
        raise DistributedCollectorError("FULL continuation requires explicit fresh grouped custody")

    def enable_grouped_rng(
        self, root: str | Path, *, initial_transition_id: int,
        initial_transition_sha256: str, block_size: int = 16, capacity: int = 128,
        max_bytes: int | None = None,
    ) -> None:
        hook_version = getattr(DistributedCollectorPolicy,
                               "RNG_CUSTODY_PROVENANCE_HOOK_VERSION", None)
        if type(hook_version) is not int or hook_version != PROVENANCE_HOOK_VERSION:
            raise DistributedCollectorError("prospective shared provenance hook is not integrated")
        source = self._continuation_boundary
        source._validate_custody_budget()
        if max_bytes is None:
            # BackgroundCollector deliberately supplies no user-defined byte cap.
            # Select only the separately admitted boundary's strict budget here.
            max_bytes = source.grouped_custody_max_total_bytes
        if (type(initial_transition_id) is not int
                or initial_transition_id != source.source_transition_id
                or initial_transition_sha256 != source.source_transition_sha256
                or (block_size, capacity, max_bytes)
                != (16, 128, source.grouped_custody_max_total_bytes)
                or any(type(value) is not int for value in (block_size, capacity, max_bytes))):
            raise DistributedCollectorError(
                "continuation starting chain or custody bounds mismatch"
            )
        if Path(root) != source.target_grouped_custody_root:
            raise DistributedCollectorError(
                "grouped custody root differs from exact admitted target"
            )
        _fresh_root(Path(root))
        super().enable_grouped_rng(
            root, initial_transition_id=initial_transition_id,
            initial_transition_sha256=initial_transition_sha256, block_size=block_size,
            capacity=capacity, max_bytes=max_bytes,
        )

    def sample(
        self, observation: Sequence[float] | NDArray[np.floating[Any]],
    ) -> CollectorPolicySample:
        if self._reservations is None or self._rng_persistence_mode != "grouped_rng_v2":
            raise CollectorNotReady(
                "continuation cannot sample before fresh grouped custody is ready"
            )
        return super().sample(observation)
