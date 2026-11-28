"""Paired common-source migration for the speed-vNext protected-replay A/B test.

The control and treatment are constructed together from one immutable smoke-final
checkpoint. A single historical evidence pass creates one policy-neutral episode archive;
both arm bundles receive deep copies of that exact state. The active future-retention policy
lives only in each target continuation config.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from tmrl_speedrun.distributed_migration import (
    DistributedMigrationBundle,
    DistributedMigrationError,
)
from tmrl_speedrun.elite_replay import (
    ELITE_TOP_K_SUCCESS_POLICY,
    FIFO_SUCCESS_POLICY,
)

ReplayABArm = Literal["fifo_control", "elite_treatment"]

SOURCE_CHECKPOINT_SHA256 = "12cb61caac10ad25f44982ca668863c2311505f3f0541b4a19e44824b8445342"
SOURCE_CHECKPOINT_BYTES = 10_421_947
SOURCE_CONTINUATION_IDENTITY_SHA256 = (
    "78776523c4b7994a9ea799d203298a30d7ebdff498fe60ddd621a0f1ada6ced3"
)
SOURCE_ROOT_CHECKPOINT_SHA256 = "56389333ef994eb451708d6daf052c78a4044620003a5d85eb4aeddbcce0e55a"
SOURCE_MIGRATION_BUNDLE_SHA256 = "905a9f4b7d56441cce046821e6f43634a4850b9035cfc5279ecc81d84317971f"
SOURCE_ENVIRONMENT_STEPS = 1_245_477
SOURCE_TRAINING_UPDATES = 1_245_445
SOURCE_TRANSITION_SHA256 = "8a8636c4f014c1fe077c6d52ff0cf159f928afdd0c40ae45beb41e0c3bec82c3"
SOURCE_RUN_ID = "tmrl-qrsac-speed-vnext-vnext-smoke-20260827-2131-a7c4"
SOURCE_LINEAGE_ID = "tmrl-qrsac-speed-vnext-lineage-v1"
SOURCE_START_ENVIRONMENT_STEPS = 1_240_477
SOURCE_START_TRAINING_UPDATES = 1_240_445
SOURCE_CHAIN_ANCHOR_SHA256 = "874273e82df99ddaadf4f721dc0cb55704a0f8c1ac6ceb8ac588327d02593b69"

SOURCE_EVENTS_SHA256 = "711fabd026a2c00f06acfa1ed28bc5aaa61157ed524678123c0901b51afcc7b2"
SOURCE_EVENTS_BYTES = 19_838_864
SOURCE_EVENTS_LINES = 5_021
SOURCE_EVENTS_ROLLING_SHA256 = "8555e72b5669749426d73bbad04f4b36de8896d85ba7f8489f89cf92e72a6a64"
SOURCE_TRANSITION_LINK_AUDIT_SHA256 = (
    "0d9ab0c703b9f2edad002d3ab4df63e723a339758f381e00fc2ec42c349d808e"
)

SOURCE_COLLECTOR_JOURNAL_SHA256 = "5c95b885857a5f1bcf9923230ae0e3fde1ca910674a64e38027285bdac1fc8e9"
SOURCE_COLLECTOR_RECORD_SHA256 = "16f196d8f27958611cd47206d5cfc1e7f2e6a3d9427d3110c482cd2c823a3bcc"
SOURCE_COLLECTOR_SAMPLES = 5_002
SOURCE_COLLECTOR_REQUIRED_ACTOR_REVISION = 249
SOURCE_COLLECTOR_STATE_SHA256 = "ebf6930df4dc709c206bcb90d5338075dea89880bd9268e1927dd9018613b887"
SOURCE_COLLECTOR_STATE_BYTES = 5_056
SOURCE_LEARNER_GPU_STATE_SHA256 = "147b3df85ae4e8bdd1e89930b69887c2665a5f50b2245fac65ead4f6b49af18e"
SOURCE_LEARNER_GPU_STATE_BYTES = 16
SOURCE_MAIN_REPLAY_RNG_SHA256 = "1f455ec68403d8dfe60268bcded365ea1bd1c12ac4527f5097b94923e94a6aa9"
SOURCE_PROTECTED_REPLAY_RNG_SHA256 = (
    "a72ce3694bf181eea1ca26ae68484faccd4dd6b7049b050c53f7248128569487"
)

CONTROL_CONFIG_SHA256 = "5575c9fc5f9b15e78fe8dce21ab26a62635bfa0deee8f88d2498bb2ab102c682"
TREATMENT_CONFIG_SHA256 = "e4f2342a5b0c77178b285ec4e2c458663aa00979225672a1f06de7c8fd28b1ca"
CONTROL_IDENTITY_SHA256 = "fb3432a5ec1822bc5bcbea08c0f9f48eac595c9ebe118575b93af85132cf8b5b"
TREATMENT_IDENTITY_SHA256 = "ecb26e82a280d6bf1154338d0a6f5175f59d124bebbd02be10c92dc7b3203c64"
CONTROL_LINEAGE_ID = "tmrl-qrsac-speed-vnext-fifo-control-lineage-v1"
TREATMENT_LINEAGE_ID = "tmrl-qrsac-speed-vnext-elite-replay-v1-lineage-v1"

_SOURCE_COMPONENT_DIGESTS = {
    "payload": "0e1c54bea27d019ca64ea3428b5ab3717f9c3a1626b55caa3e310c561d12bbf4",
    "learner": "81b45f8e55cfabb69d34f848a1f350062fe2bf548a84c3fd58c43729681539dd",
    "replay": "4f00d9baa96bd91254dfdba53f4247a15e4cbda2ee22c69691da6a7019500738",
    "protected_v1": "dcc28f9d7ed62fe22b3ef3873d993031803d8e1929a00369f6bdcd25630dbdca",
    "n_step": "b206e91bc9abd8cfdb9fbf0f941ec22cd9b6474dfe7c2fec69a0011dc72e9652",
    "counters": "3bd577b46c3f4273a19483ec774ec1559ffa149d8d8e3ffd4ec4ea026ae0700c",
    "achievements": "5ac847c89289d0ba696b89a460cdb61fd522d0c132592eb7b61d8346ef1af7dc",
    "normalization": "8e854ae3b9f9c5d420f0e143f987cbac9b10906238e60dab80355e8c3d96bbb3",
    "environment_state": "9034ac962869a6910e486403434248819f3c76905fa57388a0186c0079e2fb98",
    "lineage": "e6c50419632e7bf22f4cf8d2ad92ad6b6a85836b608292de2da3dbcec35ff7b9",
    "status": "191642eea64a0864c95b4c88ece9895a597d5d14b55eab5a86ca972f676fe10d",
    "parameter_change": "f6eef6d88185db1cde3edba57f349ebe97a13cc0d8f544a911c72a66ca5f57ce",
    "distributed_runtime": "0963aba83918a18561a46b1d045321a6ff4844262f75eb4eea1c27fbacc15213",
    "actor": "289922ac032511464b38a3b99695643bbc6e84553f532c26bc0fa83a65d3d68b",
    "critic": "8896c925cbc280863e85d1bf74fccdaccdffbb4e337e7dc9de3fb1a3e34d8baa",
    "target_critic": "ec02981a48f2fd6594262107a6be23e3039dee26e9379416478444fcc70d9eaa",
    "actor_optimizer": "1bd3ee4efd52b827cd8f60ff55ded1d1e46001ee359ceabff618c6591ea9cb85",
    "critic_optimizer": "5f781df332589defd5b9f7cfd21219b003542d18c52c626067afb609e38250c6",
    "alpha_optimizer": "f5211d12d532394ecf9f8cc7ce0f63d36e7616b9b3e8840199bbd27cdb1c7f93",
    "log_alpha": "b13bdf449126c612ce00787877f0c49dd3eee17a8895e35ba9f49b067983616a",
    "policy_guard": "cca5c147086be6cc7ca1762bccaf34f18ba98740b9144d1f6a0afd8c6361441f",
    "numpy_rng": "4767dbd8824ad41012c28db13e67ea8c9964456bd266e63893e51838aeec06de",
    "python_rng": "6e26a279b7c8c7c27a44c95c615eac7adec2284ca837e45ca7fe4ce03470f961",
    "torch_rng": "4b28d65239925c50c5917af60ffb058064a275eea5fda9672924712151c50564",
}


class ReplayABMigrationError(DistributedMigrationError):
    """Raised when the common-source A/B migration is not causally isolated."""


@dataclass(frozen=True, slots=True)
class ReplayABArmSpec:
    arm: ReplayABArm
    retention_policy: str
    config_sha256: str
    identity_sha256: str
    lineage_id: str


CONTROL_ARM = ReplayABArmSpec(
    "fifo_control",
    FIFO_SUCCESS_POLICY,
    CONTROL_CONFIG_SHA256,
    CONTROL_IDENTITY_SHA256,
    CONTROL_LINEAGE_ID,
)
TREATMENT_ARM = ReplayABArmSpec(
    "elite_treatment",
    ELITE_TOP_K_SUCCESS_POLICY,
    TREATMENT_CONFIG_SHA256,
    TREATMENT_IDENTITY_SHA256,
    TREATMENT_LINEAGE_ID,
)
_ARMS = {CONTROL_ARM.arm: CONTROL_ARM, TREATMENT_ARM.arm: TREATMENT_ARM}


@dataclass(frozen=True, slots=True)
class LegacyFinishEvidenceSpec:
    episode: int
    start_transition_id: int
    terminal_transition_id: int
    length: int
    finish_time_ms: int
    terminal_previous_sha256: str
    terminal_transition_sha256: str
    environment_line_number: int
    environment_line_sha256: str
    environment_rolling_sha256: str
    episode_line_number: int
    episode_line_sha256: str
    episode_rolling_sha256: str

    @property
    def episode_id(self) -> str:
        return f"{SOURCE_RUN_ID}:{self.terminal_transition_id}"


LEGACY_FINISHES: tuple[LegacyFinishEvidenceSpec, ...] = (
    LegacyFinishEvidenceSpec(
        1,
        1_240_478,
        1_241_557,
        1_080,
        54_550,
        "453b96715eba272740fe908c34c2c806f52f715019eac92fab41be481411b561",
        "f0a0df14645eac08a06216a1a7c7f10710a3286810fb8dbb56f62fe7756fba57",
        1_084,
        "edabbf1adc1fe15ff3c1fec9872c4c3e1118e24661cdcdcb9971787c4b8f6aa6",
        "af9a3e380878528ceb449cb995a25cb391a53f5d2d62f6612480a3d060893a96",
        1_085,
        "119c948428d1b1988258717d3d59bd2d56dcba39e73164fa56b8dd7d7d131218",
        "0ec9c682e592e13804237fe406dd77c8f324d84e20ac89d85f65b86416195f26",
    ),
    LegacyFinishEvidenceSpec(
        2,
        1_241_558,
        1_242_617,
        1_060,
        53_830,
        "ee86c74b50006f5e6cf7e082a0ff002d3dec28a1fff2f5ef8851d055e58c6bb3",
        "4d451081d70989d45e1ed07b28879856e3196534b56fcc9cd2357b158606f9a3",
        2_147,
        "1fcd0d102dff17afc76bed778fba96bf76d40852116d84bc355f8dd6d2b0c0ed",
        "0aae2273ade706e42d83c468a7633a41258994c82bf7ce2eb54554291d8a2575",
        2_148,
        "ad7a2956062151cd8a2f05a75625f0ca348761e017e90d94ebb554ca5b20f965",
        "c8461e51f384a7bf9b7d6c2e4e4c782950252899c9961fe0a7cc9c341451b2f9",
    ),
    LegacyFinishEvidenceSpec(
        3,
        1_242_618,
        1_243_697,
        1_080,
        54_350,
        "9f126f298752805e6d561575b3e4f110b8c14b22e2839902cfe8475812e42a1a",
        "1cd693e6a39f50d9f38cd86fb839340090e7e7014156027c6951b67f70fd8a21",
        3_230,
        "a30e303fac0f0e3d803dd45d5948e463fd59826a2ce27ae9ff0c91f952c9539f",
        "746472a07c1626a6a58b46788806bcc0d331c86931fbbecb01a50e8a39caf1f1",
        3_231,
        "d095526dc62176407549182709bafc130ec247608fb46c58f752f3af063d43ad",
        "6275cb957e5043552b556f730607d7111a84ed1179ebc46c92cf8ea0eb955ee2",
    ),
)


@dataclass(frozen=True, slots=True)
class ReplayABMigrationPair:
    control: DistributedMigrationBundle
    treatment: DistributedMigrationBundle
    pair_audit: dict[str, Any]


def _json_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ReplayABMigrationError(f"{context} must be an object")
    return dict(value)


def _integer(value: Any, context: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ReplayABMigrationError(f"{context} must be an integer >= {minimum}")
    return int(value)


def _rolling_line_digests(lines: Sequence[bytes]) -> list[str]:
    result: list[str] = []
    previous = bytes(32)
    for line in lines:
        previous = hashlib.sha256(previous + struct.pack(">Q", len(line)) + line).digest()
        result.append(previous.hex())
    return result
