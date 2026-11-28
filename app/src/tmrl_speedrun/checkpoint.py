"""Atomic latest/periodic/champion checkpoint storage with monotonic best protection."""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    kind: str
    path: str
    environment_steps: int
    training_updates: int
    best_progress_m: float | None = None
    finish_time_ms: int | None = None


def _atomic_bytes(path: Path, writer: Callable[[Path], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        writer(temporary)
        # Windows' CRT rejects fsync on a read-only descriptor; r+b is safe here because the
        # serializer has already closed the file and we do not modify its contents.
        with temporary.open("r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: str | Path, value: Any) -> None:
    target = Path(path)

    def write(temporary: Path) -> None:
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    _atomic_bytes(target, write)


class CheckpointManager:
    def __init__(
        self,
        root: str | Path,
        *,
        serializer: Callable[[Any, Path], None] | None = None,
        suffix: str = ".pkl",
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.serializer = serializer or self._pickle_serializer
        self.suffix = suffix
        self.manifest_path = self.root / "manifest.json"
        self.best_progress_m = -float("inf")
        self.best_time_ms = 2**63 - 1
        self.records: list[CheckpointRecord] = []
        self._load_manifest()

    @staticmethod
    def _pickle_serializer(value: Any, path: Path) -> None:
        with path.open("wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())

    @classmethod
    def for_torch(cls, root: str | Path) -> CheckpointManager:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for torch checkpoints") from exc

        def save(value: Any, path: Path) -> None:
            torch.save(value, path)

        return cls(root, serializer=save, suffix=".pt")

    def _load_manifest(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            progress = data.get("best_progress_m")
            finish_time = data.get("best_time_ms")
            self.best_progress_m = -float("inf") if progress is None else float(progress)
            self.best_time_ms = 2**63 - 1 if finish_time is None else int(finish_time)
            self.records = [CheckpointRecord(**item) for item in data.get("records", [])]
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(f"invalid checkpoint manifest {self.manifest_path}: {exc}") from exc

    def _write_manifest(self) -> None:
        atomic_json(
            self.manifest_path,
            {
                "schema_version": 1,
                "best_progress_m": None
                if self.best_progress_m == -float("inf")
                else self.best_progress_m,
                "best_time_ms": None
                if self.best_time_ms == 2**63 - 1
                else self.best_time_ms,
                "records": [asdict(record) for record in self.records[-200:]],
            },
        )

    def _save(self, filename: str, payload: Any, record: CheckpointRecord) -> Path:
        path = self.root / filename
        _atomic_bytes(path, lambda temporary: self.serializer(payload, temporary))
        self.records.append(record)
        self._write_manifest()
        return path

    def save_latest(
        self, payload: Any, *, environment_steps: int, training_updates: int
    ) -> Path:
        name = f"latest{self.suffix}"
        return self._save(
            name,
            payload,
            CheckpointRecord("latest", name, environment_steps, training_updates),
        )

    def seed_champion_thresholds(
        self, *, best_progress_m: float, best_time_ms: int | None
    ) -> None:
        """Carry monotonic champion thresholds into a new continuation run directory."""

        if self.records:
            raise RuntimeError("champion thresholds must be seeded before checkpoint writes")
        if best_progress_m < 0:
            raise ValueError("best_progress_m must be non-negative")
        if best_time_ms is not None and best_time_ms <= 0:
            raise ValueError("best_time_ms must be positive when provided")
        self.best_progress_m = best_progress_m
        self.best_time_ms = 2**63 - 1 if best_time_ms is None else best_time_ms

    def save_initial(
        self, payload: Any, *, environment_steps: int = 0, training_updates: int = 0
    ) -> Path:
        """Persist the immutable starting point for a fresh experiment."""

        name = f"initial{self.suffix}"
        return self._save(
            name,
            payload,
            CheckpointRecord("initial", name, environment_steps, training_updates),
        )

    def save_final(
        self, payload: Any, *, environment_steps: int, training_updates: int
    ) -> Path:
        """Persist the terminal state even for interrupted or failed runs."""

        name = f"final{self.suffix}"
        return self._save(
            name,
            payload,
            CheckpointRecord("final", name, environment_steps, training_updates),
        )

    def save_periodic(
        self,
        payload: Any,
        *,
        environment_steps: int,
        training_updates: int,
        keep: int | None = None,
    ) -> Path | None:
        """Save and rotate periodic snapshots.

        ``keep=None`` preserves the historical unlimited behavior for direct callers.
        ``keep=0`` explicitly disables periodic files.  Positive values retain only the newest
        periodic records; initial/final/latest/champion files are never considered for pruning.
        """

        if keep is not None and keep < 0:
            raise ValueError("periodic checkpoint retention must be non-negative")
        if keep == 0:
            return None
        name = f"step-{environment_steps:012d}{self.suffix}"
        path = self._save(
            name,
            payload,
            CheckpointRecord("periodic", name, environment_steps, training_updates),
        )
        if keep is not None:
            self._prune_periodic(keep)
        return path

    def _prune_periodic(self, keep: int) -> None:
        periodic = [record for record in self.records if record.kind == "periodic"]
        if len(periodic) <= keep:
            return
        retained = periodic[-keep:] if keep else []
        retained_paths = {record.path for record in retained}
        obsolete = periodic[: len(periodic) - keep] if keep else periodic
        for record in obsolete:
            # Records are generated locally, but a manifest is input on reload.  Never allow a
            # malformed manifest path to turn retention into deletion outside this run root.
            relative = Path(record.path)
            if relative.name != record.path or not record.path.startswith("step-"):
                raise RuntimeError(
                    f"refusing to prune unsafe periodic checkpoint path {record.path!r}"
                )
            if record.path not in retained_paths:
                (self.root / relative).unlink(missing_ok=True)
        obsolete_ids = {id(record) for record in obsolete}
        self.records = [record for record in self.records if id(record) not in obsolete_ids]
        self._write_manifest()

    def maybe_save_best_progress(
        self,
        payload: Any,
        *,
        progress_m: float,
        environment_steps: int,
        training_updates: int,
    ) -> Path | None:
        if progress_m <= self.best_progress_m:
            return None
        self.best_progress_m = progress_m
        name = f"best-progress{self.suffix}"
        return self._save(
            name,
            payload,
            CheckpointRecord(
                "best_progress",
                name,
                environment_steps,
                training_updates,
                best_progress_m=progress_m,
            ),
        )

    def maybe_save_best_time(
        self,
        payload: Any,
        *,
        finish_time_ms: int,
        environment_steps: int,
        training_updates: int,
    ) -> Path | None:
        if finish_time_ms <= 0:
            raise ValueError("finish_time_ms must be positive")
        if finish_time_ms >= self.best_time_ms:
            return None
        self.best_time_ms = finish_time_ms
        name = f"best-time{self.suffix}"
        return self._save(
            name,
            payload,
            CheckpointRecord(
                "best_time",
                name,
                environment_steps,
                training_updates,
                finish_time_ms=finish_time_ms,
            ),
        )
