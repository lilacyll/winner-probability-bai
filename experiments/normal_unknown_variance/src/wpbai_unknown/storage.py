from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


SCHEMA_VERSION = "normal_unknown_variance_public_artifacts_v2"
CHECKPOINT_SCHEMA_VERSION = "normal_unknown_variance_public_checkpoint_store_v2"
DEFAULT_CHECKPOINT_RETENTION = 3


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2, default=_json_default)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp.parquet", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_parquet(temporary, index=False)
        if not temporary.is_file():
            raise FileNotFoundError(f"Parquet writer did not create temporary file: {temporary}")
        with temporary.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_csv_gz(path: Path, frame: pd.DataFrame) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp.csv.gz", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False, compression="gzip")
        if not temporary.is_file():
            raise FileNotFoundError(f"CSV writer did not create temporary file: {temporary}")
        with temporary.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_jsonl_gz(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp.jsonl.gz", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            for row in rows:
                stream.write(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        default=_json_default,
                    )
                    + "\n"
                )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_json_gz(path: Path, payload: Any) -> None:
    """Atomically persist compact JSON under gzip compression."""

    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp.json.gz", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with gzip.open(temporary, "wt", encoding="utf-8") as stream:
            json.dump(
                payload,
                stream,
                ensure_ascii=False,
                separators=(",", ":"),
                default=_json_default,
            )
        with temporary.open("r+b") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def append_jsonl_gz(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=_json_default,
            )
            + "\n"
        )


class TrialRecorder:
    def __init__(self, root: Path, chunk_observations: int = 10_000) -> None:
        self.root = Path(root)
        self.chunk_observations = int(chunk_observations)
        self.raw_dir = self.root / "raw_samples"
        self.round_dir = self.root / "round_state_chunks"
        self.recovery_dir = self.root / "checkpoint_tails"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.round_dir.mkdir(parents=True, exist_ok=True)
        self.recovery_dir.mkdir(parents=True, exist_ok=True)
        self.raw_buffer: list[dict[str, Any]] = []
        self.round_buffer: list[dict[str, Any]] = []
        self.chunk_index = 0
        self.committed: list[dict[str, Any]] = []
        self._tail_cache: dict[str, Any] | None = None

    def append(
        self,
        raw_row: dict[str, Any],
        round_row: dict[str, Any],
        *,
        seal_if_full: bool = True,
    ) -> None:
        self.raw_buffer.append(dict(raw_row))
        self.round_buffer.append(dict(round_row))
        self._tail_cache = None
        if seal_if_full and len(self.raw_buffer) >= self.chunk_observations:
            self.seal_chunk()

    def replace_last_round(self, round_row: dict[str, Any]) -> None:
        if not self.round_buffer:
            raise RuntimeError("no uncommitted round row is available to replace")
        self.round_buffer[-1] = dict(round_row)
        self._tail_cache = None

    def maybe_seal(self) -> None:
        if len(self.raw_buffer) >= self.chunk_observations:
            self.seal_chunk()

    def seal_chunk(self) -> None:
        if not self.raw_buffer:
            return
        index = self.chunk_index
        raw_path = self.raw_dir / f"raw_{index:06d}.npz"
        round_path = self.round_dir / f"rounds_{index:06d}.parquet"
        raw_temp = raw_path.with_name(f".{raw_path.name}.{os.getpid()}.tmp.npz")
        np.savez_compressed(
            raw_temp,
            t=np.asarray([row["t"] for row in self.raw_buffer], dtype=np.int64),
            arm=np.asarray([row["observed_arm_t"] for row in self.raw_buffer], dtype=np.int16),
            pull_index=np.asarray([row["arm_pull_index"] for row in self.raw_buffer], dtype=np.int64),
            reward=np.asarray([row["reward"] for row in self.raw_buffer], dtype=np.float64),
        )
        os.replace(raw_temp, raw_path)
        atomic_parquet(round_path, pd.DataFrame(self.round_buffer))
        entry = {
            "chunk_index": index,
            "n_rows": len(self.raw_buffer),
            "t_first": int(self.raw_buffer[0]["t"]),
            "t_last": int(self.raw_buffer[-1]["t"]),
            "raw_path": str(raw_path.relative_to(self.root)),
            "round_path": str(round_path.relative_to(self.root)),
            "raw_sha256": sha256_file(raw_path),
            "round_sha256": sha256_file(round_path),
        }
        self.committed.append(entry)
        atomic_json(self.root / "chunk_manifest.json", {"schema_version": SCHEMA_VERSION, "chunks": self.committed})
        self.raw_buffer.clear()
        self.round_buffer.clear()
        self._tail_cache = None
        self.chunk_index += 1

    def _persist_recovery_tail(self) -> dict[str, Any] | None:
        if not self.raw_buffer:
            return None
        if len(self.raw_buffer) != len(self.round_buffer):
            raise RuntimeError("raw and round recovery tails have different lengths")
        if self._tail_cache is not None:
            return dict(self._tail_cache)
        first_t = int(self.raw_buffer[0]["t"])
        last_t = int(self.raw_buffer[-1]["t"])
        stem = f"tail_{self.chunk_index:06d}_{first_t:012d}_{last_t:012d}"

        descriptor, raw_temp_name = tempfile.mkstemp(
            prefix=f".{stem}.", suffix=".tmp.npz", dir=self.recovery_dir
        )
        os.close(descriptor)
        raw_temp = Path(raw_temp_name)
        try:
            np.savez_compressed(
                raw_temp,
                t=np.asarray([row["t"] for row in self.raw_buffer], dtype=np.int64),
                arm=np.asarray(
                    [row["observed_arm_t"] for row in self.raw_buffer], dtype=np.int16
                ),
                pull_index=np.asarray(
                    [row["arm_pull_index"] for row in self.raw_buffer], dtype=np.int64
                ),
                reward=np.asarray(
                    [row["reward"] for row in self.raw_buffer], dtype=np.float64
                ),
            )
            raw_digest = sha256_file(raw_temp)
            raw_path = self.recovery_dir / f"{stem}_{raw_digest[:16]}.npz"
            if raw_path.exists() and sha256_file(raw_path) != raw_digest:
                raise RuntimeError("recovery raw-tail hash collision")
            if raw_path.exists():
                raw_temp.unlink()
            else:
                os.replace(raw_temp, raw_path)
        finally:
            if raw_temp.exists():
                raw_temp.unlink()

        columns = list(self.round_buffer[0])
        if any(list(row) != columns for row in self.round_buffer):
            raise RuntimeError("round recovery-tail columns changed within one chunk")
        provisional = self.recovery_dir / f".{stem}.{os.getpid()}.rounds.json.gz"
        atomic_json_gz(
            provisional,
            {
                "columns": columns,
                "rows": [[row[column] for column in columns] for row in self.round_buffer],
            },
        )
        round_digest = sha256_file(provisional)
        round_path = self.recovery_dir / f"{stem}_{round_digest[:16]}.rounds.json.gz"
        if round_path.exists() and sha256_file(round_path) != round_digest:
            provisional.unlink(missing_ok=True)
            raise RuntimeError("recovery round-tail hash collision")
        if round_path.exists():
            provisional.unlink()
        else:
            os.replace(provisional, round_path)

        self._tail_cache = {
            "n_rows": len(self.raw_buffer),
            "t_first": first_t,
            "t_last": last_t,
            "raw_path": str(raw_path.relative_to(self.root)),
            "round_path": str(round_path.relative_to(self.root)),
            "raw_sha256": raw_digest,
            "round_sha256": round_digest,
        }
        return dict(self._tail_cache)

    def state_dict(self) -> dict[str, Any]:
        return {
            "chunk_index": self.chunk_index,
            "committed": self.committed,
            "tail_artifact": self._persist_recovery_tail(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.chunk_index = int(state["chunk_index"])
        self.committed = list(state["committed"])
        self.validate_committed()
        if "raw_buffer" in state:  # Legacy self-contained checkpoint.
            self.raw_buffer = list(state["raw_buffer"])
            self.round_buffer = list(state["round_buffer"])
            self._tail_cache = None
            return
        tail = state.get("tail_artifact")
        if tail is None:
            self.raw_buffer = []
            self.round_buffer = []
            self._tail_cache = None
            return
        raw_path = self.root / str(tail["raw_path"])
        round_path = self.root / str(tail["round_path"])
        if not raw_path.is_file() or sha256_file(raw_path) != str(tail["raw_sha256"]):
            raise RuntimeError(f"recovery raw tail failed checksum: {raw_path}")
        if not round_path.is_file() or sha256_file(round_path) != str(tail["round_sha256"]):
            raise RuntimeError(f"recovery round tail failed checksum: {round_path}")
        with np.load(raw_path, allow_pickle=False) as payload:
            self.raw_buffer = [
                {
                    "t": int(t),
                    "observed_arm_t": int(arm),
                    "arm_pull_index": int(pull_index),
                    "reward": float(reward),
                }
                for t, arm, pull_index, reward in zip(
                    payload["t"], payload["arm"], payload["pull_index"], payload["reward"]
                )
            ]
        with gzip.open(round_path, "rt", encoding="utf-8") as stream:
            compact = json.load(stream)
        columns = list(compact["columns"])
        self.round_buffer = [dict(zip(columns, values)) for values in compact["rows"]]
        if len(self.raw_buffer) != int(tail["n_rows"]) or len(self.round_buffer) != len(self.raw_buffer):
            raise RuntimeError("recovery tail row count mismatch")
        self._tail_cache = dict(tail)

    def validate_committed(self) -> None:
        for entry in self.committed:
            raw_path = self.root / entry["raw_path"]
            round_path = self.root / entry["round_path"]
            if not raw_path.is_file() or sha256_file(raw_path) != entry["raw_sha256"]:
                raise RuntimeError(f"raw chunk failed checksum: {raw_path}")
            if not round_path.is_file() or sha256_file(round_path) != entry["round_sha256"]:
                raise RuntimeError(f"round chunk failed checksum: {round_path}")

    def finalize(self) -> dict[str, Any]:
        self.seal_chunk()
        self.validate_committed()
        raw_hashes = "".join(entry["raw_sha256"] for entry in self.committed).encode("ascii")
        round_hashes = "".join(entry["round_sha256"] for entry in self.committed).encode("ascii")
        return {
            "n_chunks": len(self.committed),
            "n_observations": sum(int(entry["n_rows"]) for entry in self.committed),
            "raw_chain_sha256": hashlib.sha256(raw_hashes).hexdigest(),
            "round_chain_sha256": hashlib.sha256(round_hashes).hexdigest(),
        }

    def read_rounds(self) -> pd.DataFrame:
        frames = [pd.read_parquet(self.root / entry["round_path"]) for entry in self.committed]
        if self.round_buffer:
            frames.append(pd.DataFrame(self.round_buffer))
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def read_raw(self) -> pd.DataFrame:
        rows = []
        for entry in self.committed:
            payload = np.load(self.root / entry["raw_path"])
            rows.append(
                pd.DataFrame(
                    {
                        "t": payload["t"],
                        "observed_arm_t": payload["arm"],
                        "arm_pull_index": payload["pull_index"],
                        "reward": payload["reward"],
                    }
                )
            )
        if self.raw_buffer:
            rows.append(pd.DataFrame(self.raw_buffer))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


class CheckpointStore:
    """Checksum-validated rolling recovery snapshots.

    Full checkpoint files are operational recovery copies rather than scientific
    outputs.  The append-only JSONL ledger preserves their audit trail after old
    full snapshots are pruned.
    """

    _CHECKPOINT_PATTERN = re.compile(r"^checkpoint_(\d{8})\.json$")

    def __init__(self, root: Path, retain_recent: int = DEFAULT_CHECKPOINT_RETENTION) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "checkpoint_manifest.json"
        self.ledger_path = self.root / "checkpoint_ledger.jsonl"
        self.retain_recent = int(retain_recent)
        if self.retain_recent < 1:
            raise ValueError("retain_recent must be at least one")

    def _append_ledger(self, payload: dict[str, Any]) -> None:
        record = {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "recorded_unix": time.time(),
            **payload,
        }
        encoded = json.dumps(
            record,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=_json_default,
        )
        with self.ledger_path.open("a", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _ledger_records(self) -> list[dict[str, Any]]:
        if not self.ledger_path.exists():
            return []
        records: list[dict[str, Any]] = []
        lines = self.ledger_path.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # A power loss can leave only the final append incomplete.  It
                # must not hide earlier checksum-valid recovery points.
                if line_number == len(lines):
                    break
                raise RuntimeError(f"checkpoint ledger is corrupt at line {line_number}")
            records.append(record)
        return records

    def _saved_entries(self) -> dict[int, dict[str, Any]]:
        entries: dict[int, dict[str, Any]] = {}
        for record in self._ledger_records():
            if record.get("event") == "saved":
                entries[int(record["sequence"])] = record
        return entries

    def _sequence_from_path(self, path: Path) -> int | None:
        match = self._CHECKPOINT_PATTERN.match(path.name)
        return None if match is None else int(match.group(1))

    def _checkpoint_files(self) -> list[tuple[int, Path]]:
        files: list[tuple[int, Path]] = []
        for path in self.root.glob("checkpoint_*.json"):
            sequence = self._sequence_from_path(path)
            if sequence is not None:
                files.append((sequence, path))
        return sorted(files)

    def _write_manifest(
        self,
        *,
        latest_sequence: int,
        latest_path: str,
        latest_sha256: str,
        retained: list[dict[str, Any]],
        finalized: bool = False,
        recovered_from_sequence: int | None = None,
    ) -> dict[str, Any]:
        manifest: dict[str, Any] = {
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "artifact_schema_version": SCHEMA_VERSION,
            "latest_sequence": int(latest_sequence),
            "latest_path": str(latest_path),
            "latest_sha256": str(latest_sha256),
            "retain_recent": int(1 if finalized else self.retain_recent),
            "retained": retained,
            "ledger_path": self.ledger_path.name,
            "finalized": bool(finalized),
        }
        if recovered_from_sequence is not None:
            manifest["recovered_from_sequence"] = int(recovered_from_sequence)
        atomic_json(self.manifest_path, manifest)
        return manifest

    def _valid_saved_entries(self) -> list[dict[str, Any]]:
        valid: list[dict[str, Any]] = []
        for sequence, entry in sorted(self._saved_entries().items(), reverse=True):
            path = self.root / str(entry["path"])
            if not path.is_file():
                continue
            if sha256_file(path) != str(entry["sha256"]):
                continue
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            if int(record.get("sequence", -1)) != int(sequence):
                continue
            valid.append(entry)
        return valid

    def _prune(
        self,
        keep_sequences: set[int],
        *,
        reason: str,
    ) -> list[dict[str, Any]]:
        entries = self._saved_entries()
        pruned: list[dict[str, Any]] = []
        for sequence, path in self._checkpoint_files():
            if sequence in keep_sequences:
                continue
            expected = entries.get(sequence)
            digest = sha256_file(path)
            path.unlink()
            event = {
                "event": "pruned",
                "sequence": int(sequence),
                "path": path.name,
                "sha256": digest,
                "original_sha256": None if expected is None else expected.get("sha256"),
                "reason": str(reason),
            }
            self._append_ledger(event)
            pruned.append(event)
        return pruned

    def _prune_unreferenced_recovery_tails(self) -> None:
        recovery_dir = self.root.parent / "checkpoint_tails"
        if not recovery_dir.is_dir():
            return
        referenced: set[Path] = set()
        for _, checkpoint_path in self._checkpoint_files():
            try:
                payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))["payload"]
                tail = payload.get("recorder", {}).get("tail_artifact")
                if tail is None:
                    continue
                referenced.add((self.root.parent / str(tail["raw_path"])).resolve())
                referenced.add((self.root.parent / str(tail["round_path"])).resolve())
            except (json.JSONDecodeError, KeyError, OSError, TypeError):
                continue
        for path in recovery_dir.iterdir():
            if path.is_file() and path.resolve() not in referenced:
                path.unlink()

    def save(self, payload: dict[str, Any], reason: str) -> dict[str, Any]:
        known_sequences = [sequence for sequence, _ in self._checkpoint_files()]
        known_sequences.extend(self._saved_entries())
        if self.manifest_path.exists():
            try:
                known_sequences.append(
                    int(json.loads(self.manifest_path.read_text(encoding="utf-8"))["latest_sequence"])
                )
            except (json.JSONDecodeError, KeyError, ValueError):
                pass
        sequence = max(known_sequences, default=0) + 1
        path = self.root / f"checkpoint_{sequence:08d}.json"
        created_unix = time.time()
        record = {
            "schema_version": SCHEMA_VERSION,
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "sequence": sequence,
            "reason": str(reason),
            "created_unix": created_unix,
            "payload": payload,
        }
        atomic_json(path, record)
        digest = sha256_file(path)
        entry = {
            "event": "saved",
            "sequence": int(sequence),
            "created_unix": created_unix,
            "reason": str(reason),
            "path": path.name,
            "sha256": digest,
            "size_bytes": path.stat().st_size,
            "t": payload.get("t"),
            "inflight_certificate": bool(
                payload.get("inflight_scheduled_check", False)
                or payload.get("inflight_sensitivity_check", False)
                or payload.get("certificate_resume_bundle") is not None
            ),
        }
        self._append_ledger(entry)
        retained = self._valid_saved_entries()[: self.retain_recent]
        retained_sequences = {int(item["sequence"]) for item in retained}
        manifest = self._write_manifest(
            latest_sequence=sequence,
            latest_path=path.name,
            latest_sha256=digest,
            retained=retained,
        )
        # The new snapshot and manifest are durable before any older complete
        # recovery file is removed.
        self._prune(retained_sequences, reason="rolling_retention")
        self._prune_unreferenced_recovery_tails()
        return manifest

    def load_latest(self) -> dict[str, Any] | None:
        if not self.manifest_path.exists() and not self.ledger_path.exists():
            return None
        requested_sequence: int | None = None
        if self.manifest_path.exists():
            try:
                requested_sequence = int(
                    json.loads(self.manifest_path.read_text(encoding="utf-8"))["latest_sequence"]
                )
            except (json.JSONDecodeError, KeyError, ValueError):
                requested_sequence = None
        valid = self._valid_saved_entries()
        if not valid:
            # Backward compatibility for a legacy one-file manifest.  New
            # saves immediately migrate it to the ledger-backed format.
            if self.manifest_path.exists():
                try:
                    manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
                    path = self.root / manifest["latest_path"]
                    if path.is_file() and sha256_file(path) == manifest["latest_sha256"]:
                        return json.loads(path.read_text(encoding="utf-8"))["payload"]
                except (json.JSONDecodeError, KeyError, OSError):
                    pass
            raise RuntimeError("no checksum-valid retained checkpoint is available")
        selected = valid[0]
        selected_sequence = int(selected["sequence"])
        if requested_sequence != selected_sequence:
            self._append_ledger(
                {
                    "event": "recovery_fallback",
                    "requested_sequence": requested_sequence,
                    "selected_sequence": selected_sequence,
                    "path": selected["path"],
                    "sha256": selected["sha256"],
                }
            )
            self._write_manifest(
                latest_sequence=selected_sequence,
                latest_path=str(selected["path"]),
                latest_sha256=str(selected["sha256"]),
                retained=valid[: self.retain_recent],
                recovered_from_sequence=requested_sequence,
            )
        return json.loads((self.root / str(selected["path"])).read_text(encoding="utf-8"))[
            "payload"
        ]

    def finalize(self) -> dict[str, Any]:
        """Retain only the newest checksum-valid full snapshot after completion."""
        valid = self._valid_saved_entries()
        if not valid:
            raise RuntimeError("cannot finalize without a checksum-valid checkpoint")
        selected = valid[0]
        self._append_ledger(
            {
                "event": "finalized",
                "sequence": int(selected["sequence"]),
                "path": selected["path"],
                "sha256": selected["sha256"],
            }
        )
        self._prune({int(selected["sequence"])}, reason="trial_finalized")
        self._prune_unreferenced_recovery_tails()
        return self._write_manifest(
            latest_sequence=int(selected["sequence"]),
            latest_path=str(selected["path"]),
            latest_sha256=str(selected["sha256"]),
            retained=[selected],
            finalized=True,
        )


def environment_snapshot() -> dict[str, Any]:
    logical_cpu_count = os.cpu_count()
    try:
        cpu_affinity = sorted(int(value) for value in os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_affinity = None
    try:
        load_average = [float(value) for value in os.getloadavg()]
    except (AttributeError, OSError):
        load_average = None
    peak_rss_raw = None
    peak_rss_bytes = None
    peak_rss_raw_unit = None
    try:
        import resource

        peak_rss_raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if platform.system() == "Darwin":
            peak_rss_bytes = int(peak_rss_raw)
            peak_rss_raw_unit = "bytes"
        else:
            peak_rss_bytes = int(peak_rss_raw * 1024.0)
            peak_rss_raw_unit = "KiB"
    except (ImportError, OSError, ValueError):
        pass
    return {
        "schema_version": SCHEMA_VERSION,
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "pid": os.getpid(),
        "logical_cpu_count": logical_cpu_count,
        "cpu_affinity": cpu_affinity,
        "cpu_affinity_count": None if cpu_affinity is None else len(cpu_affinity),
        "load_average_1m_5m_15m": load_average,
        "process_peak_rss_raw": peak_rss_raw,
        "process_peak_rss_raw_unit": peak_rss_raw_unit,
        "process_peak_rss_bytes": peak_rss_bytes,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "numexpr_num_threads": os.environ.get("NUMEXPR_NUM_THREADS"),
    }


def write_checksums(root: Path, relative_paths: Iterable[Path]) -> Path:
    lines = []
    for relative in sorted((Path(item) for item in relative_paths), key=str):
        path = root / relative
        if path.is_file():
            lines.append(f"{sha256_file(path)}  {relative.as_posix()}")
    target = root / "checksums.sha256"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
