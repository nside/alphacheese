"""Canonical JSON + Parquet index storage for `curdl observe`."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from alphacheese_py.curdl.manifest import write_json_canonical
from alphacheese_py.observe.schema import ObservationRecord

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_filename(obs_id: str) -> str:
    clean = _SAFE_ID_RE.sub("_", obs_id.strip())
    if not clean or clean in (".", ".."):
        raise ValueError(f"Invalid observation_id for filename: {obs_id!r}")
    return f"{clean}.json"


def save_observation(record: ObservationRecord, store_dir: Path) -> Path:
    """Validate and write an `ObservationRecord` as canonical JSON into `store_dir`."""
    store_dir.mkdir(parents=True, exist_ok=True)
    out_path = store_dir / _safe_filename(record.observation_id)
    write_json_canonical(out_path, record.to_dict())
    return out_path


def load_observation(path: Path) -> ObservationRecord:
    """Read and validate a single observation JSON file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ObservationRecord.from_dict(raw)


def load_observation_store(store_dir: Path) -> list[ObservationRecord]:
    """Load all valid `ObservationRecord` JSON files in `store_dir` (sorted by ID)."""
    if not store_dir.exists():
        raise FileNotFoundError(f"Observation store directory not found: {store_dir}")
    records: list[ObservationRecord] = []
    for p in sorted(store_dir.glob("*.json")):
        if p.name == "observations_summary.json":
            continue
        records.append(load_observation(p))
    records.sort(key=lambda r: r.observation_id)
    return records


def write_observation_index(records: list[ObservationRecord], store_dir: Path) -> Path:
    """Write a flattened `observations_index.parquet` summary across all records."""
    store_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for rec in sorted(records, key=lambda r: r.observation_id):
        metrics = sorted({m.metric for m in rec.measurements})
        max_time_h = max((m.time_h for m in rec.measurements), default=0.0)
        rows.append(
            {
                "observation_id": rec.observation_id,
                "source_type": rec.source_type,
                "dataset_name": rec.dataset_name,
                "cheese_family": rec.protocol.cheese_family or "",
                "recipe_id": rec.protocol.recipe_id or "",
                "run_sha256": rec.protocol.run_sha256 or "",
                "n_measurements": len(rec.measurements),
                "n_sensory": len(rec.sensory),
                "n_pairwise": len(rec.pairwise_comparisons),
                "max_time_h": round(float(max_time_h), 3),
                "metrics": ",".join(metrics),
                "created_utc": rec.created_utc,
            }
        )
    idx_path = store_dir / "observations_index.parquet"
    if rows:
        pq.write_table(pa.Table.from_pylist(rows), idx_path)
    else:
        schema = pa.schema(
            [
                ("observation_id", pa.string()),
                ("source_type", pa.string()),
                ("dataset_name", pa.string()),
                ("cheese_family", pa.string()),
                ("recipe_id", pa.string()),
                ("run_sha256", pa.string()),
                ("n_measurements", pa.int64()),
                ("n_sensory", pa.int64()),
                ("n_pairwise", pa.int64()),
                ("max_time_h", pa.float64()),
                ("metrics", pa.string()),
                ("created_utc", pa.string()),
            ]
        )
        pq.write_table(pa.Table.from_pydict({f.name: [] for f in schema}, schema=schema), idx_path)
    return idx_path


def register_observation_file(in_path: Path, store_dir: Path) -> tuple[ObservationRecord, Path]:
    """Validate an observation JSON file, copy it canonically into `store_dir`, and update index."""
    rec = load_observation(in_path)
    saved_path = save_observation(rec, store_dir)
    all_recs = load_observation_store(store_dir)
    write_observation_index(all_recs, store_dir)
    return rec, saved_path
