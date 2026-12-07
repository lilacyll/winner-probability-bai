from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .config import ExperimentConfig, sha256_json


SCHEMA_VERSION = "wpbai_fixed_oracle_weights_v2"


def oracle_identity(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "experiment_id": config.raw["experiment_id"],
        "instance": config.instance,
        "model": config.raw["model"],
        "formula_id": config.raw["oracle"]["formula_id"],
    }


def load_frozen_oracle_target(config: ExperimentConfig) -> dict[str, Any]:
    oracle = config.raw["oracle"]
    path = (config.source_path.parent / str(oracle["frozen_target_file"])).resolve()
    package_root = config.source_path.parent.parent.resolve()
    if package_root != path and package_root not in path.parents:
        raise RuntimeError("frozen Oracle target must remain inside the package")
    raw_bytes = path.read_bytes()
    file_digest = hashlib.sha256(raw_bytes).hexdigest()
    if file_digest != oracle.get("frozen_target_file_sha256"):
        raise RuntimeError("frozen Oracle target file hash mismatch")
    payload = json.loads(raw_bytes.decode("utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("frozen Oracle target schema mismatch")
    if payload.get("experiment_id") != config.raw["experiment_id"]:
        raise RuntimeError("frozen Oracle target experiment id mismatch")
    if payload.get("instance_id") != config.instance.get("instance_id"):
        raise RuntimeError("frozen Oracle target instance id mismatch")
    if payload.get("formula_id") != oracle.get("formula_id"):
        raise RuntimeError("frozen Oracle target formula id mismatch")
    if payload.get("oracle_identity_sha256") != sha256_json(oracle_identity(config)):
        raise RuntimeError("frozen Oracle target instance/model/formula identity mismatch")
    weights = np.asarray(payload.get("w"), dtype=float)
    if weights.shape != (len(config.instance["mu"]),) or not np.all(np.isfinite(weights)):
        raise RuntimeError("frozen Oracle target has invalid dimensions or non-finite weights")
    if np.any(weights < 0.0) or not math.isclose(float(np.sum(weights)), 1.0, rel_tol=0.0, abs_tol=5e-14):
        raise RuntimeError("frozen Oracle weights must lie on the exact simplex")
    digest = hashlib.sha256(np.asarray(weights, dtype="<f8").tobytes()).hexdigest()
    if digest != payload.get("target_sha256"):
        raise RuntimeError("frozen Oracle weight hash mismatch")
    if payload.get("allocation_accepted_for_sampling") is not True:
        raise RuntimeError("frozen Oracle allocation is not accepted for sampling")
    return {
        **payload,
        "frozen_target_file": str(path),
        "frozen_target_file_sha256": file_digest,
        "runtime_precompute_required": False,
        "oracle_target_precompute_wall_seconds": 0.0,
        "oracle_target_precompute_cpu_seconds": 0.0,
    }
