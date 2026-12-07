from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/normal_unknown_variance_fixed_budget.json"
METHODS = {"tas-p": "FL", "oracle": "Oracle", "uniform": "Uniform", "lucb-p": "LUCB-P", "bt2-p": "BT2-P"}


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(path=CONFIG_PATH):
    config = json.loads(Path(path).read_text(encoding="utf8"))
    if config.get("schema_version") != "normal_unknown_variance_fixed_budget_v1":
        raise ValueError("Unsupported fixed-budget configuration")
    if config["budget"] != 4000 or config["report_every"] != 250 or config["initialization_per_arm"] != 10:
        raise ValueError("This release uses 4000 total observations, ten initial pulls per arm, and reports every 250")
    if config["algorithms"] != list(METHODS) or (config["seed_start"], config["seed_stop"]) != (0, 99):
        raise ValueError("Unsupported methods or seed range")
    if config["statistical_stopping_checks"] is not False:
        raise ValueError("Statistical stopping is disabled in this experiment")
    if config["instance"] != {"mu": [0.5, 0.4, -0.1, -0.4, -0.7], "sigma": [0.1, 1.5, 1.0, 1.1, 1.5]}:
        raise ValueError("The supplied five-arm instance must be retained")
    if config["model"] != {"mu_bounds": [-1.0, 1.0], "sigma_bounds": [0.1, 1.5]}:
        raise ValueError("Compact model bounds mismatch")
    if config["numerics"] != {"gauss_legendre_order": 16, "confidence_quantile_bins": 513} or config["sampling_ci_error_budget"] != 0.05:
        raise ValueError("Sampling numerical settings mismatch")
    if config["posterior_prior"] != {"mean": 0.0, "kappa": 0.01, "alpha": 2.0, "beta": 0.5}:
        raise ValueError("BT2-P NIG prior mismatch")
    weights = np.asarray(config["oracle"]["weights"], dtype="<f8")
    if weights.shape != (5,) or not np.isfinite(weights).all() or (weights < 0).any() or abs(weights.sum() - 1) > 5e-14:
        raise ValueError("Oracle weights must be finite and on the simplex")
    digest = hashlib.sha256(weights.tobytes()).hexdigest()
    if digest != config["oracle"]["weights_float64_le_sha256"] or digest != "9fe1481274336a55ba755b6241adf71dc1405eeea92470a65ebffb7e31f2b091":
        raise ValueError("Oracle weights differ from the supplied fixed allocation")
    return config
