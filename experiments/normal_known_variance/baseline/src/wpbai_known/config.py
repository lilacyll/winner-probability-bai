from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ALGORITHM_IDS = (
    "tas_kaufmann",
    "tas_p_chernoff",
    "uniform_chernoff",
    "lucb",
    "oracle_chernoff",
    "tas_p_ours",
)

EXPECTED_ALGORITHMS = ('tas_kaufmann', 'tas_p_chernoff', 'oracle_chernoff', 'lucb', 'uniform_chernoff')

ALGORITHM_NAMES = {
    "tas_kaufmann": "Classical TaS",
    "tas_p_chernoff": "TaS-P (Chernoff)",
    "tas_p_ours": "TaS-P (Ours)",
    "uniform_chernoff": "Uniform (Chernoff)",
    "lucb": "LUCB",
    "oracle_chernoff": "Oracle (Chernoff)",
}


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExperimentConfig:
    raw: dict[str, Any]
    source_path: Path
    config_hash: str

    @property
    def instance(self) -> dict[str, Any]:
        return dict(self.raw["instance"])

    @property
    def algorithm_order(self) -> tuple[str, ...]:
        return tuple(self.raw["algorithm_order"])

    @property
    def deltas(self) -> tuple[float, ...]:
        return tuple(float(x) for x in self.raw["delta_grid"])

    @property
    def seeds(self) -> tuple[int, ...]:
        spec = self.raw["base_seed_ids"]
        return tuple(range(int(spec["start"]), int(spec["stop_inclusive"]) + 1))

    def validate(self) -> None:
        mu = tuple(float(x) for x in self.instance["mu"])
        sigma = tuple(float(x) for x in self.instance["sigma_known"])
        if mu != (.5, .4, -.1, -.4, -.7) or sigma != (.2, .8, .2, .2, .2):
            raise ValueError("configuration must use the published known-variance Gaussian instance")
        if self.algorithm_order != EXPECTED_ALGORITHMS:
            raise ValueError("algorithm_order does not match this public component")
        expected_deltas = (.1, .01, .001, .0001, .00001)
        if self.deltas != expected_deltas or self.seeds != tuple(range(100)):
            raise ValueError("configuration requires five error tolerances and base seeds 0..99")
        sampling = self.raw["sampling"]
        if sampling["init_pulls_per_arm"] != 10 or tuple(sampling["initialization_order"]) != tuple(range(5)) * 10:
            raise ValueError("initialization must be ten cyclic observations per arm")
        expected_exploration = {
            "algorithms": [a for a in self.algorithm_order if a in {"tas_p_ours", "tas_p_chernoff"}],
            "rule": "euclidean_projection_onto_vanishing_floor_simplex",
            "epsilon_formula": "1/(2*sqrt(K*K+t))",
            "time_index": "total_observations_before_next_pull",
            "fixed_forced_mass": 0.0, "optimizer_min_weight": 0.0,
        }
        if sampling.get("tas_p_exploration") != expected_exploration:
            raise ValueError("TaS-P exploration metadata must match the implemented vanishing projection")
        if tuple(self.raw["model"]["mu_bounds"]) != (-1., 1.):
            raise ValueError("known-variance mean bounds must be [-1,1]")
        limits = self.raw["operational_limits"]
        if limits != {"max_observations": None, "includes_initialization": True,
                      "cap_action": "none"}:
            raise ValueError("public runs have no observation cap")
        if self.raw.get("public_revision") != "vanishing_tasp_uncapped_v3":
            raise ValueError("configuration is from a different public revision")
        if (self.raw.get("schema_version") != "normal_known_variance_public_config_v3"
                or self.raw.get("protocol_id") != "normal_known_variance_public_uncapped_v1"):
            raise ValueError("configuration is from a different public protocol")
        stopping = self.raw["stopping"]
        if stopping["check_interval_observations"] != 1:
            raise ValueError("check every legal round")
        reported = "tau_certified_rho10" if self.algorithm_order == ("tas_p_ours",) else "tau_backtracked_block_exact"
        if stopping.get("reported_stopping_time") != reported or stopping.get("online_detection_time") != "tau_online_grid":
            raise ValueError("reported stopping and online detection fields must match the public driver")
        if self.algorithm_order == ("tas_p_ours",):
            if (stopping.get("check_schedule_mode") != "every_round_rho10_certified_v1"
                    or stopping.get("rho") != 10
                    or stopping.get("primary_stopping_time") != "tau_certified_rho10"
                    or stopping.get("persistent_crossing_assumption") is not False
                    or stopping.get("global_exact_first_passage_claimed") is not True
                    or stopping.get("exactness_condition") != "all_prior_rounds_certified"
                    or stopping.get("first_passage_scope") != "implemented_corrected_boundary_procedure"):
                raise ValueError("Ours requires complete sequential rho=10 certification")
            policy = self.raw["certificate"]
            if (policy["threshold_formula_id"] != "known_gaussian_fixed_rho10_martingale_v1"
                    or policy["formula_id"] != "known_gaussian_interval_lagrange_bnb_v1"
                    or float(policy["mesh"]) != 1e-6
                    or tuple(policy["stage_caps_per_challenger"]) != (10000,100000,800000,4000000)):
                raise ValueError("rho10 interval engine configuration mismatch")
        else:
            oracle = self.raw["oracle"]
            if (oracle.get("runtime_target_mode") != "frozen_weights_v1"
                    or oracle.get("compute_when_algorithm_starts") is not False
                    or not oracle.get("frozen_target_file")
                    or len(oracle.get("frozen_target_file_sha256", "")) != 64):
                raise ValueError("Oracle must load the included, hash-checked fixed weights")


def load_config(path: str | Path) -> ExperimentConfig:
    source = Path(path).resolve()
    raw = json.loads(source.read_text(encoding="utf-8"))
    config = ExperimentConfig(raw=raw, source_path=source, config_hash=sha256_json(raw))
    config.validate()
    return config
