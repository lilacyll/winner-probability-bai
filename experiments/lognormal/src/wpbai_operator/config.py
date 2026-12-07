from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAL_ALGORITHM_IDS = ('fl_tas_p_ours_operator', 'oracle_operator', 'uniform_operator')
PAIRWISE_ALGORITHM_ID = "pairwise_operator"
ALGORITHM_IDS = FORMAL_ALGORITHM_IDS
PUBLIC_SCHEMA = "lognormal_public_config_v2"


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExperimentConfig:
    raw: dict[str, Any]
    source_path: Path
    config_hash: str
    instance_path: Path
    instance_hash: str

    @property
    def instance(self) -> dict[str, Any]:
        return dict(self.raw["instance"])

    @property
    def algorithm_order(self) -> tuple[str, ...]:
        return tuple(str(x) for x in self.raw["algorithm_order"])

    @property
    def deltas(self) -> tuple[float, ...]:
        return tuple(float(x) for x in self.raw["delta_grid"])

    @property
    def seeds(self) -> tuple[int, ...]:
        spec = self.raw["base_seed_ids"]
        return tuple(range(int(spec["start"]), int(spec["stop_inclusive"]) + 1))

    def validate(self) -> None:
        if self.raw.get("schema_version") != PUBLIC_SCHEMA or self.raw.get("protocol_id") != PUBLIC_SCHEMA:
            raise ValueError("configuration belongs to another public implementation version")
        if self.algorithm_order != FORMAL_ALGORITHM_IDS:
            raise ValueError("configuration must schedule TaS-P, Oracle and Uniform")
        if self.deltas != (0.1, 0.01, 0.001, 0.0001, 0.00001) or self.seeds != tuple(range(100)):
            raise ValueError("unsupported risk grid or seed range")
        mu = tuple(float(x) for x in self.instance["mu"])
        sigma = tuple(float(x) for x in self.instance["sigma"])
        if mu != (-4.6634491108583, -4.818810898846017, -5.052700393335501, -5.181487006767911, -5.136183440954157) or sigma != (0.968085581247267, 0.7645483636913812, 0.7951472948598175, 0.8319888477276636, 0.7794422644912741):
            raise ValueError("configuration differs from the supplied five-arm model")
        model = self.raw["model"]
        if tuple(model["mu_bounds"]) != (-6.0, -4.0) or tuple(model["sigma_bounds"]) != (0.5, 1.0):
            raise ValueError("compact parameter domain mismatch")
        if any(not math.isfinite(x) for x in mu + sigma):
            raise ValueError("model parameters must be finite")
        if tuple(self.instance["arms"]) != ("GELBER", "TOVA", "BRUHI", "AVNI", "MOTI"):
            raise ValueError("arm label order mismatch")
        sampling = self.raw["sampling"]
        if int(sampling["init_pulls_per_arm"]) != 10:
            raise ValueError("initialization must use ten observations per arm")
        if tuple(sampling["initialization_order"]) != tuple(range(5)) * 10:
            raise ValueError("initialization must use ten round-robin cycles")
        expected_sampling = {
            "target_update_every_adaptive_decision": 1,
            "forced_mass": 0.0,
            "optimizer_min_weight": 0.0,
            "tracking": "vanishing_cumulative_C_tracking_adaptive_only",
            "uniform_sampling": "deterministic_adaptive_least_count_smallest_arm_tie",
            "oracle_sampling": "categorical_fixed_true_parameter_target",
        }
        if any(sampling.get(key) != value for key, value in expected_sampling.items()):
            raise ValueError("sampling contract mismatch")
        oracle = self.raw["oracle"]
        if oracle.get("formula_id") != "fixed_oracle_allocation_v1":
            raise ValueError("Oracle must use the supplied fixed allocation")
        if not oracle.get("frozen_target_file") or len(str(oracle.get("frozen_target_file_sha256", ""))) != 64:
            raise ValueError("fixed Oracle file path/hash is missing")
        numerics = self.raw["numerics"]
        if int(numerics["n_gh_final"]) != 512 or int(numerics["n_gh_reference"]) != 1024:
            raise ValueError("Gauss-Hermite orders mismatch")
        if float(numerics["rel_step_final"]) != 5e-5:
            raise ValueError("finite-difference step mismatch")
        threshold = self.raw["threshold"]
        if tuple(threshold["prior_means"]) != (-6.0, -5.0, -4.0) or tuple(threshold["prior_beta_grid"]) != (0.01, 0.1, 1.0, 3.0):
            raise ValueError("NIG prior grid mismatch")
        if float(threshold["prior_kappa"]) != 0.01 or float(threshold["prior_alpha"]) != 2.0:
            raise ValueError("NIG prior parameters mismatch")
        stopping = self.raw["stopping"]
        expected_stopping = {'check_schedule_mode': 'instance_expected_probes_persistent_binary_v1',
         'expected_stop_time_estimation_scope': 'once_per_algorithm_delta_shared_across_100_trials',
         'expected_stop_time_formula_id': 'instance_rate_chernoff_proxy_expected_stop_v1',
         'probe_fractions': [0.5, 0.75, 1.0],
         'post_expectation_growth_factor': 1.25,
         'cross_delta_source_policy': 'same_algorithm_same_seed_immediate_previous_delta_complete',
         'cross_delta_source_state': 'previous_delta_online_t_final_checkpoint_and_history',
         'cross_delta_probe_floor': 'max_initialization_each_original_probe_previous_t_final_then_deduplicate',
         'cross_delta_source_write_policy': 'read_only_never_overwrite',
         'cross_delta_target_write_policy': 'regenerate_under_target_delta_trial_directory',
         'persistent_crossing_assumption': True,
         'binary_search_virtual_noncross_time': 49,
         'initialization_check_time': 50,
         'primary_stopping_time': 'tau_backtracked_adjacent',
         'online_detection_time': 'tau_online_grid',
         'global_exact_first_passage_claimed': False,
         'exactness_condition': 'persistent_crossing_assumption',
         'nonmonotone_policy': 'fail_closed',
         'crossing_authorized_by': 'full_unknown_gaussian_bnb_only',
         'common_chernoff_formal': False}
        if stopping != expected_stopping:
            raise ValueError("stopping and backtracking contract mismatch")
        certificate = self.raw["certificate"]
        if float(certificate["mesh"]) != 0.001 or int(certificate["max_boxes_per_challenger"]) != 800000:
            raise ValueError("certificate mesh or box budget mismatch")
        if tuple(certificate["stage_caps_per_challenger"]) != (100000, 200000, 400000, 800000):
            raise ValueError("certificate stage budgets mismatch")
        if tuple(certificate["precision_bits_schedule"]) != (192, 256, 384) or tuple(threshold["precision_bits_schedule"]) != (192, 256, 384):
            raise ValueError("interval precision schedule mismatch")
        if tuple(certificate["validated_bins_schedule"]) != (256, 512, 1024):
            raise ValueError("validated integration bins mismatch")
        if any(float(certificate[key]) != 0.0 for key in ("proof_logic_tolerance", "feasibility_tolerance", "objective_slack")):
            raise ValueError("proof-path tolerances must be zero")


def load_config(path: str | Path) -> ExperimentConfig:
    source = Path(path).resolve()
    raw = json.loads(source.read_text(encoding="utf-8"))
    if "instance" in raw or not isinstance(raw.get("instance_file"), str):
        raise ValueError("lognormal configuration must reference the supplied instance file")
    instance_path = (source.parent / raw["instance_file"]).resolve()
    if source.parent.parent.resolve() not in instance_path.parents:
        raise ValueError("instance file must remain inside the experiment directory")
    instance = json.loads(instance_path.read_text(encoding="utf-8"))
    raw = {**raw, "instance": instance}
    config = ExperimentConfig(raw=raw, source_path=source, config_hash=sha256_json(raw), instance_path=instance_path, instance_hash=sha256_json(instance))
    config.validate()
    return config
