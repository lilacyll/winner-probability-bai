from __future__ import annotations

import json
import math
import signal
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from .certificate import CertificateSearchPaused, evaluate_unknown_gaussian_certificate
from .config import ALGORITHM_IDS, ExperimentConfig, sha256_json
from .numerics import (
    CumulativeCTracking,
    constrained_estimates,
    gaussian_kl,
    numerical_full_glr,
    plugin_target,
    winner_probabilities,
)
from .rng import ArmwiseRewardStreams, oracle_generator, seed_manifest
from .storage import (
    CheckpointStore,
    TrialRecorder,
    append_jsonl_gz,
    atomic_csv_gz,
    atomic_json,
    atomic_jsonl_gz,
    atomic_parquet,
    environment_snapshot,
    sha256_file,
    write_checksums,
)
from .stopping_schedule import (
    SCHEDULE_ID,
    expected_stop_time_estimate,
    next_probe_time,
    seal_expected_stop_estimate,
    verify_expected_stop_estimate,
)
from .thresholds import proposed_threshold


SHARED_DELTA_TRAJECTORY_ALGORITHMS = frozenset(
    {"fl_tas_p_ours_operator", "oracle_operator", "uniform_operator"}
)


def delta_label(delta: float) -> str:
    value = float(delta)
    if value < 0.01:
        return f"delta_{value:.0e}".replace("+", "").replace("-", "m")
    return f"delta_{value:g}".replace(".", "p")


class PhaseLedger:
    def __init__(self) -> None:
        self.phases: dict[str, dict[str, float | int]] = {}

    @contextmanager
    def measure(self, name: str):
        wall = time.perf_counter()
        cpu = time.process_time()
        try:
            yield
        finally:
            item = self.phases.setdefault(
                name, {"wall_seconds": 0.0, "cpu_seconds": 0.0, "calls": 0}
            )
            item["wall_seconds"] = float(item["wall_seconds"]) + time.perf_counter() - wall
            item["cpu_seconds"] = float(item["cpu_seconds"]) + time.process_time() - cpu
            item["calls"] = int(item["calls"]) + 1

    def state_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.phases))

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.phases = json.loads(json.dumps(state))


class PauseFlag:
    def __init__(self) -> None:
        self.requested = False
        self.signal_name: str | None = None

    def handler(self, signum: int, _frame: Any) -> None:
        self.requested = True
        self.signal_name = signal.Signals(signum).name


def _trial_dir(root: Path, algorithm: str, seed: int, delta: float) -> Path:
    return Path(root) / "algorithms" / algorithm / f"seed_{seed:03d}" / delta_label(delta)


def _scheduled(t: int, first: int, stride: int) -> bool:
    return int(t) == int(first) or (
        int(t) > int(first) and (int(t) - int(first)) % int(stride) == 0
    )


def estimate_instance_stopping_time(
    config: ExperimentConfig,
    algorithm: str,
    delta: float,
    oracle_target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create one instance-based schedule estimate shared by all formal seeds."""
    mu = np.asarray(config.instance["mu"], dtype=float)
    sigma = np.asarray(config.instance["sigma"], dtype=float)
    k = len(mu)
    model = config.raw["model"]
    if algorithm in ("fl_tas_p_ours_operator", "pairwise_operator"):
        target = plugin_target(
            algorithm,
            mu,
            sigma,
            n_gh=int(config.raw["numerics"]["n_gh_final"]),
            rel_step=float(config.raw["numerics"]["rel_step_final"]),
            mu_bounds=tuple(float(x) for x in model["mu_bounds"]),
            sigma_bounds=tuple(float(x) for x in model["sigma_bounds"]),
            min_weight=0.0,
        )
        weights = np.asarray(target["w_raw"], dtype=float)
        rate_source = str(target["geometry_id"]) + "+full_numeric_primal"
    elif algorithm == "oracle_operator":
        if oracle_target is None or "w" not in oracle_target:
            raise ValueError("Oracle expected-stop estimate requires the shared Oracle target")
        weights = np.asarray(oracle_target["w"], dtype=float)
        rate_source = str(oracle_target.get("formula_id", "oracle_operator")) + "+full_numeric_primal"
    elif algorithm == "uniform_operator":
        weights = np.ones(k, dtype=float) / k
        rate_source = "uniform_allocation+full_numeric_primal"
    else:
        raise ValueError(f"unsupported expected-stop algorithm: {algorithm}")
    statistic = numerical_full_glr(
        weights,
        mu,
        sigma,
        mu_bounds=tuple(float(x) for x in model["mu_bounds"]),
        sigma_bounds=tuple(float(x) for x in model["sigma_bounds"]),
        n_gh=int(config.raw["numerics"]["n_gh_final"]),
    )
    estimate = expected_stop_time_estimate(
        rate=float(statistic["z_upper_numeric"]),
        delta=float(delta),
        n_arms=k,
        initialization_total=int(config.raw["sampling"]["init_pulls_per_arm"]) * k,
        algorithm=algorithm,
        rate_source=rate_source,
    )
    estimate["allocation_weights"] = weights.tolist()
    estimate["instance_id"] = str(config.instance["instance_id"])
    estimate["config_hash"] = config.config_hash
    return seal_expected_stop_estimate(estimate)


def _estimates(
    counts: np.ndarray,
    sums: np.ndarray,
    sums_sq: np.ndarray,
    config: ExperimentConfig,
) -> dict[str, Any]:
    model = config.raw["model"]
    result = constrained_estimates(
        counts,
        sums,
        sums_sq,
        mu_bounds=tuple(float(x) for x in model["mu_bounds"]),
        sigma_bounds=tuple(float(x) for x in model["sigma_bounds"]),
    )
    pwin = winner_probabilities(
        result["mu"],
        result["sigma"],
        n_gh=int(config.raw["numerics"]["n_gh_final"]),
    )
    return {**result, "pwin": pwin, "winner": int(np.argmax(pwin))}


def _target(
    algorithm: str,
    estimates: dict[str, Any],
    config: ExperimentConfig,
    oracle_target: dict[str, Any] | None,
) -> dict[str, Any] | None:
    k = len(estimates["mu"])
    if algorithm in ("fl_tas_p_ours_operator", "pairwise_operator"):
        model = config.raw["model"]
        return plugin_target(
            algorithm,
            estimates["mu"],
            estimates["sigma"],
            n_gh=int(config.raw["numerics"]["n_gh_final"]),
            rel_step=float(config.raw["numerics"]["rel_step_final"]),
            mu_bounds=tuple(float(x) for x in model["mu_bounds"]),
            sigma_bounds=tuple(float(x) for x in model["sigma_bounds"]),
            min_weight=0.0,
        )
    if algorithm == "oracle_operator":
        if oracle_target is None or "w" not in oracle_target:
            raise ValueError("Oracle trial requires a persisted oracle_target artifact")
        weights = np.asarray(oracle_target["w"], dtype=float)
        if weights.shape != (k,) or np.any(weights < 0.0) or not math.isclose(
            float(np.sum(weights)), 1.0, rel_tol=0.0, abs_tol=1e-10
        ):
            raise ValueError("invalid Oracle target")
        return {
            "w_raw": weights,
            "w": weights,
            "success": True,
            "geometry_id": str(oracle_target.get("formula_id", "oracle_operator")),
            "target_sha256": oracle_target.get("target_sha256"),
            "oracle_certification_status": oracle_target.get("certification_status"),
        }
    if algorithm == "uniform_operator":
        return None
    raise ValueError(f"unsupported algorithm: {algorithm}")


def _choose_next(
    algorithm: str,
    counts: np.ndarray,
    init_per_arm: int,
    target: dict[str, Any] | None,
    tracker: CumulativeCTracking,
    categorical: np.random.Generator,
    t: int,
) -> tuple[int, dict[str, Any] | None]:
    adaptive_counts = counts - int(init_per_arm)
    if algorithm in ("fl_tas_p_ours_operator", "pairwise_operator"):
        assert target is not None
        arm, deficit, projected, epsilon = tracker.choose(
            adaptive_counts, target["w_raw"], global_t=int(t)
        )
        return arm, {
            **target,
            "w": projected,
            "deficit": deficit,
            "epsilon_t": float(epsilon),
            "cumulative_target": tracker.cumulative_target.copy(),
        }
    if algorithm == "oracle_operator":
        assert target is not None
        arm = int(categorical.choice(len(counts), p=np.asarray(target["w"], dtype=float)))
        return arm, target
    if algorithm == "uniform_operator":
        minimum = int(np.min(adaptive_counts))
        arm = int(np.flatnonzero(adaptive_counts == minimum)[0])
        return arm, None
    raise ValueError(algorithm)


def _round_row(
    t: int,
    arm: int,
    reward: float,
    pull_index: int,
    counts: np.ndarray,
    sums: np.ndarray,
    sums_sq: np.ndarray,
    estimates: dict[str, Any],
    next_arm: int | None,
    target: dict[str, Any] | None,
    scheduled: bool,
    check: dict[str, Any] | None,
    *,
    arm_names: tuple[str, ...],
    mu_true: np.ndarray,
    sigma_true: np.ndarray,
    pwin_true: np.ndarray,
    truth_source: str,
) -> dict[str, Any]:
    adaptive_total = max(0, int(t) - 10 * len(counts))
    pwin_hat = np.asarray(estimates["pwin"], dtype=float)
    finite_pwin = bool(np.all(np.isfinite(pwin_hat)))
    kl_hat_to_true = gaussian_kl(estimates["mu"], estimates["sigma"], mu_true, sigma_true)
    kl_true_to_hat = gaussian_kl(mu_true, sigma_true, estimates["mu"], estimates["sigma"])
    row: dict[str, Any] = {
        "t": int(t),
        "observed_arm_t": int(arm),
        "observed_operator": str(arm_names[int(arm)]),
        "arm_pull_index": int(pull_index),
        "reward": float(reward),
        "negative_log_reward": float(reward),
        "service_duration_seconds": float(math.exp(-float(reward))),
        "data_regime": "semisynthetic_lognormal",
        "truth_source": str(truth_source),
        "theorem_claim_applicability": "conditional_exact_lognormal_negative_log_gaussian",
        "winner_direction_duration": "min",
        "winner_direction_algorithm": "max_negative_log",
        "next_arm_t_plus_1": None if next_arm is None else int(next_arm),
        "scheduled_stopping_check": bool(scheduled),
        "stopping_crossed": None if check is None else bool(check["crossed"]),
        "stopping_margin": math.nan if check is None else float(check["margin"]),
        "threshold_scalar": math.nan if check is None else float(check["threshold"]["threshold"]),
        "certificate_status": None if check is None else str(check["statistic"]["status"]),
        "winner_hat": (
            None if estimates["winner"] is None else int(estimates["winner"])
        ),
        "winner_hat_operator": (
            None if estimates["winner"] is None else str(arm_names[int(estimates["winner"])])
        ),
        "winner_true": int(np.argmax(pwin_true)),
        "winner_true_operator": str(arm_names[int(np.argmax(pwin_true))]),
        "top_two_pwin_gap_hat": (
            math.nan if not finite_pwin else float(np.sort(pwin_hat)[-1] - np.sort(pwin_hat)[-2])
        ),
        "top_two_pwin_gap_true": float(np.sort(pwin_true)[-1] - np.sort(pwin_true)[-2]),
        "target_geometry_id": None if target is None else target.get("geometry_id"),
        "target_solver_success": None if target is None else bool(target.get("success", True)),
        "target_solver_rate": math.nan if target is None else float(target.get("rate", math.nan)),
        "target_solver_message": None if target is None else target.get("message"),
        "target_leader": None if target is None else target.get("leader"),
        "target_min_weight": math.nan if target is None else float(target.get("min_weight", math.nan)),
        "target_forced_mass": math.nan if target is None else float(target.get("forced_mass", math.nan)),
        "target_epsilon_t": math.nan if target is None else float(target.get("epsilon_t", math.nan)),
    }
    finite_difference = {}
    if target is not None:
        for item in target.get("finite_difference_diagnostics", []):
            finite_difference.setdefault(
                (str(item["parameter"]), int(item["coordinate"])), item
            )
    for index in range(len(counts)):
        row[f"n_{index}"] = int(counts[index])
        row[f"sum_{index}"] = float(sums[index])
        row[f"sum_sq_{index}"] = float(sums_sq[index])
        row[f"mu_hat_unconstrained_{index}"] = float(estimates["mu_unconstrained"][index])
        row[f"sigma_hat_unconstrained_{index}"] = float(estimates["sigma_unconstrained"][index])
        row[f"mu_hat_{index}"] = float(estimates["mu"][index])
        row[f"sigma_hat_{index}"] = float(estimates["sigma"][index])
        row[f"mu_boundary_hit_{index}"] = bool(estimates["mu_boundary_hit"][index])
        row[f"sigma_boundary_hit_{index}"] = bool(estimates["sigma_boundary_hit"][index])
        row[f"mu_lower_boundary_hit_{index}"] = bool(estimates["mu_lower_boundary_hit"][index])
        row[f"mu_upper_boundary_hit_{index}"] = bool(estimates["mu_upper_boundary_hit"][index])
        row[f"sigma_lower_boundary_hit_{index}"] = bool(estimates["sigma_lower_boundary_hit"][index])
        row[f"sigma_upper_boundary_hit_{index}"] = bool(estimates["sigma_upper_boundary_hit"][index])
        row[f"pwin_hat_{index}"] = float(estimates["pwin"][index])
        row[f"pwin_true_{index}"] = float(pwin_true[index])
        row[f"kl_hat_to_true_{index}"] = float(kl_hat_to_true[index])
        row[f"kl_true_to_hat_{index}"] = float(kl_true_to_hat[index])
        row[f"allocation_{index}"] = float(counts[index] / int(t))
        row[f"adaptive_allocation_{index}"] = (
            math.nan
            if adaptive_total == 0
            else float((counts[index] - 10) / adaptive_total)
        )
        row[f"allocation_minus_target_{index}"] = (
            math.nan
            if target is None or adaptive_total == 0
            else float((counts[index] - 10) / adaptive_total - target["w"][index])
        )
        row[f"target_raw_{index}"] = math.nan if target is None else float(target["w_raw"][index])
        row[f"target_{index}"] = math.nan if target is None else float(target["w"][index])
        row[f"target_deficit_{index}"] = (
            math.nan
            if target is None or "deficit" not in target
            else float(target["deficit"][index])
        )
        row[f"target_cumulative_{index}"] = (
            math.nan
            if target is None or "cumulative_target" not in target
            else float(target["cumulative_target"][index])
        )
        for parameter in ("mu", "sigma"):
            diagnostic = finite_difference.get((parameter, index))
            row[f"target_fd_{parameter}_step_{index}"] = (
                math.nan if diagnostic is None else float(diagnostic["step"])
            )
            row[f"target_fd_{parameter}_stencil_{index}"] = (
                None if diagnostic is None else str(diagnostic["stencil"])
            )
            row[f"target_fd_{parameter}_boundary_{index}"] = (
                None if diagnostic is None else bool(diagnostic["boundary_flag"])
            )
    return row


def _mark_last_round_check(recorder: TrialRecorder, check: dict[str, Any]) -> None:
    if not recorder.round_buffer:
        return
    row = dict(recorder.round_buffer[-1])
    row["scheduled_stopping_check"] = True
    row["stopping_crossed"] = bool(check["crossed"])
    row["stopping_margin"] = float(check["margin"])
    row["threshold_scalar"] = float(check["threshold"]["threshold"])
    row["certificate_status"] = str(check["statistic"]["status"])
    recorder.replace_last_round(row)


def _load_shared_trajectory_prefix(
    source_trial_dir: Path,
    config: ExperimentConfig,
    algorithm: str,
    delta: float,
    base_seed_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    source = Path(source_trial_dir).resolve()
    if algorithm not in SHARED_DELTA_TRAJECTORY_ALGORITHMS:
        raise ValueError(f"algorithm {algorithm} is not eligible for shared-delta replay")
    if not (source / "COMPLETE").is_file():
        raise RuntimeError(f"shared trajectory source is incomplete: {source}")
    summary = json.loads((source / "trial_summary.json").read_text(encoding="utf-8"))
    identity = (
        summary.get("algorithm"),
        int(summary.get("base_seed_id", -1)),
        summary.get("config_hash"),
    )
    if identity != (algorithm, int(base_seed_id), config.config_hash):
        raise RuntimeError("shared trajectory source identity mismatch")
    source_delta = float(summary["delta"])
    delta_order = list(config.deltas)
    target_position = delta_order.index(float(delta))
    if target_position == 0 or source_delta != float(delta_order[target_position - 1]):
        raise RuntimeError("shared trajectory source must be the immediately preceding delta")
    report_path = source / "validation_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("passed") is not True:
        raise RuntimeError("shared trajectory source did not pass trial validation")
    source_t_final = int(summary["t_final"])
    source_tau = summary.get("tau_backtracked_adjacent")
    source_online = summary.get("tau_online_grid")
    if source_tau is None or source_online is None:
        raise RuntimeError("shared trajectory source lacks completed stopping times")
    if not (int(source_tau) <= int(source_online) == source_t_final):
        raise RuntimeError("shared trajectory source stopping times are inconsistent")
    checkpoint_manifest_path = source / "checkpoint/checkpoint_manifest.json"
    checkpoint_state = CheckpointStore(
        source / "checkpoint",
        retain_recent=int(config.raw["checkpoint"]["rolling_full_snapshots"]),
    ).load_latest()
    if checkpoint_state is None:
        raise RuntimeError("shared trajectory source has no final checkpoint")
    checkpoint_identity = (
        checkpoint_state.get("algorithm"),
        float(checkpoint_state.get("delta", -1.0)),
        int(checkpoint_state.get("base_seed_id", -1)),
        checkpoint_state.get("config_hash"),
        int(checkpoint_state.get("t", -1)),
    )
    if checkpoint_identity != (algorithm, source_delta, int(base_seed_id), config.config_hash, source_t_final):
        raise RuntimeError("shared trajectory checkpoint identity differs from its summary")
    expected_provenance = {
        "config_hash": config.config_hash,
        "runner_sha256": sha256_file(Path(__file__)),
        "runtime_code_sha256": runtime_code_identity(),
    }
    if checkpoint_state.get("provenance_identity") != expected_provenance:
        raise RuntimeError("shared trajectory checkpoint code differs from this invocation")
    if checkpoint_state.get("instance_hash") != config.instance_hash:
        raise RuntimeError("shared trajectory checkpoint instance differs from this invocation")
    source_recorder = TrialRecorder(
        source,
        chunk_observations=int(config.raw["storage"]["raw_chunk_observations"]),
    )
    source_recorder.load_state_dict(checkpoint_state["recorder"])
    raw = source_recorder.read_raw().sort_values("t").reset_index(drop=True)
    rounds_path = source / "round_metrics.parquet"
    rounds = pd.read_parquet(rounds_path).sort_values("t").reset_index(drop=True)
    if len(raw) != len(rounds) or len(raw) != source_t_final:
        raise RuntimeError("shared trajectory source row counts disagree")
    if not np.array_equal(raw["t"].to_numpy(dtype=int), rounds["t"].to_numpy(dtype=int)):
        raise RuntimeError("shared trajectory source time indices disagree")
    return rounds, raw, {
        "schema_version": "cross_delta_online_checkpoint_reuse_v2",
        "source_trial_dir": str(source),
        "source_delta": source_delta,
        "target_delta": float(delta),
        "algorithm": algorithm,
        "base_seed_id": int(base_seed_id),
        "source_tau_backtracked": int(source_tau),
        "source_tau_online_grid": int(source_online),
        "source_t_final": source_t_final,
        "minimum_probe_time": source_t_final,
        "source_policy": config.raw["stopping"]["cross_delta_source_policy"],
        "source_state_policy": config.raw["stopping"]["cross_delta_source_state"],
        "probe_floor_policy": config.raw["stopping"]["cross_delta_probe_floor"],
        "source_summary_sha256": sha256_file(source / "trial_summary.json"),
        "source_round_metrics_sha256": sha256_file(rounds_path),
        "source_chunk_manifest_sha256": sha256_file(source / "chunk_manifest.json"),
        "source_validation_report_sha256": sha256_file(report_path),
        "source_checkpoint_manifest_sha256": sha256_file(checkpoint_manifest_path),
        "replay_mode": "per_observation_exact_rng_and_allocation_replay",
        "source_write_policy": config.raw["stopping"]["cross_delta_source_write_policy"],
        "target_write_policy": config.raw["stopping"]["cross_delta_target_write_policy"],
        "reused_fields": ["observed_arm_t", "arm_pull_index", "reward", "allocation_and_tracking_path"],
        "recomputed_fields": [
            "counts_sums_sums_sq_from_raw_prefix",
            "target_delta_probe_schedule",
            "target_delta_thresholds_and_certificates",
            "target_delta_backtrack",
            "target_delta_checkpoint_and_validation",
        ],
    }


def _compact_target_update(row: dict[str, Any], k: int) -> dict[str, Any] | None:
    geometry_id = row.get("target_geometry_id")
    if geometry_id is None:
        return None

    def optional_number(name: str) -> float | None:
        value = row.get(name)
        return None if value is None or pd.isna(value) else float(value)

    diagnostics = []
    for arm in range(k):
        for parameter in ("mu", "sigma"):
            stencil = row.get(f"target_fd_{parameter}_stencil_{arm}")
            if stencil is None or pd.isna(stencil):
                continue
            diagnostics.append(
                {
                    "arm": arm,
                    "parameter": parameter,
                    "step": optional_number(f"target_fd_{parameter}_step_{arm}"),
                    "stencil": str(stencil),
                    "boundary_flag": bool(
                        row[f"target_fd_{parameter}_boundary_{arm}"]
                    ),
                }
            )
    message = row.get("target_solver_message")
    return {
        "t": int(row["t"]),
        "geometry_id": str(geometry_id),
        "solver_success": bool(row["target_solver_success"]),
        "solver_rate": optional_number("target_solver_rate"),
        "solver_message": None if message is None or pd.isna(message) else str(message),
        "leader": None if pd.isna(row.get("target_leader")) else int(row["target_leader"]),
        "min_weight": optional_number("target_min_weight"),
        "forced_mass": optional_number("target_forced_mass"),
        "epsilon_t": optional_number("target_epsilon_t"),
        "pwin": [float(row[f"pwin_hat_{arm}"]) for arm in range(k)],
        "w_raw": [optional_number(f"target_raw_{arm}") for arm in range(k)],
        "w": [optional_number(f"target_{arm}") for arm in range(k)],
        "deficit": [optional_number(f"target_deficit_{arm}") for arm in range(k)],
        "cumulative_target": [
            optional_number(f"target_cumulative_{arm}") for arm in range(k)
        ],
        "finite_difference": diagnostics,
    }


def runtime_code_identity() -> str:
    """Bind new checkpoints to the actual Python implementation, not an omitted manifest."""
    source_root = Path(__file__).resolve().parent
    return sha256_json({
        str(path.relative_to(source_root)).replace("\\", "/"): sha256_file(path)
        for path in sorted(source_root.rglob("*.py"))
    })


def certified_recommendation(check: dict[str, Any] | None) -> int:
    """Return the leader whose alternative set was certified at the online stop."""
    if check is None or not check.get("crossed", False):
        raise RuntimeError("a successful trial requires a certified stopping check")
    statistic, threshold = check["statistic"], check["threshold"]
    if not (
        statistic.get("certified", False)
        and threshold.get("certified", False)
        and statistic.get("crossing_authorized_by") == "full_unknown_gaussian_bnb"
        and float(statistic["z_lower"]) >= float(threshold["threshold"])
    ):
        raise RuntimeError("the saved stopping check does not authorize a recommendation")
    leader = int(statistic["leader"])
    if leader < 0:
        raise RuntimeError("the stopping certificate has no leader")
    return leader


def _evaluate_stop(
    config: ExperimentConfig,
    delta: float,
    counts: np.ndarray,
    sums: np.ndarray,
    sums_sq: np.ndarray,
    samples: list[list[float]],
    *,
    smoke: bool,
    resume_bundle: dict[str, Any] | None,
    checkpoint_callback: Callable[[dict[str, Any]], None],
    pause_requested: Callable[[], bool],
    force_stage_extension: bool = False,
) -> dict[str, Any]:
    estimates = _estimates(counts, sums, sums_sq, config)
    model = config.raw["model"]
    threshold = proposed_threshold(
        float(delta),
        samples,
        estimates["mu"],
        estimates["sigma"],
        mu_bounds=tuple(float(x) for x in model["mu_bounds"]),
        sigma_bounds=tuple(float(x) for x in model["sigma_bounds"]),
        threshold_config=config.raw["threshold"],
    )
    if smoke:
        certificate_config = config.raw["smoke"]
        mesh = float(certificate_config["certificate_mesh"])
        stages = tuple(int(x) for x in certificate_config["certificate_stage_caps_per_challenger"])
        cap = int(certificate_config["certificate_max_boxes_per_challenger"])
        bins = int(certificate_config["validated_bins"])
    else:
        certificate_config = config.raw["certificate"]
        mesh = float(certificate_config["mesh"])
        stages = tuple(int(x) for x in certificate_config["stage_caps_per_challenger"])
        cap = int(certificate_config["max_boxes_per_challenger"])
        bins = int(certificate_config["validated_bins_schedule"][-1])
    statistic = evaluate_unknown_gaussian_certificate(
        counts,
        estimates["mu"],
        estimates["sigma"],
        float(threshold["threshold"]),
        mu_bounds=tuple(float(x) for x in model["mu_bounds"]),
        sigma_bounds=tuple(float(x) for x in model["sigma_bounds"]),
        n_gh=int(config.raw["numerics"]["n_gh_final"]),
        mesh=mesh,
        stage_caps=stages,
        max_boxes_per_challenger=cap,
        validated_bins=bins,
        checkpoint_boxes=int(config.raw["checkpoint"]["bnb_boxes"]),
        checkpoint_seconds=float(config.raw["checkpoint"]["bnb_active_seconds"]),
        checkpoint_callback=checkpoint_callback,
        pause_requested=pause_requested,
        resume_bundle=resume_bundle,
        force_stage_extension=bool(force_stage_extension),
    )
    crossed = bool(
        threshold.get("certified", False)
        and statistic.get("certified", False)
        and statistic.get("crossing_authorized_by") == "full_unknown_gaussian_bnb"
        and float(statistic["z_lower"]) >= float(threshold["threshold"])
    )
    return {
        "t": int(np.sum(counts)),
        "threshold": threshold,
        "statistic": statistic,
        "crossed": crossed,
        "margin": float(statistic["z_lower"] - threshold["threshold"]),
        "winner_hat": int(estimates["winner"]),
    }


def run_trial(
    config: ExperimentConfig,
    run_root: Path,
    algorithm: str,
    delta: float,
    base_seed_id: int,
    *,
    resume: bool = False,
    oracle_target: dict[str, Any] | None = None,
    smoke_observation_budget: int | None = None,
    external_pause_requested: Callable[[], bool] | None = None,
    pause_status: str = "paused_external_incomplete_resumable",
    expected_stop_estimate: dict[str, Any] | None = None,
    shared_trajectory_source: Path | None = None,
) -> dict[str, Any]:
    if algorithm not in ALGORITHM_IDS:
        raise ValueError(f"unknown algorithm {algorithm}")
    if algorithm == "pairwise_operator" and smoke_observation_budget is None:
        raise PermissionError("Pairwise is implemented but disabled for formal trials")
    if float(delta) not in config.deltas:
        raise ValueError("delta is outside the registered grid")
    if int(base_seed_id) not in config.seeds:
        raise ValueError("base seed is outside 0..99")
    trial_dir = _trial_dir(Path(run_root), algorithm, int(base_seed_id), float(delta))
    if trial_dir.exists() and not resume:
        raise FileExistsError(f"trial already exists: {trial_dir}; use resume")
    trial_dir.mkdir(parents=True, exist_ok=True)
    provenance_identity = {
        "config_hash": config.config_hash,
        "runner_sha256": sha256_file(Path(__file__)),
        "runtime_code_sha256": runtime_code_identity(),
    }
    checkpoint_store = CheckpointStore(
        trial_dir / "checkpoint",
        retain_recent=int(config.raw["checkpoint"]["rolling_full_snapshots"]),
    )
    recorder = TrialRecorder(
        trial_dir,
        chunk_observations=int(config.raw["storage"]["raw_chunk_observations"]),
    )
    mu_true = np.asarray(config.instance["mu"], dtype=float)
    sigma_true = np.asarray(config.instance["sigma"], dtype=float)
    arm_names = tuple(str(x) for x in config.instance["arms"])
    k = len(mu_true)
    pwin_true = winner_probabilities(
        mu_true,
        sigma_true,
        n_gh=int(config.raw["numerics"]["n_gh_reference"]),
    )
    reward_streams = ArmwiseRewardStreams(int(base_seed_id), mu_true, sigma_true)
    categorical = oracle_generator(int(base_seed_id))
    tracker = CumulativeCTracking(k)
    ledger = PhaseLedger()
    flag = PauseFlag()
    previous_handlers: dict[int, Any] = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[signum] = signal.signal(signum, flag.handler)
        except ValueError:
            pass

    counts = np.zeros(k, dtype=np.int64)
    sums = np.zeros(k, dtype=float)
    sums_sq = np.zeros(k, dtype=float)
    samples: list[list[float]] = [[] for _ in range(k)]
    initialization_total = int(config.raw["sampling"]["init_pulls_per_arm"]) * k
    smoke = smoke_observation_budget is not None
    if expected_stop_estimate is None:
        if not smoke:
            raise ValueError("formal trial requires the shared expected-stop estimate")
        expected_stop_estimate = {
            "schema_version": "expected_stop_time_estimate_smoke_v1",
            "algorithm": algorithm,
            "delta": float(delta),
            "expected_stop_time_observations": 2 * initialization_total,
            "initialization_total": initialization_total,
            "estimate_sha256": "smoke_local",
            "shared_across_formal_trials": False,
        }
    if str(expected_stop_estimate.get("algorithm")) != algorithm or not math.isclose(
        float(expected_stop_estimate.get("delta")), float(delta), rel_tol=0.0, abs_tol=0.0
    ):
        raise ValueError("expected-stop estimate belongs to another algorithm/delta")
    if expected_stop_estimate.get("shared_across_formal_trials") is True:
        if not verify_expected_stop_estimate(expected_stop_estimate):
            raise ValueError("expected-stop estimate hash verification failed")
        if (
            expected_stop_estimate.get("config_hash") != config.config_hash
            or expected_stop_estimate.get("schedule_id") != SCHEDULE_ID
            or expected_stop_estimate.get("cross_delta_probe_floor_policy")
            != config.raw["stopping"]["cross_delta_probe_floor"]
        ):
            raise ValueError("expected-stop estimate uses a stale cross-delta schedule")
    expected_stop_time = int(expected_stop_estimate["expected_stop_time_observations"])
    if expected_stop_time < initialization_total:
        raise ValueError("expected-stop estimate precedes initialization")
    t = 0
    stopping_checks: list[dict[str, Any]] = []
    last_noncross_t: int | None = None
    inflight_bundle: dict[str, Any] | None = None
    inflight_check = False
    backtrack_state: dict[str, Any] | None = None
    target_info: dict[str, Any] | None = None
    stop_summary: dict[str, Any] | None = None
    started_unix = time.time()
    last_checkpoint_t = 0
    last_checkpoint_wall = time.perf_counter()
    event_path = trial_dir / "events.jsonl.gz"
    replay_rounds: pd.DataFrame | None = None
    replay_raw: pd.DataFrame | None = None
    shared_trajectory_prefix: dict[str, Any] | None = None

    def paused() -> bool:
        return bool(flag.requested or (external_pause_requested and external_pause_requested()))

    def state_payload() -> dict[str, Any]:
        return {
            "schema_version": "lognormal_public_trial_state_v2",
            "algorithm": algorithm,
            "delta": float(delta),
            "base_seed_id": int(base_seed_id),
            "config_hash": config.config_hash,
            "instance_hash": config.instance_hash,
            "provenance_identity": provenance_identity,
            "t": int(t),
            "counts": counts,
            "sums": sums,
            "sums_sq": sums_sq,
            "reward_streams": reward_streams.state_dict(),
            "oracle_rng_state": categorical.bit_generator.state,
            "tracker": tracker.state_dict(),
            "recorder": recorder.state_dict(),
            "ledger": ledger.state_dict(),
            "stopping_checks": stopping_checks,
            "last_noncross_t": last_noncross_t,
            "inflight_scheduled_check": inflight_check,
            "certificate_resume_bundle": inflight_bundle,
            "backtrack_state": backtrack_state,
            "target_info": target_info,
            "stop_summary": stop_summary,
            "expected_stop_estimate": expected_stop_estimate,
            "shared_trajectory_prefix": shared_trajectory_prefix,
            "started_unix": started_unix,
        }

    if resume:
        append_jsonl_gz(event_path, {"event": "pre_resume", "t": None, "unix": time.time()})
        state = checkpoint_store.load_latest()
        if state is None:
            raise FileNotFoundError("resume requested but no checksum-valid checkpoint exists")
        immutable = (
            state["algorithm"],
            float(state["delta"]),
            int(state["base_seed_id"]),
            state["config_hash"],
            state.get("instance_hash"),
        )
        if immutable != (
            algorithm,
            float(delta),
            int(base_seed_id),
            config.config_hash,
            config.instance_hash,
        ):
            raise RuntimeError("checkpoint identity differs from requested trial")
        if state.get("provenance_identity") != provenance_identity:
            raise RuntimeError("checkpoint code/package provenance differs from this invocation")
        t = int(state["t"])
        counts = np.asarray(state["counts"], dtype=np.int64)
        sums = np.asarray(state["sums"], dtype=float)
        sums_sq = np.asarray(state["sums_sq"], dtype=float)
        reward_streams.load_state_dict(state["reward_streams"])
        categorical.bit_generator.state = state["oracle_rng_state"]
        tracker.load_state_dict(state["tracker"])
        recorder.load_state_dict(state["recorder"])
        samples = [[] for _ in range(k)]
        recovered_raw = recorder.read_raw().sort_values("t")
        for row in recovered_raw.itertuples(index=False):
            samples[int(row.observed_arm_t)].append(float(row.reward))
        if len(recovered_raw) != t:
            raise RuntimeError("checkpoint recorder does not contain exactly t observations")
        ledger.load_state_dict(state["ledger"])
        stopping_checks = list(state.get("stopping_checks", []))
        last_noncross_t = state.get("last_noncross_t")
        inflight_check = bool(state.get("inflight_scheduled_check", False))
        inflight_bundle = state.get("certificate_resume_bundle")
        backtrack_state = state.get("backtrack_state")
        target_info = state.get("target_info")
        stop_summary = state.get("stop_summary")
        if state.get("expected_stop_estimate") != expected_stop_estimate:
            raise RuntimeError("checkpoint expected-stop estimate differs from this invocation")
        shared_trajectory_prefix = state.get("shared_trajectory_prefix")
        started_unix = float(state.get("started_unix", started_unix))
        append_jsonl_gz(event_path, {"event": "post_resume", "t": t, "unix": time.time()})
    else:
        if shared_trajectory_source is not None:
            replay_rounds, replay_raw, shared_trajectory_prefix = (
                _load_shared_trajectory_prefix(
                    Path(shared_trajectory_source),
                    config,
                    algorithm,
                    float(delta),
                    int(base_seed_id),
                )
            )
            atomic_json(trial_dir / "cross_delta_reuse_manifest.json", shared_trajectory_prefix)
        atomic_json(trial_dir / "experiment_config.json", config.raw)
        atomic_json(trial_dir / "config_snapshot.json", config.raw)
        atomic_json(trial_dir / "seed_manifest.json", seed_manifest(int(base_seed_id), k))
        atomic_json(trial_dir / "environment.json", environment_snapshot())
        atomic_json(
            trial_dir / "provenance.json",
            {
                "protocol_id": config.raw["protocol_id"],
                "config_hash": config.config_hash,
                "instance_hash": config.instance_hash,
                "runtime_code_sha256": runtime_code_identity(),
                "instance_id": config.instance["instance_id"],
                "arm_order": list(arm_names),
                "mu_negative_log": mu_true.tolist(),
                "sigma_negative_log": sigma_true.tolist(),
                "pwin_true_semisynthetic_model": pwin_true.tolist(),
                "data_regime": "semisynthetic_lognormal",
                "truth_source": "configured_lognormal_model",
                "theorem_claim_applicability": "conditional_exact_lognormal_negative_log_gaussian",
            },
        )
        append_jsonl_gz(
            event_path,
            {
                "event": "trial_started",
                "t": 0,
                "unix": time.time(),
                "shared_trajectory_prefix": shared_trajectory_prefix,
            },
        )

    init_order = [int(x) for x in config.raw["sampling"]["initialization_order"]]
    init_per_arm = int(config.raw["sampling"]["init_pulls_per_arm"])
    latest_estimates: dict[str, Any] | None = (
        _estimates(counts, sums, sums_sq, config)
        if t >= len(init_order) and algorithm in ("fl_tas_p_ours_operator", "pairwise_operator")
        else None
    )
    def bnb_checkpoint(bundle: dict[str, Any]) -> None:
        nonlocal inflight_bundle, inflight_check
        inflight_bundle = bundle
        inflight_check = True
        checkpoint_store.save(state_payload(), "certificate_bnb_progress")

    def persist(status: str, *, stopped: bool) -> dict[str, Any]:
        append_jsonl_gz(event_path, {"event": f"pre_{status}", "t": int(t), "unix": time.time()})
        checkpoint_store.save(state_payload(), status)
        frame = recorder.read_rounds()
        atomic_parquet(trial_dir / "round_metrics.parquet", frame)
        atomic_csv_gz(trial_dir / "round_metrics.csv.gz", frame)
        checks = pd.json_normalize(stopping_checks, sep=".") if stopping_checks else pd.DataFrame()
        atomic_parquet(trial_dir / "stopping_checks.parquet", checks)
        target_rows = [
            compact
            for row in frame.to_dict(orient="records")
            if (compact := _compact_target_update(row, k)) is not None
        ]
        atomic_jsonl_gz(trial_dir / "target_updates.jsonl.gz", target_rows)
        atomic_jsonl_gz(
            trial_dir / "challenger_certificates.jsonl.gz",
            stopping_checks,
        )
        summary = {
            "schema_version": "lognormal_public_trial_summary_v2",
            "status": status,
            "stopped": bool(stopped),
            "algorithm": algorithm,
            "delta": float(delta),
            "base_seed_id": int(base_seed_id),
            "config_hash": config.config_hash,
            "instance_hash": config.instance_hash,
            "instance_id": config.instance["instance_id"],
            "arm_order": list(arm_names),
            "mu_negative_log_true": mu_true.tolist(),
            "sigma_negative_log_true": sigma_true.tolist(),
            "pwin_true_semisynthetic_model": pwin_true.tolist(),
            "true_winner": int(np.argmax(pwin_true)),
            "true_winner_operator": str(arm_names[int(np.argmax(pwin_true))]),
            "data_regime": "semisynthetic_lognormal",
            "truth_source": "configured_lognormal_model",
            "theorem_claim_applicability": "conditional_exact_lognormal_negative_log_gaussian",
            "fully_real_working_model_crossing_can_claim_unconditional_pac": False,
            "t_final": int(t),
            "counts_final": counts.tolist(),
            "recommendation": certified_recommendation(stop_summary) if stopped else None,
            "tau_online_grid": None if stop_summary is None else int(stop_summary["t"]),
            "tau_backtracked_adjacent": (
                None
                if backtrack_state is None or not backtrack_state.get("complete", False)
                else int(backtrack_state["high"])
            ),
            "backtrack_nonmonotone_detected": (
                False if backtrack_state is None else bool(backtrack_state.get("nonmonotone_detected", False))
            ),
            "backtrack_inherited_source_tau": (
                None if backtrack_state is None else backtrack_state.get("inherited_source_tau")
            ),
            "backtrack_inherited_equal_crossing": (
                False if backtrack_state is None else bool(backtrack_state.get("inherited_equal_crossing", False))
            ),
            "backtrack_inherited_predecessor_noncross_by_threshold_nesting": (
                False
                if backtrack_state is None
                else bool(backtrack_state.get("inherited_predecessor_noncross_by_threshold_nesting", False))
            ),
            "first_passage_verified": False,
            "global_exact_first_passage_claimed": False,
            "persistent_crossing_assumption_applied": True,
            "expected_stop_estimate": expected_stop_estimate,
            "shared_trajectory_prefix": shared_trajectory_prefix,
            "cross_delta_probe_floor_t_final": (
                None if shared_trajectory_prefix is None else int(shared_trajectory_prefix["minimum_probe_time"])
            ),
            "shared_trajectory_replayed_observations": (
                0
                if shared_trajectory_prefix is None
                else min(int(t), int(shared_trajectory_prefix["source_t_final"]))
            ),
            "certificate_bnb_resume_bundle_present": inflight_bundle is not None,
            "phase_ledger": ledger.state_dict(),
            "started_unix": started_unix,
            "updated_unix": time.time(),
            "signal_name": flag.signal_name,
            "oracle_target_sha256": None if oracle_target is None else oracle_target.get("target_sha256"),
            "oracle_certification_status": None if oracle_target is None else oracle_target.get("certification_status"),
        }
        atomic_json(trial_dir / "trial_summary.json", summary)
        if stopped:
            recorder.finalize()
            checkpoint_store.save(state_payload(), "trial_complete")
            checkpoint_store.finalize()
            incomplete = trial_dir / "INCOMPLETE_RESUMABLE.json"
            if incomplete.exists():
                incomplete.unlink()
        else:
            atomic_json(
                trial_dir / "INCOMPLETE_RESUMABLE.json",
                {"status": status, "t": int(t), "resume_required": True},
            )
        append_jsonl_gz(event_path, {"event": f"post_{status}", "t": int(t), "unix": time.time()})
        write_checksums(
            trial_dir,
            [
                Path("trial_summary.json"),
                Path("round_metrics.parquet"),
                Path("round_metrics.csv.gz"),
                Path("stopping_checks.parquet"),
                Path("target_updates.jsonl.gz"),
                Path("challenger_certificates.jsonl.gz"),
                Path("events.jsonl.gz"),
                Path("experiment_config.json"),
                Path("config_snapshot.json"),
                Path("provenance.json"),
                Path("environment.json"),
                Path("seed_manifest.json"),
                Path("cross_delta_reuse_manifest.json"),
            ],
        )
        if stopped:
            from .validation import validate_trial

            report = validate_trial(
                trial_dir,
                config,
                require_complete_marker=False,
            )
            atomic_json(trial_dir / "validation_report.json", report)
            if not report["passed"]:
                raise RuntimeError("trial artifact validation failed; COMPLETE withheld")
            write_checksums(
                trial_dir,
                [
                    Path("trial_summary.json"),
                    Path("round_metrics.parquet"),
                    Path("round_metrics.csv.gz"),
                    Path("stopping_checks.parquet"),
                    Path("target_updates.jsonl.gz"),
                    Path("challenger_certificates.jsonl.gz"),
                    Path("events.jsonl.gz"),
                    Path("experiment_config.json"),
                    Path("config_snapshot.json"),
                    Path("provenance.json"),
                    Path("environment.json"),
                    Path("seed_manifest.json"),
                    Path("validation_report.json"),
                    Path("cross_delta_reuse_manifest.json"),
                ],
            )
            (trial_dir / "COMPLETE").write_text("complete\n", encoding="utf-8")
        return summary

    try:
        while True:
            if backtrack_state is not None and not backtrack_state.get("complete", False):
                if paused():
                    return persist("paused_backtrack_bnb_incomplete_resumable", stopped=False)
                raw = recorder.read_raw().sort_values("t")
                if backtrack_state.get("verify_inherited_lower_bound", False):
                    query_t = int(backtrack_state["low"])
                elif backtrack_state.get("scan_queue"):
                    query_t = int(backtrack_state["scan_queue"][0])
                else:
                    low = int(backtrack_state["low"])
                    high = int(backtrack_state["high"])
                    if high - low <= 1:
                        backtrack_state["complete"] = True
                        return persist("complete_certified_grid_crossing", stopped=True)
                    query_t = (low + high) // 2
                prefix = raw[raw.t.astype(int) <= query_t]
                prefix_counts = np.bincount(
                    prefix.observed_arm_t.astype(int).to_numpy(), minlength=k
                ).astype(np.int64)
                prefix_sums = np.zeros(k, dtype=float)
                prefix_sums_sq = np.zeros(k, dtype=float)
                prefix_samples: list[list[float]] = [[] for _ in range(k)]
                for row in prefix.itertuples(index=False):
                    arm_index = int(row.observed_arm_t)
                    value = float(row.reward)
                    prefix_sums[arm_index] += value
                    prefix_sums_sq[arm_index] += value * value
                    prefix_samples[arm_index].append(value)

                def backtrack_checkpoint(bundle: dict[str, Any]) -> None:
                    assert backtrack_state is not None
                    backtrack_state["current_t"] = query_t
                    backtrack_state["current_bundle"] = bundle
                    checkpoint_store.save(state_payload(), "backtrack_certificate_bnb_progress")

                current_backtrack_t = backtrack_state.get("current_t")
                bundle = (
                    backtrack_state.get("current_bundle")
                    if current_backtrack_t is not None
                    and int(current_backtrack_t) == query_t
                    else None
                )
                try:
                    with ledger.measure("offline_backtrack_check"):
                        query = _evaluate_stop(
                            config,
                            float(delta),
                            prefix_counts,
                            prefix_sums,
                            prefix_sums_sq,
                            prefix_samples,
                            smoke=smoke,
                            resume_bundle=bundle,
                            checkpoint_callback=backtrack_checkpoint,
                            pause_requested=paused,
                            force_stage_extension=True,
                        )
                except CertificateSearchPaused as error:
                    backtrack_state["current_t"] = query_t
                    backtrack_state["current_bundle"] = error.resume_bundle
                    return persist("paused_backtrack_bnb_incomplete_resumable", stopped=False)
                backtrack_state["current_t"] = None
                backtrack_state["current_bundle"] = None
                backtrack_state["queries"][str(query_t)] = bool(query["crossed"])
                if backtrack_state.get("verify_inherited_lower_bound", False):
                    backtrack_state["verify_inherited_lower_bound"] = False
                    if query["crossed"]:
                        backtrack_state["high"] = query_t
                        backtrack_state["low"] = max(initialization_total - 1, query_t - 1)
                        backtrack_state["inherited_equal_crossing"] = True
                        backtrack_state["inherited_predecessor_noncross_by_threshold_nesting"] = True
                        backtrack_state["queries"][str(backtrack_state["low"])] = False
                        backtrack_state["complete"] = True
                        checkpoint_store.save(state_payload(), "inherited_equal_crossing_complete")
                        return persist("complete_certified_grid_crossing", stopped=True)
                elif backtrack_state.get("scan_queue"):
                    backtrack_state["scan_queue"].pop(0)
                    if query["crossed"]:
                        backtrack_state["high"] = min(int(backtrack_state["high"]), query_t)
                        backtrack_state["scan_queue"] = []
                        backtrack_state["complete"] = True
                        return persist("complete_certified_grid_crossing", stopped=True)
                    if not backtrack_state["scan_queue"]:
                        backtrack_state["complete"] = True
                        return persist("complete_certified_grid_crossing", stopped=True)
                else:
                    if query["crossed"]:
                        backtrack_state["high"] = query_t
                    else:
                        backtrack_state["low"] = query_t
                    ordered = sorted(
                        (int(key), bool(value))
                        for key, value in backtrack_state["queries"].items()
                    )
                    seen_cross = False
                    reversal = False
                    for _, decision in ordered:
                        seen_cross = seen_cross or decision
                        reversal = reversal or (seen_cross and not decision)
                    if reversal:
                        backtrack_state["nonmonotone_detected"] = True
                        checkpoint_store.save(state_payload(), "persistent_crossing_violation")
                        raise RuntimeError(
                            "persistent-crossing assumption violated during binary recovery"
                        )
                checkpoint_store.save(state_payload(), "backtrack_query_complete")
                continue

            if paused() and not inflight_check:
                return persist(pause_status, stopped=False)
            if inflight_check:
                estimates = _estimates(counts, sums, sums_sq, config)
                try:
                    with ledger.measure("scheduled_stopping_check"):
                        check = _evaluate_stop(
                            config,
                            float(delta),
                            counts,
                            sums,
                            sums_sq,
                            samples,
                            smoke=smoke,
                            resume_bundle=inflight_bundle,
                            checkpoint_callback=bnb_checkpoint,
                            pause_requested=paused,
                        )
                except CertificateSearchPaused as error:
                    inflight_bundle = error.resume_bundle
                    inflight_check = True
                    return persist("paused_certificate_bnb_incomplete_resumable", stopped=False)
                inflight_bundle = None
                inflight_check = False
                stopping_checks.append(check)
                if check["crossed"]:
                    stop_summary = check
                    inherited_tau = (
                        None
                        if shared_trajectory_prefix is None or last_noncross_t is not None
                        else int(shared_trajectory_prefix["source_tau_backtracked"])
                    )
                    lower = (
                        inherited_tau
                        if inherited_tau is not None
                        else int(last_noncross_t if last_noncross_t is not None else initialization_total - 1)
                    )
                    backtrack_state = {
                        "schema_version": "unknown_backtrack_v1",
                        "original_low": int(lower),
                        "original_high": int(t),
                        "low": int(lower),
                        "high": int(t),
                        "queries": ({str(t): True} if inherited_tau is not None else {str(lower): False, str(t): True}),
                        "verify_inherited_lower_bound": inherited_tau is not None,
                        "inherited_source_tau": inherited_tau,
                        "scan_queue": [],
                        "current_t": None,
                        "current_bundle": None,
                        "nonmonotone_detected": False,
                        "complete": False,
                    }
                    _mark_last_round_check(recorder, check)
                    checkpoint_store.save(state_payload(), "online_grid_crossing_before_backtrack")
                    continue
                last_noncross_t = int(t)
                _mark_last_round_check(recorder, check)
                checkpoint_store.save(state_payload(), "scheduled_check_complete")

            if smoke_observation_budget is not None and t >= int(smoke_observation_budget):
                return persist("incomplete_smoke_observation_budget", stopped=False)

            if replay_rounds is not None and t < len(replay_rounds):
                assert replay_raw is not None
                cached_round = replay_rounds.iloc[t].to_dict()
                cached_raw = replay_raw.iloc[t]
                arm = int(cached_raw["observed_arm_t"])
                if int(cached_raw["t"]) != t + 1:
                    raise RuntimeError("shared trajectory replay time mismatch")
                if t < len(init_order):
                    if arm != int(init_order[t]):
                        raise RuntimeError("shared trajectory initialization mismatch")
                elif algorithm == "oracle_operator":
                    oracle_raw = _target(
                        algorithm,
                        {"mu": np.zeros(k), "sigma": np.ones(k)},
                        config,
                        oracle_target,
                    )
                    replay_arm, _ = _choose_next(
                        algorithm,
                        counts,
                        init_per_arm,
                        oracle_raw,
                        tracker,
                        categorical,
                        t,
                    )
                    if replay_arm != arm:
                        raise RuntimeError("shared Oracle trajectory RNG mismatch")
                elif algorithm == "uniform_operator":
                    adaptive_counts = counts - init_per_arm
                    expected_arm = int(
                        np.flatnonzero(adaptive_counts == np.min(adaptive_counts))[0]
                    )
                    if expected_arm != arm:
                        raise RuntimeError("shared Uniform trajectory mismatch")
                else:
                    deficit = np.asarray(
                        [cached_round[f"target_deficit_{index}"] for index in range(k)],
                        dtype=float,
                    )
                    if int(np.argmax(deficit)) != arm:
                        raise RuntimeError("shared TaS C-tracking decision mismatch")
                with ledger.measure("shared_trajectory_replay"):
                    reward, pull_index = reward_streams.draw(int(arm))
                    if (
                        reward != float(cached_raw["reward"])
                        or pull_index != int(cached_raw["arm_pull_index"])
                    ):
                        raise RuntimeError("shared trajectory reward stream mismatch")
                    counts[arm] += 1
                    sums[arm] += reward
                    sums_sq[arm] += reward * reward
                    samples[arm].append(float(reward))
                    t += 1
                for index in range(k):
                    if int(cached_round[f"n_{index}"]) != int(counts[index]):
                        raise RuntimeError("shared trajectory count mismatch")
                if algorithm == "fl_tas_p_ours_operator" and t > initialization_total:
                    tracker.cumulative_target = np.asarray(
                        [cached_round[f"target_cumulative_{index}"] for index in range(k)],
                        dtype=float,
                    )
                    tracker.last_projected_target = np.asarray(
                        [cached_round[f"target_{index}"] for index in range(k)], dtype=float
                    )
                    tracker.last_epsilon = float(cached_round["target_epsilon_t"])
                    tracker.steps = t - initialization_total
                target_info = None
                latest_estimates = None
                scheduled = bool(
                    t
                    == next_probe_time(
                        expected_stop_time,
                        initialization_total,
                        last_noncross_t,
                        (
                            None if shared_trajectory_prefix is None else int(shared_trajectory_prefix["minimum_probe_time"])
                        ),
                    )
                )
                cached_round["scheduled_stopping_check"] = scheduled
                cached_round["stopping_crossed"] = None
                cached_round["stopping_margin"] = math.nan
                cached_round["threshold_scalar"] = math.nan
                cached_round["certificate_status"] = None
                recorder.append(
                    {
                        "t": t,
                        "observed_arm_t": int(arm),
                        "arm_pull_index": int(pull_index),
                        "reward": float(reward),
                        "negative_log_reward": float(reward),
                        "service_duration_seconds": float(math.exp(-float(reward))),
                        "observed_operator": str(arm_names[int(arm)]),
                        "data_regime": "semisynthetic_lognormal",
                    },
                    cached_round,
                    seal_if_full=False,
                )
                if scheduled:
                    inflight_check = True
                recorder.maybe_seal()
                due_checkpoint = (
                    t - last_checkpoint_t
                    >= int(config.raw["checkpoint"]["observations"])
                    or time.perf_counter() - last_checkpoint_wall
                    >= float(config.raw["checkpoint"]["active_seconds"])
                )
                if due_checkpoint or scheduled:
                    checkpoint_store.save(
                        state_payload(), "scheduled_check" if scheduled else "periodic"
                    )
                    last_checkpoint_t = t
                    last_checkpoint_wall = time.perf_counter()
                continue

            if t < len(init_order):
                arm = init_order[t]
                target_for_row = None
            else:
                if algorithm in ("fl_tas_p_ours_operator", "pairwise_operator"):
                    if latest_estimates is None:
                        latest_estimates = _estimates(counts, sums, sums_sq, config)
                    with ledger.measure("target_update"):
                        target_raw = _target(
                            algorithm, latest_estimates, config, oracle_target
                        )
                elif algorithm == "oracle_operator" and target_info is not None:
                    target_raw = target_info
                else:
                    target_raw = _target(
                        algorithm,
                        {"mu": np.zeros(k), "sigma": np.ones(k)},
                        config,
                        oracle_target,
                    )
                arm, target_for_row = _choose_next(
                    algorithm,
                    counts,
                    init_per_arm,
                    target_raw,
                    tracker,
                    categorical,
                    t,
                )
            with ledger.measure("sampling_and_update"):
                reward, pull_index = reward_streams.draw(int(arm))
                counts[arm] += 1
                sums[arm] += reward
                sums_sq[arm] += reward * reward
                samples[arm].append(float(reward))
                t += 1
            if np.all(counts > 0) and algorithm in (
                "fl_tas_p_ours_operator",
                "pairwise_operator",
            ):
                with ledger.measure("online_estimator_pwin"):
                    estimates = _estimates(counts, sums, sums_sq, config)
                latest_estimates = estimates
            elif np.all(counts > 0):
                model = config.raw["model"]
                constrained = constrained_estimates(
                    counts,
                    sums,
                    sums_sq,
                    mu_bounds=tuple(float(x) for x in model["mu_bounds"]),
                    sigma_bounds=tuple(float(x) for x in model["sigma_bounds"]),
                )
                estimates = {
                    **constrained,
                    "pwin": np.full(k, math.nan),
                    "winner": None,
                }
            else:
                temporary_mu = np.divide(sums, np.maximum(counts, 1))
                estimates = {
                    "mu_unconstrained": temporary_mu,
                    "sigma_unconstrained": np.zeros(k),
                    "mu": temporary_mu,
                    "sigma": np.full(k, float(config.raw["model"]["sigma_bounds"][0])),
                    "mu_boundary_hit": np.zeros(k, dtype=bool),
                    "sigma_boundary_hit": np.zeros(k, dtype=bool),
                    "mu_lower_boundary_hit": np.zeros(k, dtype=bool),
                    "mu_upper_boundary_hit": np.zeros(k, dtype=bool),
                    "sigma_lower_boundary_hit": np.zeros(k, dtype=bool),
                    "sigma_upper_boundary_hit": np.zeros(k, dtype=bool),
                    "pwin": np.full(k, math.nan),
                    "winner": None,
                }
            scheduled = bool(
                t
                == next_probe_time(
                    expected_stop_time,
                    initialization_total,
                    last_noncross_t,
                    (
                        None if shared_trajectory_prefix is None else int(shared_trajectory_prefix["minimum_probe_time"])
                    ),
                )
            )
            target_info = target_for_row
            recorder.append(
                {
                    "t": t,
                    "observed_arm_t": int(arm),
                    "arm_pull_index": int(pull_index),
                    "reward": float(reward),
                    "negative_log_reward": float(reward),
                    "service_duration_seconds": float(math.exp(-float(reward))),
                    "observed_operator": str(arm_names[int(arm)]),
                    "data_regime": "semisynthetic_lognormal",
                },
                _round_row(
                    t,
                    int(arm),
                    reward,
                    pull_index,
                    counts,
                    sums,
                    sums_sq,
                    estimates,
                    None,
                    target_info,
                    scheduled,
                    None,
                    arm_names=arm_names,
                    mu_true=mu_true,
                    sigma_true=sigma_true,
                    pwin_true=pwin_true,
                    truth_source="configured_lognormal_model",
                ),
                seal_if_full=False,
            )
            if scheduled:
                inflight_check = True
            recorder.maybe_seal()
            due_checkpoint = (
                t - last_checkpoint_t >= int(config.raw["checkpoint"]["observations"])
                or time.perf_counter() - last_checkpoint_wall
                >= float(config.raw["checkpoint"]["active_seconds"])
            )
            if due_checkpoint or scheduled:
                checkpoint_store.save(
                    state_payload(), "scheduled_check" if scheduled else "periodic"
                )
                last_checkpoint_t = t
                last_checkpoint_wall = time.perf_counter()
    except Exception as error:
        append_jsonl_gz(
            event_path,
            {
                "event": "pre_failure_checkpoint",
                "t": int(t),
                "unix": time.time(),
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        try:
            checkpoint_store.save(state_payload(), "worker_failure_fail_closed")
            atomic_json(
                trial_dir / "INCOMPLETE_RESUMABLE.json",
                {
                    "status": "worker_failure_fail_closed",
                    "t": int(t),
                    "resume_required": True,
                    "error_type": type(error).__name__,
                    "error": str(error),
                },
            )
        finally:
            append_jsonl_gz(
                event_path,
                {
                    "event": "post_failure_checkpoint",
                    "t": int(t),
                    "unix": time.time(),
                },
            )
        raise
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
