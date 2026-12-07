from __future__ import annotations

import json
import math
import os
import signal
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from .certificate import CertificateSearchPaused, evaluate_fixed_sigma_certificate
from .config import ALGORITHM_IDS, ExperimentConfig
from .numerics import (
    CumulativeCTracking,
    constrained_means,
    plugin_target,
    wp_glr_numeric,
    winner_probabilities,
)
from .oracle_target import load_frozen_oracle_target
from .rng import ArmwiseRewardStreams, oracle_generator, seed_manifest
from .stopping import (
    lucb_decision,
    mean_chernoff_statistic,
    offline_round_metrics,
    successive_elimination_update,
    wp_chernoff_statistic,
)
from .storage import (
    CheckpointStore,
    TrialRecorder,
    atomic_csv_gz,
    atomic_json,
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
from .thresholds import chernoff_threshold, proposed_threshold, RHO10_FORMULA_ID
from .rho10.engine import is_rho10, SequentialCertificate, RULE_ID


SHARED_DELTA_TRAJECTORY_ALGORITHMS = frozenset(
    {
        "tas_kaufmann",
        "tas_p_chernoff",
        "tas_p_ours",
        "oracle_chernoff",
        "uniform_chernoff",
    }
)


def delta_label(delta: float) -> str:
    return f"delta_{float(delta):.0e}".replace("+", "").replace("-", "m") if float(delta) < 0.01 else f"delta_{float(delta):g}".replace(".", "p")


def _load_shared_trajectory_prefix(
    source_trial_dir: Path,
    config: ExperimentConfig,
    algorithm: str,
    delta: float,
    base_seed_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load an earlier-delta path for exact per-observation replay."""

    source = Path(source_trial_dir).resolve()
    if algorithm not in SHARED_DELTA_TRAJECTORY_ALGORITHMS:
        raise ValueError(f"algorithm {algorithm} is not eligible for shared-delta replay")
    if not (source / "COMPLETE").is_file():
        raise RuntimeError(f"shared trajectory source is incomplete: {source}")
    summary = json.loads((source / "trial_summary.json").read_text(encoding="utf-8"))
    if (
        summary.get("algorithm"),
        int(summary.get("base_seed_id", -1)),
        summary.get("config_hash"),
    ) != (algorithm, int(base_seed_id), config.config_hash):
        raise RuntimeError("shared trajectory source identity mismatch")
    source_delta = float(summary["delta"])
    delta_order = list(config.deltas)
    target_position = delta_order.index(float(delta))
    if target_position == 0 or source_delta != float(delta_order[target_position - 1]):
        raise RuntimeError("shared trajectory source must be the immediately preceding delta")
    report_path = source / "validation_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report_sha256 = sha256_file(report_path)
        report_origin = "source_validation_report"
    else:
        from .validation import validate_trial

        report = validate_trial(source, config)
        report_sha256 = None
        report_origin = "read_only_in_memory_validation"
    if report.get("passed") is not True:
        raise RuntimeError("shared trajectory source did not pass trial validation")
    source_t_final = int(summary["t_final"])
    source_tau = summary.get("tau_backtracked_block_exact")
    if source_tau is None:
        source_tau = summary.get("tau_online_grid")
    source_online = summary.get("tau_online_grid")
    if source_tau is None or source_online is None:
        raise RuntimeError("shared trajectory source lacks completed stopping times")
    if not (int(source_tau) <= int(source_online) == source_t_final):
        raise RuntimeError("shared trajectory source stopping times are inconsistent")
    source_common_tau = summary.get("tau_backtracked_block_exact_common_chernoff")
    checkpoint_manifest_path = source / "checkpoint/checkpoint_manifest.json"
    checkpoint_state = CheckpointStore(source / "checkpoint").load_latest()
    if checkpoint_state is None:
        raise RuntimeError("shared trajectory source has no final checkpoint")
    source_recorder = TrialRecorder(
        source,
        int(config.raw["storage"]["raw_chunk_observations"]),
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
        "source_tau_backtracked_common_chernoff": (
            None if source_common_tau is None else int(source_common_tau)
        ),
        "source_tau_online_grid": int(source_online),
        "source_t_final": source_t_final,
        "minimum_probe_time": source_t_final,
        "source_policy": config.raw["stopping"].get(
            "cross_delta_source_policy",
            "same_algorithm_same_seed_immediate_previous_delta_complete",
        ),
        "source_state_policy": config.raw["stopping"].get(
            "cross_delta_source_state",
            "previous_delta_online_t_final_checkpoint_and_history",
        ),
        "probe_floor_policy": config.raw["stopping"].get(
            "cross_delta_probe_floor",
            "not_applied_every_round_stopping_config",
        ),
        "source_summary_sha256": sha256_file(source / "trial_summary.json"),
        "source_round_metrics_sha256": sha256_file(rounds_path),
        "source_chunk_manifest_sha256": sha256_file(source / "chunk_manifest.json"),
        "source_validation_report_sha256": report_sha256,
        "source_validation_origin": report_origin,
        "source_checkpoint_manifest_sha256": sha256_file(checkpoint_manifest_path),
        "replay_mode": "per_observation_exact_rng_and_allocation_replay",
        "source_write_policy": config.raw["stopping"].get(
            "cross_delta_source_write_policy", "read_only_never_overwrite"
        ),
        "target_write_policy": config.raw["stopping"].get(
            "cross_delta_target_write_policy",
            "regenerate_under_target_delta_trial_directory",
        ),
        "reused_fields": ["observed_arm_t", "arm_pull_index", "reward", "allocation_and_tracking_path"],
        "recomputed_fields": [
            "counts_and_sums_from_raw_prefix",
            "target_delta_probe_schedule",
            "target_delta_native_and_common_threshold_certificates",
            "target_delta_backtrack",
            "target_delta_checkpoint_and_validation",
        ],
    }


def _cached_target(
    row: dict[str, Any],
    k: int,
) -> tuple[dict[str, Any] | None, np.ndarray | None]:
    if not bool(row.get("target_solved_online", False)):
        return None, None
    target = {
        "geometry_id": row.get("target_geometry_id"),
        "success": bool(row.get("target_solver_success", False)),
        "nit": int(row.get("target_solver_nit", 0)),
        "w_raw": np.asarray([row[f"target_raw_{arm}"] for arm in range(k)], dtype=float),
        "w": np.asarray([row[f"target_{arm}"] for arm in range(k)], dtype=float),
    }
    deficit = np.asarray([row[f"target_deficit_{arm}"] for arm in range(k)], dtype=float)
    return target, deficit


def _clear_cached_stopping_fields(
    row: dict[str, Any],
    *,
    scheduled: bool,
    decision_eligible: bool,
) -> dict[str, Any]:
    cleaned = dict(row)
    cleaned.update(
        {
            "stop_eligible": bool(scheduled),
            "decision_eligible": bool(decision_eligible),
            "scheduled_stopping_check": bool(scheduled),
            "stopping_check_status": (
                "scheduled_pending_or_recorded" if scheduled else "not_evaluated_by_schedule"
            ),
            "threshold_recorded": False,
            "threshold_kind": None,
            "threshold_scalar": math.nan,
            "threshold_formula_id": None,
            "threshold_payload_json": None,
            "confidence_boundary_recorded": False,
            "confidence_boundary_vector_json": None,
            "confidence_boundary_formula_id": None,
            "stopping_statistic_payload_json": None,
            "stopping_margin": math.nan,
            "stopping_crossed": None,
            "stopping_variants_payload_json": None,
        }
    )
    return cleaned


def estimate_instance_stopping_time(
    config: ExperimentConfig,
    algorithm: str,
    delta: float,
    oracle_target: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the one TaS-P (ours) estimate shared by its 100 formal seeds."""
    if algorithm != "tas_p_ours":
        raise ValueError("the known-variance estimated schedule is only for TaS-P (ours)")
    mu = np.asarray(config.instance["mu"], dtype=float)
    sigma = np.asarray(config.instance["sigma_known"], dtype=float)
    k = len(mu)
    target = plugin_target(
        algorithm,
        mu,
        sigma,
        n_gh=int(config.raw["numerics"]["n_gh_final"]),
        rel_step=float(config.raw["numerics"]["rel_step_final"]),
        min_weight=float(config.raw["sampling"]["min_weight"]),
        forced_mass=float(config.raw["sampling"]["forced_mass"]),
    )
    statistic = wp_glr_numeric(
        target["w"],
        mu,
        sigma,
        bounds=tuple(float(x) for x in config.raw["model"]["mu_bounds"]),
        n_gh=int(config.raw["numerics"]["n_gh_final"]),
    )
    estimate = expected_stop_time_estimate(
        rate=float(statistic["z"]),
        delta=float(delta),
        n_arms=k,
        initialization_total=int(config.raw["sampling"]["init_pulls_per_arm"]) * k,
        algorithm=algorithm,
        rate_source=str(target["geometry_id"]) + "+full_numeric_primal",
    )
    estimate["allocation_weights"] = np.asarray(target["w"], dtype=float).tolist()
    estimate["instance_id"] = str(config.instance["instance_id"])
    estimate["config_hash"] = config.config_hash
    return seal_expected_stop_estimate(estimate)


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
            entry = self.phases.setdefault(name, {"wall_seconds": 0.0, "cpu_seconds": 0.0, "calls": 0})
            entry["wall_seconds"] = float(entry["wall_seconds"]) + time.perf_counter() - wall
            entry["cpu_seconds"] = float(entry["cpu_seconds"]) + time.process_time() - cpu
            entry["calls"] = int(entry["calls"]) + 1

    def state_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.phases))

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.phases = json.loads(json.dumps(state))

    @property
    def core_wall(self) -> float:
        return float(
            math.fsum(
                float(item["wall_seconds"])
                for name, item in self.phases.items()
                if not name.startswith("offline_")
            )
        )

    @property
    def core_cpu(self) -> float:
        return float(
            math.fsum(
                float(item["cpu_seconds"])
                for name, item in self.phases.items()
                if not name.startswith("offline_")
            )
        )

    @property
    def offline_wall(self) -> float:
        return float(
            math.fsum(
                float(item["wall_seconds"])
                for name, item in self.phases.items()
                if name.startswith("offline_")
            )
        )

    @property
    def offline_cpu(self) -> float:
        return float(
            math.fsum(
                float(item["cpu_seconds"])
                for name, item in self.phases.items()
                if name.startswith("offline_")
            )
        )


class PauseFlag:
    def __init__(self) -> None:
        self.requested = False
        self.signal_name: str | None = None

    def handler(self, signum: int, _frame: Any) -> None:
        self.requested = True
        self.signal_name = signal.Signals(signum).name


def _trial_dir(run_root: Path, algorithm: str, seed: int, delta: float) -> Path:
    return (
        Path(run_root)
        / "algorithms"
        / algorithm
        / f"seed_{int(seed):03d}"
        / delta_label(delta)
    )


def _round_row(
    t: int,
    arm: int,
    reward: float,
    pull_index: int,
    counts: np.ndarray,
    sums: np.ndarray,
    metrics: dict[str, Any],
    *,
    next_arm: int | None,
    stop_eligible: bool,
    decision_eligible: bool,
    scheduled_check: bool,
    target_info: dict[str, Any] | None,
    target_deficit: np.ndarray | None,
    online_core_wall: float,
    online_core_cpu: float,
    stopping_check: dict[str, Any] | None = None,
) -> dict[str, Any]:
    threshold = {} if stopping_check is None else dict(stopping_check.get("threshold", {}))
    threshold_was_recorded = bool(
        stopping_check is not None and stopping_check.get("threshold_recorded", False)
    )
    confidence_boundary_was_recorded = bool(
        stopping_check is not None
        and stopping_check.get("confidence_boundary_recorded", False)
    )
    threshold_scalar = (
        float(threshold.get("threshold", math.nan))
        if threshold_was_recorded
        else math.nan
    )
    confidence_boundary_vector = (
        stopping_check.get("confidence_boundary_vector")
        if confidence_boundary_was_recorded
        else None
    )
    row: dict[str, Any] = {
        "t": int(t),
        "observed_arm_t": int(arm),
        "arm_pull_index": int(pull_index),
        "reward": float(reward),
        "next_arm_t_plus_1": None if next_arm is None else int(next_arm),
        "stop_eligible": bool(stop_eligible),
        "decision_eligible": bool(decision_eligible),
        "scheduled_stopping_check": bool(scheduled_check),
        "stopping_check_status": "scheduled_pending_or_recorded" if scheduled_check else "not_evaluated_by_schedule",
        "threshold_recorded": threshold_was_recorded,
        "threshold_kind": (
            None if not threshold_was_recorded else stopping_check.get("threshold_kind")
        ),
        "threshold_scalar": threshold_scalar,
        "threshold_formula_id": (
            None if not threshold_was_recorded else threshold.get("formula_id")
        ),
        "threshold_payload_json": (
            None
            if not threshold_was_recorded
            else json.dumps(threshold, ensure_ascii=False, sort_keys=True, default=str)
        ),
        "confidence_boundary_recorded": confidence_boundary_was_recorded,
        "confidence_boundary_vector_json": (
            None
            if confidence_boundary_vector is None
            else json.dumps(
                confidence_boundary_vector,
                ensure_ascii=False,
                default=str,
            )
        ),
        "confidence_boundary_formula_id": (
            None
            if not confidence_boundary_was_recorded
            else stopping_check.get("confidence_boundary_formula_id")
        ),
        "stopping_statistic_payload_json": (
            None
            if stopping_check is None
            else json.dumps(
                stopping_check.get("statistic", {}),
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        ),
        "stopping_margin": math.nan if stopping_check is None else float(stopping_check.get("margin", math.nan)),
        "stopping_crossed": None if stopping_check is None else bool(stopping_check.get("crossed", False)),
        "stopping_variants_payload_json": (
            None
            if stopping_check is None or "stopping_variants" not in stopping_check
            else json.dumps(
                stopping_check["stopping_variants"],
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        ),
        "winner_hat_online_available": metrics["winner_hat"] is not None,
        "winner_hat": metrics["winner_hat"],
        "online_core_wall_seconds_cumulative": float(online_core_wall),
        "online_core_cpu_seconds_cumulative": float(online_core_cpu),
        "target_solved_online": target_info is not None,
        "target_geometry_id": None if target_info is None else target_info.get("geometry_id"),
        "target_solver_success": None if target_info is None else bool(target_info.get("success", False)),
        "target_solver_nit": None if target_info is None else int(target_info.get("nit", 0)),
    }
    for index in range(len(counts)):
        row[f"n_{index}"] = int(counts[index])
        row[f"sum_{index}"] = float(sums[index])
        row[f"mu_hat_unconstrained_{index}"] = float(metrics["mu_hat_unconstrained"][index])
        row[f"mu_hat_{index}"] = float(metrics["mu_hat"][index])
        row[f"mu_boundary_hit_{index}"] = bool(metrics["mu_boundary_hit"][index])
        if target_info is not None:
            row[f"target_raw_{index}"] = float(target_info["w_raw"][index])
            row[f"target_{index}"] = float(target_info["w"][index])
            row[f"target_deficit_{index}"] = float(target_deficit[index]) if target_deficit is not None else math.nan
        else:
            row[f"target_raw_{index}"] = math.nan
            row[f"target_{index}"] = math.nan
            row[f"target_deficit_{index}"] = math.nan
    return row


def _materialize_rounds(
    recorder: TrialRecorder,
    mu_true: np.ndarray,
    sigma: np.ndarray,
    bounds: tuple[float, float],
    n_gh: int,
    output_dir: Path,
) -> dict[str, Any]:
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    frame = recorder.read_rounds()
    if frame.empty:
        return {
            "wall_seconds": time.perf_counter() - started_wall,
            "cpu_seconds": time.process_time() - started_cpu,
            "n_rows": 0,
            "parquet_sha256": None,
            "csv_gz_sha256": None,
        }
    frame = frame.sort_values("t").reset_index(drop=True)
    k = len(mu_true)
    pwin_columns = [[] for _ in range(k)]
    kl_columns = [[] for _ in range(k)]
    mu_unconstrained_columns = [[] for _ in range(k)]
    mu_columns = [[] for _ in range(k)]
    boundary_columns = [[] for _ in range(k)]
    winners: list[int | None] = []
    for _, row in frame.iterrows():
        counts = np.asarray([row[f"n_{arm}"] for arm in range(k)], dtype=int)
        sums = np.asarray([row[f"sum_{arm}"] for arm in range(k)], dtype=float)
        metrics = offline_round_metrics(
            counts,
            sums,
            mu_true,
            sigma,
            mu_bounds=bounds,
            n_gh=n_gh,
        )
        winners.append(metrics["winner_hat"])
        for arm in range(k):
            pwin_columns[arm].append(float(metrics["pwin_hat"][arm]))
            kl_columns[arm].append(float(metrics["kl_hat_to_true"][arm]))
            mu_unconstrained_columns[arm].append(float(metrics["mu_hat_unconstrained"][arm]))
            mu_columns[arm].append(float(metrics["mu_hat"][arm]))
            boundary_columns[arm].append(bool(metrics["mu_boundary_hit"][arm]))
    frame["winner_hat"] = pd.array(winners, dtype="Int64")
    for arm in range(k):
        frame[f"pwin_hat_{arm}"] = pwin_columns[arm]
        frame[f"kl_hat_to_true_{arm}"] = kl_columns[arm]
        frame[f"mu_hat_unconstrained_{arm}"] = mu_unconstrained_columns[arm]
        frame[f"mu_hat_{arm}"] = mu_columns[arm]
        frame[f"mu_boundary_hit_{arm}"] = boundary_columns[arm]
    parquet = output_dir / "round_metrics.parquet"
    csv_path = output_dir / "round_metrics.csv.gz"
    atomic_parquet(parquet, frame)
    atomic_csv_gz(csv_path, frame)
    return {
        "wall_seconds": time.perf_counter() - started_wall,
        "cpu_seconds": time.process_time() - started_cpu,
        "n_rows": len(frame),
        "parquet_sha256": sha256_file(parquet),
        "csv_gz_sha256": sha256_file(csv_path),
    }


def _parquet_safe_normalized(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.json_normalize(records, sep=".") if records else pd.DataFrame()
    for column in frame.columns:
        if frame[column].dtype != object:
            continue
        if any(isinstance(value, (dict, list, tuple, np.ndarray)) for value in frame[column] if value is not None):
            frame[column] = frame[column].map(
                lambda value: json.dumps(
                    value,
                    sort_keys=True,
                    default=lambda item: item.tolist() if isinstance(item, np.ndarray) else (
                        int(item) if isinstance(item, np.integer) else float(item)
                    ),
                )
                if isinstance(value, (dict, list, tuple, np.ndarray))
                else value
            )
    return frame


def _evaluate_stop(
    algorithm: str,
    delta: float,
    t: int,
    counts: np.ndarray,
    sums: np.ndarray,
    sample_lists: Sequence[Sequence[float]],
    sigma: np.ndarray,
    config: ExperimentConfig,
    active_arms: Sequence[int],
    *,
    mutate_se: bool,
    smoke_mode: bool,
    certificate_checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
    certificate_pause_requested: Callable[[], bool] | None = None,
    certificate_resume_bundle: dict[str, Any] | None = None,
    tas_p_ours_certificate_target: str = "tas_p_ours_certified",
    rho10_engine: SequentialCertificate | None = None,
) -> tuple[dict[str, Any], tuple[int, ...]]:
    bounds = tuple(float(x) for x in config.raw["model"]["mu_bounds"])
    _, mu_hat = constrained_means(counts, sums, bounds)
    k = len(mu_hat)
    if algorithm == "tas_p_ours" and is_rho10(config):
        if not np.array_equal(sigma, np.array([.2,.8,.2,.2,.2])):
            raise ValueError("rho10 certificate engine supports the known-variance Gaussian setting variances")
        engine = rho10_engine if rho10_engine is not None else SequentialCertificate()
        return engine.evaluate(counts,mu_hat,delta,sample_lists,caps=config.raw['certificate']['stage_caps_per_challenger'],checkpoint_callback=certificate_checkpoint_callback),tuple(active_arms)
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    if algorithm == "tas_kaufmann":
        threshold = chernoff_threshold(t, delta, k)
        statistic = mean_chernoff_statistic(counts, mu_hat, sigma)
        crossed = bool(statistic["z"] >= threshold["threshold"])
        active_after = tuple(active_arms)
    elif algorithm in {"tas_p_chernoff", "uniform_chernoff", "oracle_chernoff"}:
        threshold = chernoff_threshold(t, delta, k)
        statistic = wp_chernoff_statistic(
            counts,
            mu_hat,
            sigma,
            bounds=bounds,
            n_gh=int(config.raw["numerics"]["n_gh_final"]),
        )
        crossed = bool(statistic["z"] >= threshold["threshold"])
        active_after = tuple(active_arms)
    elif algorithm == "tas_p_ours":
        if tas_p_ours_certificate_target not in {
            "tas_p_ours_certified",
            "tas_p_ours_common_chernoff",
        }:
            raise ValueError(
                "tas_p_ours_certificate_target must be "
                "'tas_p_ours_certified' or 'tas_p_ours_common_chernoff'"
            )
        threshold = proposed_threshold(
            delta,
            sample_lists,
            mu_hat,
            sigma,
            mu_bounds=bounds,
            precision_schedule=config.raw["certificate"]["precision_bits_schedule"],
            prior_means=config.raw["certificate"]["prior_means"],
            prior_kappas=config.raw["certificate"]["prior_kappas"],
        )
        common_chernoff_threshold = chernoff_threshold(t, delta, k)
        certificate_target_threshold = (
            threshold
            if tas_p_ours_certificate_target == "tas_p_ours_certified"
            else common_chernoff_threshold
        )
        certificate_target_available = bool(
            math.isfinite(float(certificate_target_threshold["threshold"]))
            and (
                tas_p_ours_certificate_target == "tas_p_ours_common_chernoff"
                or threshold["certified"]
            )
        )
        if certificate_target_available:
            cap = int(
                config.raw["smoke"]["certificate_max_boxes_per_challenger"]
                if smoke_mode
                else config.raw["certificate"]["max_boxes_per_challenger"]
            )
            mesh = float(
                config.raw["smoke"]["certificate_mesh"]
                if smoke_mode
                else config.raw["certificate"]["mesh"]
            )
            bins_attempted = []
            statistic = None
            for validated_bins in config.raw["certificate"]["validated_bins_schedule"]:
                bins_attempted.append(int(validated_bins))
                statistic = evaluate_fixed_sigma_certificate(
                    counts,
                    mu_hat,
                    sigma,
                    float(certificate_target_threshold["threshold"]),
                    mu_bounds=bounds,
                    n_gh=int(config.raw["numerics"]["n_gh_final"]),
                    meshes=(mesh,),
                    stage_caps=tuple(int(x) for x in config.raw["certificate"]["stage_caps_per_challenger"]),
                    max_boxes_per_challenger=cap,
                    validated_bins=int(validated_bins),
                    checkpoint_callback=certificate_checkpoint_callback,
                    pause_requested=certificate_pause_requested,
                    resume_bundle=certificate_resume_bundle,
                )
                # Escalate only when the integration enclosure itself cannot
                # separate the empirical leader. Mesh/cap/non-crossing never
                # trigger a bins escalation.
                if statistic["status"] != "validated_empirical_leader_not_separated":
                    break
            assert statistic is not None
            statistic["validated_bins_attempted"] = bins_attempted
            statistic["validated_bins_escalation_reason"] = (
                "empirical_leader_interval_not_separated"
                if len(bins_attempted) > 1
                else "not_triggered"
            )
        else:
            statistic = {
                "z_lower": 0.0,
                "z_upper": math.inf,
                "certified": False,
                "status": "threshold_failed_closed",
                "formula_id": "known_sigma_wp_glr_certified_pinsker_primal_bb_v1",
                "boxes_evaluated": 0,
                "max_boxes_triggered": False,
                "leader": int(np.argmax(winner_probabilities(mu_hat, sigma))),
                "pinsker_can_authorize_crossing": False,
                "crossing_authorized_by": "none",
            }
        statistic["z"] = float(statistic["z_lower"])
        statistic["certificate_target_variant"] = tas_p_ours_certificate_target
        statistic["certificate_target_threshold"] = float(
            certificate_target_threshold["threshold"]
        )
        bnb_authorized = bool(
            statistic.get("crossing_authorized_by") == "full_known_gaussian_bnb"
            and statistic.get("pinsker_can_authorize_crossing") is False
        )
        certified_crossed = bool(
            threshold["certified"]
            and bnb_authorized
            and statistic["z_lower"] >= threshold["threshold"]
        )
        common_chernoff_crossed = bool(
            math.isfinite(float(common_chernoff_threshold["threshold"]))
            and bnb_authorized
            and statistic["z_lower"] >= common_chernoff_threshold["threshold"]
        )
        stopping_variants = {
            "tas_p_ours_certified": {
                "threshold": threshold,
                "crossed": certified_crossed,
                "margin": float(statistic["z_lower"] - threshold["threshold"]),
                "claim": "certified_native_threshold",
            },
            "tas_p_ours_common_chernoff": {
                "threshold": common_chernoff_threshold,
                "crossed": common_chernoff_crossed,
                "margin": float(
                    statistic["z_lower"] - common_chernoff_threshold["threshold"]
                ),
                "claim": "common_boundary_ablation_no_native_delta_pac_claim",
            },
        }
        crossed = certified_crossed
        active_after = tuple(active_arms)
    elif algorithm == "lucb":
        result = lucb_decision(counts, mu_hat, sigma, delta)
        threshold = {
            "threshold": math.nan,
            "certified": False,
            "status": "confidence_boundary_vector",
            "formula_id": result["formula_id"],
            "beta_i": result["beta"],
        }
        statistic = {
            "z": math.nan,
            "leader": int(result["best"]),
            "active_challenger": int(result["challenger"]),
            "status": "not_applicable_non_glr_lucb",
            "strict_margin": result["strict_margin"],
            "radius": result["radius"],
        }
        crossed = bool(result["stopped"])
        active_after = tuple(active_arms)
    elif algorithm == "successive_elimination":
        result = successive_elimination_update(active_arms, counts, mu_hat, sigma, delta)
        threshold = {
            "threshold": math.nan,
            "certified": False,
            "status": "confidence_boundary_vector",
            "formula_id": result["formula_id"],
            "beta_i": result["beta"],
        }
        statistic = {
            "z": math.nan,
            "leader": int(result["winner"] if result["winner"] is not None else np.argmax(mu_hat)),
            "status": "not_applicable_non_glr_successive_elimination",
            "active_before": result["active_before"],
            "active_after": result["active_after"],
            "eliminated": result["eliminated"],
            "radius": result["radius"],
        }
        crossed = bool(result["stopped"])
        active_after = tuple(result["active_after"] if mutate_se else active_arms)
    else:
        raise ValueError(f"unknown algorithm: {algorithm}")
    threshold_algorithm = algorithm not in {"lucb", "successive_elimination"}
    check = {
            "t": int(t),
            "algorithm": algorithm,
            "delta": float(delta),
            "statistic": statistic,
            "threshold": threshold,
            "crossed": crossed,
            "margin": float(statistic.get("z", math.nan) - threshold.get("threshold", math.nan)),
            "check_wall_seconds": time.perf_counter() - started_wall,
            "check_cpu_seconds": time.process_time() - started_cpu,
            "boxes_evaluated": int(statistic.get("boxes_evaluated", 0)),
            "max_boxes_triggered": bool(statistic.get("max_boxes_triggered", False)),
            "threshold_recorded": threshold_algorithm,
            "threshold_kind": (
                "scalar" if threshold_algorithm else None
            ),
            "threshold_scalar": (
                float(threshold.get("threshold", math.nan))
                if threshold_algorithm
                else math.nan
            ),
            "threshold_vector": None,
            "threshold_formula_id": (
                threshold.get("formula_id") if threshold_algorithm else None
            ),
            "confidence_boundary_recorded": not threshold_algorithm,
            "confidence_boundary_vector": (
                threshold.get("beta_i") if not threshold_algorithm else None
            ),
            "confidence_boundary_formula_id": (
                threshold.get("formula_id") if not threshold_algorithm else None
            ),
        }
    if algorithm == "tas_p_ours":
        check["stopping_variants"] = stopping_variants
    return check, active_after


def _persistent_binary_backtrack(
    algorithm: str,
    delta: float,
    scheduled_t: int,
    previous_scheduled_t: int,
    recorder: TrialRecorder,
    sigma: np.ndarray,
    config: ExperimentConfig,
    active_arms: Sequence[int],
    smoke_mode: bool,
    current_raw_row: dict[str, Any],
    *,
    crossing_variant: str | None = None,
    checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
    pause_requested: Callable[[], bool] | None = None,
    resume_bundle: dict[str, Any] | None = None,
    verify_inherited_lower_bound: bool = False,
) -> tuple[int | None, list[dict[str, Any]]]:
    """Locate an adjacent crossing by integer bisection under persistence."""
    raw = recorder.read_raw().sort_values("t").reset_index(drop=True)
    if raw.empty or int(raw["t"].max()) < int(current_raw_row["t"]):
        raw = pd.concat([raw, pd.DataFrame([current_raw_row])], ignore_index=True)
    initialization_total = int(config.raw["sampling"]["init_pulls_per_arm"]) * len(sigma)
    low = int(previous_scheduled_t)
    high = int(scheduled_t)
    rows: list[dict[str, Any]] = []
    resume_t: int | None = None
    certificate_resume_bundle: dict[str, Any] | None = None
    lower_bound_verified = not bool(verify_inherited_lower_bound)
    if resume_bundle is not None:
        identity = (
            resume_bundle.get("algorithm"),
            float(resume_bundle.get("delta")),
            int(resume_bundle.get("scheduled_t")),
            int(resume_bundle.get("previous_scheduled_t")),
            resume_bundle.get("crossing_variant"),
            bool(resume_bundle.get("verify_inherited_lower_bound", False)),
        )
        expected = (
            algorithm,
            float(delta),
            int(scheduled_t),
            int(previous_scheduled_t),
            crossing_variant,
            bool(verify_inherited_lower_bound),
        )
        if identity != expected:
            raise RuntimeError("binary backtrack resume bundle belongs to another bracket")
        low = int(resume_bundle["low"])
        high = int(resume_bundle["high"])
        rows = list(resume_bundle.get("rows", []))
        resume_t = resume_bundle.get("certificate_resume_t")
        certificate_resume_bundle = resume_bundle.get("certificate_resume_bundle")
        lower_bound_verified = bool(resume_bundle.get("lower_bound_verified", False))

    def progress(current_t: int | None, certificate_bundle: dict[str, Any] | None) -> dict[str, Any]:
        return {
            "schema_version": "persistent_binary_backtrack_resume_v1",
            "algorithm": algorithm,
            "delta": float(delta),
            "scheduled_t": int(scheduled_t),
            "previous_scheduled_t": int(previous_scheduled_t),
            "crossing_variant": crossing_variant,
            "verify_inherited_lower_bound": bool(verify_inherited_lower_bound),
            "lower_bound_verified": bool(lower_bound_verified),
            "low": int(low),
            "high": int(high),
            "rows": rows,
            "certificate_resume_t": current_t,
            "certificate_resume_bundle": certificate_bundle,
        }

    def evaluate_at(query_t: int) -> tuple[dict[str, Any], bool]:
        nonlocal resume_t, certificate_resume_bundle
        if query_t < initialization_total:
            raise ValueError("cannot evaluate a stopping predicate before initialization")
        prefix = raw.loc[raw["t"].astype(int) <= int(query_t)]
        counts = np.bincount(
            prefix["observed_arm_t"].astype(int).to_numpy(), minlength=len(sigma)
        ).astype(int)
        sums = np.zeros(len(sigma), dtype=float)
        samples: list[list[float]] = [[] for _ in range(len(sigma))]
        for item in prefix.itertuples(index=False):
            arm = int(item.observed_arm_t)
            value = float(item.reward)
            sums[arm] += value
            samples[arm].append(value)
        if pause_requested is not None and pause_requested() and resume_t != query_t:
            bundle = progress(query_t, None)
            if checkpoint_callback is not None:
                checkpoint_callback(bundle)
            raise CertificateSearchPaused(bundle)

        def certificate_checkpoint(bundle: dict[str, Any]) -> None:
            if checkpoint_callback is not None:
                checkpoint_callback(progress(query_t, bundle))

        try:
            check, _ = _evaluate_stop(
                algorithm,
                delta,
                query_t,
                counts,
                sums,
                samples,
                sigma,
                config,
                active_arms,
                mutate_se=False,
                smoke_mode=smoke_mode,
                certificate_checkpoint_callback=certificate_checkpoint,
                certificate_pause_requested=pause_requested,
                certificate_resume_bundle=(
                    certificate_resume_bundle if resume_t == query_t else None
                ),
                tas_p_ours_certificate_target=(
                    crossing_variant
                    if algorithm == "tas_p_ours" and crossing_variant is not None
                    else "tas_p_ours_certified"
                ),
            )
        except CertificateSearchPaused as error:
            bundle = progress(query_t, error.resume_bundle)
            if checkpoint_callback is not None:
                checkpoint_callback(bundle)
            raise CertificateSearchPaused(bundle)
        resume_t = None
        certificate_resume_bundle = None
        check["check_type"] = "persistent_binary_backtrack"
        check["backtrack_target_variant"] = crossing_variant
        rows.append(check)
        crossed = (
            bool(check["crossed"])
            if crossing_variant is None
            else bool(check["stopping_variants"][crossing_variant]["crossed"])
        )
        return check, crossed

    if not lower_bound_verified:
        check, low_crossed = evaluate_at(low)
        check["inherited_lower_bound_check"] = True
        lower_bound_verified = True
        if checkpoint_callback is not None:
            checkpoint_callback(progress(None, None))
        if low_crossed:
            check["inherited_equal_crossing"] = True
            check["inherited_predecessor_noncross_by_threshold_nesting"] = True
            rows.sort(key=lambda item: int(item["t"]))
            return int(low), rows

    while high - low > 1:
        middle = (low + high) // 2
        _, crossed = evaluate_at(middle)
        if crossed:
            high = middle
        else:
            low = middle
        if checkpoint_callback is not None:
            checkpoint_callback(progress(None, None))

    evaluated = {int(row["t"]) for row in rows}
    if low >= initialization_total and low not in evaluated:
        _, low_crossed = evaluate_at(low)
        if low_crossed:
            raise RuntimeError("binary predecessor crossed; persistence/bracket invariant failed")
    if high not in evaluated:
        _, high_crossed = evaluate_at(high)
        if not high_crossed:
            raise RuntimeError("binary right endpoint is not a certified crossing")
    rows.sort(key=lambda item: int(item["t"]))
    return int(high), rows


def _diagnostic_backtrack(
    algorithm: str,
    delta: float,
    scheduled_t: int,
    previous_scheduled_t: int,
    recorder: TrialRecorder,
    sigma: np.ndarray,
    config: ExperimentConfig,
    active_arms: Sequence[int],
    smoke_mode: bool,
    current_raw_row: dict[str, Any],
    *,
    crossing_variant: str | None = None,
    checkpoint_callback: Callable[[dict[str, Any]], None] | None = None,
    pause_requested: Callable[[], bool] | None = None,
    resume_bundle: dict[str, Any] | None = None,
    verify_inherited_lower_bound: bool = False,
) -> tuple[int | None, list[dict[str, Any]]]:
    if config.raw["stopping"].get("check_schedule_mode") == "instance_expected_probes_persistent_binary_v1":
        return _persistent_binary_backtrack(
            algorithm,
            delta,
            scheduled_t,
            previous_scheduled_t,
            recorder,
            sigma,
            config,
            active_arms,
            smoke_mode,
            current_raw_row,
            crossing_variant=crossing_variant,
            checkpoint_callback=checkpoint_callback,
            pause_requested=pause_requested,
            resume_bundle=resume_bundle,
            verify_inherited_lower_bound=verify_inherited_lower_bound,
        )
    raw = recorder.read_raw().sort_values("t").reset_index(drop=True)
    if raw.empty or int(raw["t"].max()) < int(current_raw_row["t"]):
        raw = pd.concat([raw, pd.DataFrame([current_raw_row])], ignore_index=True)
    k = len(sigma)
    counts = np.zeros(k, dtype=int)
    sums = np.zeros(k, dtype=float)
    samples: list[list[float]] = [[] for _ in range(k)]
    rows: list[dict[str, Any]] = [] if resume_bundle is None else list(resume_bundle["rows"])
    first_crossing: int | None = (
        None if resume_bundle is None else resume_bundle.get("first_crossing")
    )
    completed_t = 0 if resume_bundle is None else int(resume_bundle.get("completed_t", 0))
    resume_t = None if resume_bundle is None else resume_bundle.get("certificate_resume_t")
    certificate_resume_bundle = (
        None if resume_bundle is None else resume_bundle.get("certificate_resume_bundle")
    )
    initialization_total = int(config.raw["sampling"]["init_pulls_per_arm"]) * k
    start = max(initialization_total, int(previous_scheduled_t) + 1)
    legal_step = 2 if algorithm == "lucb" else 1

    def progress_bundle(
        *, current_t: int | None, certificate_bundle: dict[str, Any] | None
    ) -> dict[str, Any]:
        return {
            "schema_version": "main_frozen_block_backtrack_resume_v1",
            "algorithm": algorithm,
            "delta": float(delta),
            "scheduled_t": int(scheduled_t),
            "previous_scheduled_t": int(previous_scheduled_t),
            "crossing_variant": crossing_variant,
            "completed_t": int(completed_t),
            "first_crossing": first_crossing,
            "rows": rows,
            "certificate_resume_t": current_t,
            "certificate_resume_bundle": certificate_bundle,
        }

    if resume_bundle is not None:
        identity = (
            resume_bundle.get("algorithm"),
            float(resume_bundle.get("delta")),
            int(resume_bundle.get("scheduled_t")),
            int(resume_bundle.get("previous_scheduled_t")),
            resume_bundle.get("crossing_variant"),
        )
        expected = (
            algorithm,
            float(delta),
            int(scheduled_t),
            int(previous_scheduled_t),
            crossing_variant,
        )
        if identity != expected:
            raise RuntimeError("backtrack resume bundle belongs to a different block")

    for raw_row in raw.itertuples(index=False):
        arm = int(raw_row.observed_arm_t)
        value = float(raw_row.reward)
        counts[arm] += 1
        sums[arm] += value
        samples[arm].append(value)
        t = int(raw_row.t)
        if t < start or t > scheduled_t or (algorithm == "lucb" and t % 2 != 0):
            continue
        if t <= completed_t:
            continue
        if pause_requested is not None and pause_requested() and resume_t != t:
            bundle = progress_bundle(current_t=t, certificate_bundle=None)
            if checkpoint_callback is not None:
                checkpoint_callback(bundle)
            raise CertificateSearchPaused(bundle)

        def certificate_checkpoint(bundle: dict[str, Any]) -> None:
            if checkpoint_callback is not None:
                checkpoint_callback(progress_bundle(current_t=t, certificate_bundle=bundle))

        try:
            check, _ = _evaluate_stop(
                algorithm,
                delta,
                t,
                counts.copy(),
                sums.copy(),
                [list(x) for x in samples],
                sigma,
                config,
                active_arms,
                mutate_se=False,
                smoke_mode=smoke_mode,
                certificate_checkpoint_callback=certificate_checkpoint,
                certificate_pause_requested=pause_requested,
                certificate_resume_bundle=(
                    certificate_resume_bundle if resume_t == t else None
                ),
                tas_p_ours_certificate_target=(
                    crossing_variant
                    if algorithm == "tas_p_ours" and crossing_variant is not None
                    else "tas_p_ours_certified"
                ),
            )
        except CertificateSearchPaused as error:
            bundle = progress_bundle(current_t=t, certificate_bundle=error.resume_bundle)
            if checkpoint_callback is not None:
                checkpoint_callback(bundle)
            raise CertificateSearchPaused(bundle)
        resume_t = None
        certificate_resume_bundle = None
        check["check_type"] = "frozen_block_backtrack"
        check["backtrack_target_variant"] = crossing_variant
        rows.append(check)
        completed_t = t
        variant_crossed = (
            bool(check["crossed"])
            if crossing_variant is None
            else bool(check["stopping_variants"][crossing_variant]["crossed"])
        )
        if variant_crossed:
            first_crossing = t
            break
        if checkpoint_callback is not None:
            checkpoint_callback(progress_bundle(current_t=None, certificate_bundle=None))
    if first_crossing is not None:
        predecessor = first_crossing - legal_step
        if not any(int(row["t"]) == predecessor for row in rows) and predecessor >= start:
            raise AssertionError("backtrack did not retain the adjacent predecessor check")
    return first_crossing, rows


def run_trial(
    config: ExperimentConfig,
    run_root: Path,
    algorithm: str,
    delta: float,
    base_seed_id: int,
    *,
    resume: bool = False,
    smoke_observation_budget: int | None = None,
    oracle_target: dict[str, Any] | None = None,
    external_pause_requested: Callable[[], bool] | None = None,
    expected_stop_estimate: dict[str, Any] | None = None,
    shared_trajectory_source: Path | None = None,
) -> dict[str, Any]:
    if algorithm not in config.algorithm_order:
        raise ValueError(f"unknown algorithm {algorithm}")
    if float(delta) not in config.deltas:
        raise ValueError("delta not present in frozen config")
    rho10_mode = algorithm == "tas_p_ours" and is_rho10(config)
    rho10_engine = SequentialCertificate() if rho10_mode else None
    smoke_mode = smoke_observation_budget is not None
    trial_dir = _trial_dir(run_root, algorithm, base_seed_id, delta)
    complete_marker = trial_dir / "COMPLETE"
    if (trial_dir / "CENSORED").exists():
        raise RuntimeError("Legacy capped trial cannot be reused; choose a fresh output root")
    if complete_marker.exists():
        existing = json.loads((trial_dir / "trial_summary.json").read_text(encoding="utf-8"))
        if (existing.get('config_hash'), existing.get('algorithm'), existing.get('base_seed_id'), existing.get('delta')) != (config.config_hash, algorithm, int(base_seed_id), float(delta)) or (rho10_mode and existing.get('rule_id') != RULE_ID):
            raise RuntimeError('Completed trial belongs to another stopping/configuration version')
        if rho10_mode and existing.get('evaluation_mode') == 'certified_historical_replay':
            raise RuntimeError('Migrated history is an evaluation artifact; use a fresh run root')
        return existing
    if trial_dir.exists() and any(trial_dir.iterdir()) and not resume:
        raise FileExistsError("incomplete trial exists; use resume=True or choose a fresh output root")
    trial_dir.mkdir(parents=True, exist_ok=True)

    instance = config.instance
    mu_true = np.asarray(instance["mu"], dtype=float)
    sigma = np.asarray(instance["sigma_known"], dtype=float)
    k = len(mu_true)
    init_pulls_per_arm = int(config.raw["sampling"]["init_pulls_per_arm"])
    initialization_order = tuple(
        int(arm) for arm in config.raw["sampling"]["initialization_order"]
    )
    initialization_total = init_pulls_per_arm * k
    uses_expected_schedule = (
        config.raw["stopping"].get("check_schedule_mode")
        == "instance_expected_probes_persistent_binary_v1"
    )
    if uses_expected_schedule:
        if expected_stop_estimate is None:
            if not smoke_mode:
                raise ValueError("formal TaS-P (ours) trial requires the shared expected-stop estimate")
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
    else:
        expected_stop_time = None
        if expected_stop_estimate is not None:
            raise ValueError("the six-algorithm every-round config does not accept a sparse estimate")
    bounds = tuple(float(x) for x in config.raw["model"]["mu_bounds"])
    n_gh = int(config.raw["numerics"]["n_gh_final"])
    reward_streams = ArmwiseRewardStreams(base_seed_id, mu_true, sigma)
    categorical_rng = oracle_generator(base_seed_id)
    recorder = TrialRecorder(trial_dir, int(config.raw["storage"]["raw_chunk_observations"]))
    checkpoints = CheckpointStore(trial_dir / "checkpoint")
    ledger = PhaseLedger()
    tracker = CumulativeCTracking(k) if algorithm in {"tas_kaufmann", "tas_p_chernoff", "tas_p_ours"} else None
    counts = np.zeros(k, dtype=int)
    sums = np.zeros(k, dtype=float)
    samples: list[list[float]] = [[] for _ in range(k)]
    active_arms: tuple[int, ...] = tuple(range(k))
    pending_lucb_pair: list[int] = []
    next_arm: int | None = 0
    stopping_checks: list[dict[str, Any]] = []
    t = 0
    stopped = False
    tau_online_grid: int | None = None
    tau_backtracked: int | None = None
    tau_online_grid_common_chernoff: int | None = None
    tau_backtracked_common_chernoff: int | None = None
    recommendation: int | None = None
    previous_scheduled_t = initialization_total - 1 if uses_expected_schedule else 0
    last_checkpoint_wall = time.perf_counter()
    end_to_end_seconds_prior = 0.0
    resumed_epochs = 0
    oracle_precompute_seconds = 0.0
    inflight_scheduled_check = False
    inflight_scheduled_check_stage: str | None = None
    inflight_native_check: dict[str, Any] | None = None
    inflight_common_check: dict[str, Any] | None = None
    inflight_backtrack_results: dict[str, dict[str, Any]] = {}
    certificate_resume_bundle: dict[str, Any] | None = None
    backtrack_resume_bundle: dict[str, Any] | None = None
    replay_rounds: pd.DataFrame | None = None
    replay_raw: pd.DataFrame | None = None
    shared_trajectory_prefix: dict[str, Any] | None = None
    epoch_started = time.perf_counter()

    if algorithm == "oracle_chernoff":
        if oracle_target is None:
            oracle_target = load_frozen_oracle_target(config)
        if not bool(oracle_target.get("allocation_accepted_for_sampling", False)):
            raise RuntimeError("frozen Oracle target was not accepted for sampling")

    if resume:
        state = checkpoints.load_latest()
        if state is None:
            raise RuntimeError("resume requested but no checksum-valid checkpoint exists")
        if state.get("config_hash") != config.config_hash or (rho10_mode and state.get("rule_id") != RULE_ID):
            raise RuntimeError('Refusing legacy or mismatched checkpoint for rho10')
        if (state.get("algorithm"), state.get("delta"), state.get("base_seed_id")) != (algorithm, float(delta), int(base_seed_id)):
            raise RuntimeError("Checkpoint belongs to a different algorithm, delta or seed")
        t = int(state["t"])
        counts = np.asarray(state["counts"], dtype=int)
        sums = np.asarray(state["sums"], dtype=float)
        active_arms = tuple(int(x) for x in state["active_arms"])
        pending_lucb_pair = [int(x) for x in state["pending_lucb_pair"]]
        next_arm = None if state["next_arm"] is None else int(state["next_arm"])
        stopping_checks = list(state["stopping_checks"])
        previous_scheduled_t = int(state["previous_scheduled_t"])
        tau_online_grid = state["tau_online_grid"]
        tau_backtracked = state["tau_backtracked"]
        tau_online_grid_common_chernoff = state.get(
            "tau_online_grid_common_chernoff"
        )
        tau_backtracked_common_chernoff = state.get(
            "tau_backtracked_common_chernoff"
        )
        recommendation = state["recommendation"]
        stopped = bool(state["stopped"])
        reward_streams.load_state_dict(state["reward_streams"])
        categorical_rng.bit_generator.state = state["categorical_rng_state"]
        recorder.load_state_dict(state["recorder"])
        samples = [[] for _ in range(k)]
        recovered_raw = recorder.read_raw()
        if not recovered_raw.empty:
            if "t" not in recovered_raw.columns:
                raise RuntimeError("checkpoint recorder raw history lacks t column")
            recovered_raw = recovered_raw.sort_values("t")
        for row in recovered_raw.itertuples(index=False):
            samples[int(row.observed_arm_t)].append(float(row.reward))
        if len(recovered_raw) != t:
            raise RuntimeError("checkpoint recorder does not contain exactly t observations")
        ledger.load_state_dict(state["phase_ledger"])
        if tracker is not None:
            tracker.load_state_dict(state["tracker"])
        end_to_end_seconds_prior = float(state["online_end_to_end_seconds_cumulative"])
        resumed_epochs = int(state["resumed_epochs"]) + 1
        inflight_scheduled_check = bool(state.get("inflight_scheduled_check", False))
        inflight_scheduled_check_stage = state.get("inflight_scheduled_check_stage")
        if inflight_scheduled_check and inflight_scheduled_check_stage is None:
            inflight_scheduled_check_stage = "native"
        inflight_native_check = state.get("inflight_native_check")
        inflight_common_check = state.get("inflight_common_check")
        inflight_backtrack_results = dict(state.get("inflight_backtrack_results", {}))
        certificate_resume_bundle = state.get("certificate_resume_bundle")
        backtrack_resume_bundle = state.get("backtrack_resume_bundle")
        if state.get("expected_stop_estimate") != expected_stop_estimate:
            raise RuntimeError("checkpoint expected-stop estimate differs from this invocation")
        shared_trajectory_prefix = state.get("shared_trajectory_prefix")
        if shared_trajectory_prefix is not None:
            if shared_trajectory_source is None:
                raise RuntimeError(
                    "cross-delta resume requires the original shared trajectory source"
                )
            (
                replay_rounds,
                replay_raw,
                loaded_shared_trajectory_prefix,
            ) = _load_shared_trajectory_prefix(
                Path(shared_trajectory_source),
                config,
                algorithm,
                float(delta),
                int(base_seed_id),
            )
            if loaded_shared_trajectory_prefix != shared_trajectory_prefix:
                raise RuntimeError(
                    "cross-delta resume source identity differs from its checkpoint"
                )
    elif shared_trajectory_source is not None:
        replay_rounds, replay_raw, shared_trajectory_prefix = _load_shared_trajectory_prefix(
            Path(shared_trajectory_source),
            config,
            algorithm,
            float(delta),
            int(base_seed_id),
        )
        if uses_expected_schedule:
            atomic_json(trial_dir / "cross_delta_reuse_manifest.json", shared_trajectory_prefix)

    pause = PauseFlag()
    prior_handlers: dict[int, Any] = {}
    for signum in (signal.SIGTERM, signal.SIGINT):
        prior_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, pause.handler)

    def state_payload() -> dict[str, Any]:
        return {
            "config_hash": config.config_hash,
            "rule_id": RULE_ID if rho10_mode else "legacy",
            "algorithm": algorithm, "delta": float(delta), "base_seed_id": int(base_seed_id),
            "t": t,
            "counts": counts,
            "sums": sums,
            "active_arms": active_arms,
            "pending_lucb_pair": pending_lucb_pair,
            "next_arm": next_arm,
            "stopping_checks": stopping_checks,
            "previous_scheduled_t": previous_scheduled_t,
            "tau_online_grid": tau_online_grid,
            "tau_backtracked": tau_backtracked,
            "tau_online_grid_common_chernoff": tau_online_grid_common_chernoff,
            "tau_backtracked_common_chernoff": tau_backtracked_common_chernoff,
            "recommendation": recommendation,
            "stopped": stopped,
            "reward_streams": reward_streams.state_dict(),
            "categorical_rng_state": categorical_rng.bit_generator.state,
            "recorder": recorder.state_dict(),
            "phase_ledger": ledger.state_dict(),
            "tracker": None if tracker is None else tracker.state_dict(),
            "online_end_to_end_seconds_cumulative": end_to_end_seconds_prior + time.perf_counter() - epoch_started,
            "resumed_epochs": resumed_epochs,
            "inflight_scheduled_check": inflight_scheduled_check,
            "inflight_scheduled_check_stage": inflight_scheduled_check_stage,
            "inflight_native_check": inflight_native_check,
            "inflight_common_check": inflight_common_check,
            "inflight_backtrack_results": inflight_backtrack_results,
            "certificate_resume_bundle": certificate_resume_bundle,
            "backtrack_resume_bundle": backtrack_resume_bundle,
            "expected_stop_estimate": expected_stop_estimate,
            "shared_trajectory_prefix": shared_trajectory_prefix,
        }

    def choose_adaptive_arm() -> tuple[int, dict[str, Any] | None, np.ndarray | None]:
        nonlocal pending_lucb_pair
        _, mu_hat = constrained_means(counts, sums, bounds)
        if algorithm in {"tas_kaufmann", "tas_p_chernoff", "tas_p_ours"}:
            with ledger.measure("target_solve_and_ctracking"):
                target = plugin_target(
                    algorithm,
                    mu_hat,
                    sigma,
                    n_gh=n_gh,
                    rel_step=float(config.raw["numerics"]["rel_step_final"]),
                    min_weight=float(config.raw["sampling"]["min_weight"]),
                    forced_mass=float(config.raw["sampling"]["forced_mass"]),
                    global_t=t,
                )
                arm, deficit = tracker.choose(counts - init_pulls_per_arm, target["w"])
            return arm, target, deficit
        if algorithm == "uniform_chernoff":
            minimum = int(np.min(counts))
            return int(np.flatnonzero(counts == minimum)[0]), None, None
        if algorithm == "oracle_chernoff":
            with ledger.measure("oracle_categorical_choice"):
                arm = int(categorical_rng.choice(k, p=np.asarray(oracle_target["w"], dtype=float)))
            return arm, None, None
        if algorithm == "lucb":
            if not pending_lucb_pair:
                with ledger.measure("lucb_pair_decision"):
                    decision = lucb_decision(counts, mu_hat, sigma, delta)
                    pending_lucb_pair = [int(decision["pair"][0]), int(decision["pair"][1])]
            return pending_lucb_pair.pop(0), None, None
        if algorithm == "successive_elimination":
            active_counts = [(int(counts[arm]), int(arm)) for arm in active_arms]
            return min(active_counts)[1], None, None
        raise AssertionError("unreachable algorithm")

    def pause_is_requested() -> bool:
        return bool(
            pause.requested
            or (external_pause_requested is not None and external_pause_requested())
        )

    def restore_cached_next_arm(
        cached_row: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        """Restore the exact post-observation allocation decision from a prefix."""

        nonlocal next_arm
        value = cached_row.get("next_arm_t_plus_1")
        if value is None or pd.isna(value):
            next_arm = None
            return None, None
        candidate = int(value)
        target, deficit = _cached_target(cached_row, k)
        if algorithm == "oracle_chernoff":
            with ledger.measure("shared_trajectory_oracle_rng_replay"):
                generated = int(
                    categorical_rng.choice(k, p=np.asarray(oracle_target["w"], dtype=float))
                )
            if generated != candidate:
                raise RuntimeError("shared Oracle trajectory RNG mismatch")
        elif algorithm == "uniform_chernoff":
            expected = int(np.flatnonzero(counts == np.min(counts))[0])
            if expected != candidate:
                raise RuntimeError("shared Uniform trajectory mismatch")
        elif algorithm in {"tas_kaufmann", "tas_p_chernoff", "tas_p_ours"}:
            if target is None or deficit is None:
                raise RuntimeError("shared TaS trajectory lacks its stored allocation target")
            if int(np.argmax(deficit)) != candidate:
                raise RuntimeError("shared TaS C-tracking decision mismatch")
            tracker.cumulative_target = deficit + (counts - init_pulls_per_arm)
            tracker.steps = int(t - initialization_total + 1)
        next_arm = candidate
        return target, deficit

    def finish_scheduled_check(
        current_raw: dict[str, Any],
        metrics: dict[str, Any],
        decision_eligible: bool,
        replay_cached_row: dict[str, Any] | None = None,
    ) -> bool:
        """Finish one already-recorded scheduled state; False means paused."""
        nonlocal active_arms, certificate_resume_bundle, inflight_scheduled_check
        nonlocal inflight_scheduled_check_stage, inflight_native_check, inflight_common_check
        nonlocal inflight_backtrack_results, backtrack_resume_bundle
        nonlocal stopped, tau_online_grid, tau_backtracked, recommendation
        nonlocal tau_online_grid_common_chernoff, tau_backtracked_common_chernoff
        nonlocal previous_scheduled_t, next_arm, status, last_checkpoint_wall
        inflight_scheduled_check = True
        if inflight_scheduled_check_stage is None:
            inflight_scheduled_check_stage = "native"

        def certificate_checkpoint(bundle: dict[str, Any]) -> None:
            nonlocal certificate_resume_bundle
            certificate_resume_bundle = bundle
            checkpoints.save(state_payload(), "certificate_bnb_queue_checkpoint")

        if inflight_scheduled_check_stage == "native":
            try:
                with ledger.measure("scheduled_stopping_check"):
                    inflight_native_check, active_arms = _evaluate_stop(
                        algorithm,
                        delta,
                        t,
                        counts.copy(),
                        sums.copy(),
                        [list(x) for x in samples],
                        sigma,
                        config,
                        active_arms,
                        mutate_se=True,
                        smoke_mode=smoke_mode,
                        certificate_checkpoint_callback=certificate_checkpoint,
                        certificate_pause_requested=pause_is_requested,
                        certificate_resume_bundle=certificate_resume_bundle,
                        tas_p_ours_certificate_target="tas_p_ours_certified",
                        rho10_engine=rho10_engine,
                    )
            except CertificateSearchPaused as error:
                certificate_resume_bundle = error.resume_bundle
                status = "paused_certificate_bnb_incomplete_resumable"
                checkpoints.save(state_payload(), status)
                return False
            certificate_resume_bundle = None
            if (
                algorithm == "tas_p_ours"
                and not rho10_mode
                and tau_online_grid_common_chernoff is None
                and not bool(
                    inflight_native_check["stopping_variants"]
                    ["tas_p_ours_common_chernoff"]["crossed"]
                )
            ):
                inflight_scheduled_check_stage = "common_chernoff"
            else:
                inflight_scheduled_check_stage = "finalize"

        if inflight_scheduled_check_stage == "common_chernoff":
            try:
                with ledger.measure(
                    "offline_common_chernoff_diagnostic_scheduled_check"
                ):
                    inflight_common_check, _ = _evaluate_stop(
                        algorithm,
                        delta,
                        t,
                        counts.copy(),
                        sums.copy(),
                        [list(x) for x in samples],
                        sigma,
                        config,
                        active_arms,
                        mutate_se=False,
                        smoke_mode=smoke_mode,
                        certificate_checkpoint_callback=certificate_checkpoint,
                        certificate_pause_requested=pause_is_requested,
                        certificate_resume_bundle=certificate_resume_bundle,
                        tas_p_ours_certificate_target="tas_p_ours_common_chernoff",
                    )
            except CertificateSearchPaused as error:
                certificate_resume_bundle = error.resume_bundle
                status = "paused_certificate_bnb_incomplete_resumable"
                checkpoints.save(state_payload(), status)
                return False
            certificate_resume_bundle = None
            inflight_scheduled_check_stage = "finalize"

        if inflight_native_check is None:
            raise RuntimeError("scheduled stop finalization lacks its native check")
        check = inflight_native_check
        check["check_type"] = "scheduled_online"
        if inflight_common_check is not None:
            inflight_common_check["check_type"] = "scheduled_online_common_chernoff_dedicated"
        common_crossing_check = (
            inflight_common_check if inflight_common_check is not None else check
        )

        def backtrack_checkpoint(bundle: dict[str, Any]) -> None:
            nonlocal backtrack_resume_bundle
            backtrack_resume_bundle = bundle
            checkpoints.save(state_payload(), "frozen_block_backtrack_checkpoint")

        common_key = "tas_p_ours_common_chernoff"
        native_key = (
            "tas_p_ours_certified" if algorithm == "tas_p_ours" else "native"
        )
        resume_crossing_variant = (
            None
            if backtrack_resume_bundle is None
            else backtrack_resume_bundle.get("crossing_variant")
        )
        allowed_resume_variants = {native_key}
        if algorithm == "tas_p_ours":
            allowed_resume_variants.add(common_key)
        if (
            resume_crossing_variant is not None
            and resume_crossing_variant not in allowed_resume_variants
        ):
            raise RuntimeError(
                "binary backtrack resume bundle has an unknown crossing variant"
            )

        common_crossed = (
            algorithm == "tas_p_ours"
            and bool(
                common_crossing_check["stopping_variants"][common_key]["crossed"]
            )
        )
        if resume_crossing_variant == common_key and not common_crossed:
            raise RuntimeError(
                "common-Chernoff backtrack resume bundle has no matching crossing"
            )
        if resume_crossing_variant == native_key and not bool(check["crossed"]):
            raise RuntimeError(
                "native backtrack resume bundle has no matching crossing"
            )

        common_backtrack_unresolved = (
            common_crossed
            and tau_online_grid_common_chernoff is None
            and common_key not in inflight_backtrack_results
        )
        if (
            resume_crossing_variant == native_key
            and common_backtrack_unresolved
        ):
            raise RuntimeError(
                "native backtrack resume bundle precedes unresolved "
                "common-Chernoff backtrack"
            )

        if (
            algorithm == "tas_p_ours"
            and bool(
                common_crossing_check["stopping_variants"]
                ["tas_p_ours_common_chernoff"]["crossed"]
            )
            and (
                tau_online_grid_common_chernoff is None
                or resume_crossing_variant == common_key
                or common_key in inflight_backtrack_results
            )
        ):
            tau_online_grid_common_chernoff = t
            if common_key not in inflight_backtrack_results:
                use_inherited_common_lower = bool(
                    shared_trajectory_prefix is not None
                    and previous_scheduled_t
                    < int(shared_trajectory_prefix["minimum_probe_time"])
                    and shared_trajectory_prefix.get(
                        "source_tau_backtracked_common_chernoff"
                    )
                    is not None
                )
                common_previous_t = (
                    int(shared_trajectory_prefix["source_tau_backtracked_common_chernoff"])
                    if use_inherited_common_lower
                    else previous_scheduled_t
                )
                try:
                    with ledger.measure("offline_frozen_block_backtrack_common_chernoff"):
                        common_tau, common_backtrack_rows = _diagnostic_backtrack(
                            algorithm,
                            delta,
                            t,
                            common_previous_t,
                            recorder,
                            sigma,
                            config,
                            active_arms,
                            smoke_mode,
                            current_raw,
                            crossing_variant=common_key,
                            checkpoint_callback=backtrack_checkpoint,
                            pause_requested=pause_is_requested,
                            resume_bundle=backtrack_resume_bundle,
                            verify_inherited_lower_bound=use_inherited_common_lower,
                        )
                except CertificateSearchPaused as error:
                    backtrack_resume_bundle = error.resume_bundle
                    status = "paused_frozen_block_backtrack_incomplete_resumable"
                    checkpoints.save(state_payload(), status)
                    return False
                inflight_backtrack_results[common_key] = {
                    "tau": common_tau,
                    "rows": common_backtrack_rows,
                }
                backtrack_resume_bundle = None
            tau_backtracked_common_chernoff = inflight_backtrack_results[common_key]["tau"]
            if tau_backtracked_common_chernoff is None:
                raise AssertionError(
                    "common-Chernoff scheduled crossing was not reproduced "
                    "by its frozen-block backtrack"
                )
        if bool(check["crossed"]):
            tau_online_grid = t
            recommendation = int(check["statistic"]["leader"])
            native_key = (
                "tas_p_ours_certified" if algorithm == "tas_p_ours" else "native"
            )
            if rho10_mode:
                inflight_backtrack_results[native_key] = {"tau": t, "rows": []}
            if native_key not in inflight_backtrack_results:
                use_inherited_native_lower = bool(
                    shared_trajectory_prefix is not None
                    and previous_scheduled_t
                    < int(shared_trajectory_prefix["minimum_probe_time"])
                )
                native_previous_t = (
                    int(shared_trajectory_prefix["source_tau_backtracked"])
                    if use_inherited_native_lower
                    else previous_scheduled_t
                )
                try:
                    with ledger.measure("offline_frozen_block_backtrack"):
                        native_tau, native_rows = _diagnostic_backtrack(
                            algorithm,
                            delta,
                            t,
                            native_previous_t,
                            recorder,
                            sigma,
                            config,
                            active_arms,
                            smoke_mode,
                            current_raw,
                            crossing_variant=(
                                "tas_p_ours_certified"
                                if algorithm == "tas_p_ours"
                                else None
                            ),
                            checkpoint_callback=backtrack_checkpoint,
                            pause_requested=pause_is_requested,
                            resume_bundle=backtrack_resume_bundle,
                            verify_inherited_lower_bound=use_inherited_native_lower,
                        )
                except CertificateSearchPaused as error:
                    backtrack_resume_bundle = error.resume_bundle
                    status = "paused_frozen_block_backtrack_incomplete_resumable"
                    checkpoints.save(state_payload(), status)
                    return False
                inflight_backtrack_results[native_key] = {
                    "tau": native_tau,
                    "rows": native_rows,
                }
                backtrack_resume_bundle = None
            tau_backtracked = inflight_backtrack_results[native_key]["tau"]
            stopped = True
            status = "stopped"
        stopping_checks.append(check)
        if inflight_common_check is not None:
            stopping_checks.append(inflight_common_check)
        for key in ("tas_p_ours_common_chernoff", "tas_p_ours_certified", "native"):
            if key in inflight_backtrack_results:
                stopping_checks.extend(inflight_backtrack_results[key]["rows"])
        certificate_resume_bundle = None
        backtrack_resume_bundle = None
        inflight_scheduled_check = False
        inflight_scheduled_check_stage = None
        inflight_native_check = None
        inflight_common_check = None
        inflight_backtrack_results = {}
        previous_scheduled_t = t
        target_info = None
        target_deficit = None
        if not stopped and initialization_total <= t:
            if replay_cached_row is not None:
                target_info, target_deficit = restore_cached_next_arm(
                    replay_cached_row
                )
            if next_arm is None:
                next_arm, target_info, target_deficit = choose_adaptive_arm()
        final_row = _round_row(
            t,
            int(current_raw["observed_arm_t"]),
            float(current_raw["reward"]),
            int(current_raw["arm_pull_index"]),
            counts,
            sums,
            metrics,
            next_arm=next_arm,
            stop_eligible=True,
            decision_eligible=decision_eligible,
            scheduled_check=True,
            target_info=target_info,
            target_deficit=target_deficit,
            online_core_wall=ledger.core_wall,
            online_core_cpu=ledger.core_cpu,
            stopping_check=check,
        )
        recorder.replace_last_round(final_row)
        recorder.maybe_seal()
        if not rho10_mode or stopped or t % int(config.raw['checkpoint']['observations']) == 0 or time.perf_counter()-last_checkpoint_wall >= float(config.raw['checkpoint']['active_seconds']):
            checkpoints.save(state_payload(), "stopped" if stopped else "scheduled_stopping_check_complete")
        last_checkpoint_wall = time.perf_counter()
        return True

    status = "running"
    try:
        while not stopped:
            if inflight_scheduled_check:
                if not recorder.raw_buffer or not recorder.round_buffer:
                    raise RuntimeError("in-flight certificate checkpoint lacks its uncommitted scheduled row")
                current_raw = dict(recorder.raw_buffer[-1])
                metrics = offline_round_metrics(
                    counts,
                    sums,
                    mu_true,
                    sigma,
                    mu_bounds=bounds,
                    n_gh=n_gh,
                )
                finished = finish_scheduled_check(current_raw, metrics, decision_eligible=True)
                if not finished:
                    break
                continue
            if pause_is_requested():
                status = "paused_external_incomplete_resumable"
                checkpoints.save(state_payload(), pause.signal_name or "external_pause")
                break
            if smoke_mode and t >= int(smoke_observation_budget):
                status = "incomplete_smoke_observation_budget"
                checkpoints.save(state_payload(), status)
                break

            if replay_rounds is not None and t < len(replay_rounds):
                assert replay_raw is not None
                cached_round = replay_rounds.iloc[t].to_dict()
                cached_raw = replay_raw.iloc[t]
                if int(cached_raw["t"]) != t + 1:
                    raise RuntimeError("shared trajectory replay time mismatch")
                if t < initialization_total:
                    expected_arm = int(initialization_order[t])
                else:
                    if next_arm is None:
                        raise RuntimeError("shared trajectory lacks the prior next-arm decision")
                    expected_arm = int(next_arm)
                observed_arm = int(cached_raw["observed_arm_t"])
                if observed_arm != expected_arm:
                    raise RuntimeError("shared trajectory observed-arm mismatch")
                with ledger.measure("shared_trajectory_replay"):
                    reward, pull_index = reward_streams.draw(observed_arm)
                    if (
                        reward != float(cached_raw["reward"])
                        or pull_index != int(cached_raw["arm_pull_index"])
                    ):
                        raise RuntimeError("shared trajectory reward stream mismatch")
                    counts[observed_arm] += 1
                    sums[observed_arm] += reward
                    samples[observed_arm].append(reward)
                    t += 1
                for arm_index in range(k):
                    if (
                        int(cached_round[f"n_{arm_index}"]) != int(counts[arm_index])
                        or float(cached_round[f"sum_{arm_index}"]) != float(sums[arm_index])
                    ):
                        raise RuntimeError("shared trajectory sufficient-statistic mismatch")
                next_arm = None
                metrics = {
                    "winner_hat": (
                        None
                        if cached_round.get("winner_hat") is None
                        or pd.isna(cached_round.get("winner_hat"))
                        else int(cached_round["winner_hat"])
                    ),
                    "mu_hat_unconstrained": np.asarray(
                        [cached_round[f"mu_hat_unconstrained_{arm}"] for arm in range(k)],
                        dtype=float,
                    ),
                    "mu_hat": np.asarray(
                        [cached_round[f"mu_hat_{arm}"] for arm in range(k)], dtype=float
                    ),
                    "mu_boundary_hit": np.asarray(
                        [cached_round[f"mu_boundary_hit_{arm}"] for arm in range(k)],
                        dtype=bool,
                    ),
                }
                decision_eligible = bool(t >= initialization_total)
                if uses_expected_schedule:
                    scheduled = bool(
                        decision_eligible
                        and t
                        == next_probe_time(
                            int(expected_stop_time),
                            initialization_total,
                            previous_scheduled_t,
                            (
                                None
                                if shared_trajectory_prefix is None
                                else int(shared_trajectory_prefix["minimum_probe_time"])
                            ),
                        )
                    )
                else:
                    scheduled = bool(
                        decision_eligible
                        and t
                        % int(config.raw["stopping"]["check_interval_observations"])
                        == 0
                    )
                current_raw = {
                    "t": t,
                    "observed_arm_t": observed_arm,
                    "arm_pull_index": pull_index,
                    "reward": reward,
                }
                if scheduled:
                    preliminary_row = _clear_cached_stopping_fields(
                        cached_round,
                        scheduled=True,
                        decision_eligible=decision_eligible,
                    )
                    recorder.append(current_raw, preliminary_row, seal_if_full=False)
                    finished = finish_scheduled_check(
                        current_raw,
                        metrics,
                        decision_eligible,
                        replay_cached_row=cached_round,
                    )
                    if not finished:
                        break
                    continue
                target_info = None
                target_deficit = None
                if t >= initialization_total:
                    target_info, target_deficit = restore_cached_next_arm(cached_round)
                    if next_arm is None:
                        next_arm, target_info, target_deficit = choose_adaptive_arm()
                round_row = _round_row(
                    t,
                    observed_arm,
                    reward,
                    pull_index,
                    counts,
                    sums,
                    metrics,
                    next_arm=next_arm,
                    stop_eligible=False,
                    decision_eligible=decision_eligible,
                    scheduled_check=False,
                    target_info=target_info,
                    target_deficit=target_deficit,
                    online_core_wall=ledger.core_wall,
                    online_core_cpu=ledger.core_cpu,
                )
                recorder.append(current_raw, round_row)
                checkpoint_due = (
                    t % int(config.raw["checkpoint"]["observations"]) == 0
                    or time.perf_counter() - last_checkpoint_wall
                    >= float(config.raw["checkpoint"]["active_seconds"])
                )
                if checkpoint_due:
                    checkpoints.save(state_payload(), "shared_trajectory_replay_cadence")
                    last_checkpoint_wall = time.perf_counter()
                continue

            if t < initialization_total:
                next_arm = initialization_order[t]
                target_info = None
                target_deficit = None
            elif next_arm is None:
                next_arm, target_info, target_deficit = choose_adaptive_arm()
            else:
                target_info = None
                target_deficit = None

            observed_arm = int(next_arm)
            with ledger.measure("reward_generation_and_state_update"):
                reward, pull_index = reward_streams.draw(observed_arm)
                counts[observed_arm] += 1
                sums[observed_arm] += reward
                samples[observed_arm].append(reward)
                t += 1
            next_arm = None
            metrics = offline_round_metrics(
                counts,
                sums,
                mu_true,
                sigma,
                mu_bounds=bounds,
                n_gh=n_gh,
            )
            pair_midpoint = algorithm == "lucb" and len(pending_lucb_pair) == 1
            decision_eligible = bool(t >= initialization_total and not pair_midpoint)
            if uses_expected_schedule:
                scheduled = bool(
                    decision_eligible
                    and t
                    == next_probe_time(
                        int(expected_stop_time),
                        initialization_total,
                        previous_scheduled_t,
                        (
                            None
                            if shared_trajectory_prefix is None
                            else int(shared_trajectory_prefix["minimum_probe_time"])
                        ),
                    )
                )
            else:
                scheduled = bool(
                    t >= initialization_total
                    and t % int(config.raw["stopping"]["check_interval_observations"]) == 0
                    and decision_eligible
                )
            stop_eligible = scheduled

            if scheduled:
                current_raw = {
                    "t": t,
                    "observed_arm_t": observed_arm,
                    "arm_pull_index": pull_index,
                    "reward": reward,
                }
                preliminary_row = _round_row(
                    t,
                    observed_arm,
                    reward,
                    pull_index,
                    counts,
                    sums,
                    metrics,
                    next_arm=None,
                    stop_eligible=True,
                    decision_eligible=decision_eligible,
                    scheduled_check=True,
                    target_info=None,
                    target_deficit=None,
                    online_core_wall=ledger.core_wall,
                    online_core_cpu=ledger.core_cpu,
                )
                recorder.append(current_raw, preliminary_row, seal_if_full=False)
                finished = finish_scheduled_check(current_raw, metrics, decision_eligible)
                if not finished:
                    break
                continue

            if not stopped and initialization_total <= t:
                next_arm, target_info, target_deficit = choose_adaptive_arm()

            round_row = _round_row(
                t,
                observed_arm,
                reward,
                pull_index,
                counts,
                sums,
                metrics,
                next_arm=next_arm,
                stop_eligible=stop_eligible,
                decision_eligible=decision_eligible,
                scheduled_check=scheduled,
                target_info=target_info,
                target_deficit=target_deficit,
                online_core_wall=ledger.core_wall,
                online_core_cpu=ledger.core_cpu,
            )
            recorder.append(
                {
                    "t": t,
                    "observed_arm_t": observed_arm,
                    "arm_pull_index": pull_index,
                    "reward": reward,
                },
                round_row,
            )
            checkpoint_due = (
                t % int(config.raw["checkpoint"]["observations"]) == 0
                or time.perf_counter() - last_checkpoint_wall
                >= float(config.raw["checkpoint"]["active_seconds"])
            )
            if checkpoint_due or stopped:
                checkpoints.save(state_payload(), "stopped" if stopped else "cadence")
                last_checkpoint_wall = time.perf_counter()
    finally:
        for signum, handler in prior_handlers.items():
            signal.signal(signum, handler)

    stopping_variant_summary = (
        {
            "tas_p_ours_certified": {
                "statistic": "certified_wp_glr_lower_bound",
                "threshold_formula_id": "joint_known_variance_normal_mixture_regret_arb_v1",
                "tau_online_grid": tau_online_grid,
                "tau_backtracked_block_exact": tau_backtracked,
                "terminates_sampling_driver": True,
                "global_exact_first_passage_claimed": False,
                "claim": "certified_native_threshold",
            },
            "tas_p_ours_common_chernoff": {
                "statistic": "certified_wp_glr_lower_bound",
                "threshold_formula_id": "chernoff_polynomial_alpha1p1_c1_kminus1_tplus1_v1",
                "tau_online_grid": tau_online_grid_common_chernoff,
                "tau_backtracked_block_exact": tau_backtracked_common_chernoff,
                "terminates_sampling_driver": False,
                "global_exact_first_passage_claimed": False,
                "claim": "common_boundary_ablation_no_native_delta_pac_claim",
            },
        }
        if algorithm == "tas_p_ours"
        else None
    )

    if inflight_scheduled_check:
        # Do not seal the preliminary scheduled row: resume must replace it
        # after continuing the exact same certificate queue.
        summary = {
            "schema_version": "normal_known_variance_public_trial_summary_v3",
            "plan_version": "normal_known_variance_public_uncapped_v1",
            "config_hash": config.config_hash,
            "algorithm": algorithm,
            "algorithm_position": config.algorithm_order.index(algorithm) + 1,
            "delta": float(delta),
            "base_seed_id": int(base_seed_id),
            "status": status,
            "stopped": False,
            "tau_online_grid": None,
            "tau_backtracked_block_exact": None,
            "tau_online_grid_common_chernoff": tau_online_grid_common_chernoff,
            "tau_backtracked_block_exact_common_chernoff": tau_backtracked_common_chernoff,
            "stopping_variants": stopping_variant_summary,
            "global_exact_first_passage_claimed": False,
            "persistent_crossing_assumption_applied": bool(uses_expected_schedule),
            "expected_stop_estimate": expected_stop_estimate,
            "shared_trajectory_prefix": shared_trajectory_prefix,
            "cross_delta_probe_floor_t_final": (
                None
                if shared_trajectory_prefix is None or not uses_expected_schedule
                else int(shared_trajectory_prefix["minimum_probe_time"])
            ),
            "shared_trajectory_observations_replayed": (
                0
                if shared_trajectory_prefix is None
                else min(int(t), int(shared_trajectory_prefix["source_t_final"]))
            ),
            "t_final": int(t),
            "counts_final": counts.tolist(),
            "online_core_wall_seconds": ledger.core_wall,
            "online_core_cpu_seconds": ledger.core_cpu,
            "online_end_to_end_wall_seconds": end_to_end_seconds_prior + time.perf_counter() - epoch_started,
            "offline_materialization_wall_seconds": 0.0,
            "resume_epochs": resumed_epochs,
            "n_stopping_checks": len(stopping_checks),
            "certificate_bnb_resume_bundle_present": certificate_resume_bundle is not None,
            "smoke_mode": smoke_mode,
            "smoke_observation_budget": smoke_observation_budget,
        }
        atomic_json(trial_dir / "trial_summary.json", summary)
        atomic_json(trial_dir / "seed_manifest.json", seed_manifest(base_seed_id, k))
        atomic_json(trial_dir / "environment.json", environment_snapshot())
        atomic_json(
            trial_dir / "INCOMPLETE_RESUMABLE.json",
            {
                "status": status,
                "resume": True,
                "checkpoint": "checkpoint/checkpoint_manifest.json",
                "inflight_certificate_bnb": True,
            },
        )
        return summary

    recorder_info = recorder.finalize()
    # Seal information must itself be checkpointed. Otherwise an interrupted
    # smoke/budget run could resume from a pre-seal buffer while the same rows
    # already exist in a committed chunk.
    checkpoints.save(state_payload(), "post_chunk_seal_final_state")
    checks_frame = _parquet_safe_normalized(stopping_checks)
    atomic_parquet(trial_dir / "stopping_checks.parquet", checks_frame)
    atomic_csv_gz(trial_dir / "stopping_checks.csv.gz", checks_frame)
    online_end_to_end = end_to_end_seconds_prior + time.perf_counter() - epoch_started
    materialization = _materialize_rounds(recorder, mu_true, sigma, bounds, n_gh, trial_dir)
    true_pwin = winner_probabilities(mu_true, sigma, n_gh=max(n_gh, 256))
    if stopped and recommendation is None and np.all(counts > 0):
        _, final_mu = constrained_means(counts, sums, bounds)
        recommendation = int(
            np.argmax(final_mu)
            if algorithm in {"tas_kaufmann", "lucb", "successive_elimination"}
            else np.argmax(winner_probabilities(final_mu, sigma, n_gh=n_gh))
        )
    summary = {
        "schema_version": "normal_known_variance_public_trial_summary_v3",
        "plan_version": "normal_known_variance_public_uncapped_v1",
        "config_hash": config.config_hash,
        "algorithm": algorithm,
        "algorithm_position": config.algorithm_order.index(algorithm) + 1,
        "delta": float(delta),
        "base_seed_id": int(base_seed_id),
        "status": status,
        "stopped": bool(stopped),
        "censored": False,
        "censoring_reason": None,
        "observation_cap": None,
        "observations_used": int(t),
        "tau_online_grid": tau_online_grid,
        "tau_backtracked_block_exact": tau_backtracked,
        "tau_online_grid_common_chernoff": tau_online_grid_common_chernoff,
        "tau_backtracked_block_exact_common_chernoff": tau_backtracked_common_chernoff,
        "stopping_variants": stopping_variant_summary,
        "global_exact_first_passage_claimed": False,
        "persistent_crossing_assumption_applied": bool(uses_expected_schedule),
        "expected_stop_estimate": expected_stop_estimate,
        "shared_trajectory_prefix": shared_trajectory_prefix,
        "cross_delta_probe_floor_t_final": (
            None
            if shared_trajectory_prefix is None or not uses_expected_schedule
            else int(shared_trajectory_prefix["minimum_probe_time"])
        ),
        "shared_trajectory_observations_replayed": (
            0
            if shared_trajectory_prefix is None
            else min(int(t), int(shared_trajectory_prefix["source_t_final"]))
        ),
        "t_final": int(t),
        "recommendation": recommendation,
        "true_winner": int(np.argmax(true_pwin)),
        "error": None if recommendation is None else bool(recommendation != int(np.argmax(true_pwin))),
        "counts_final": counts.tolist(),
        "online_core_wall_seconds": ledger.core_wall,
        "online_core_cpu_seconds": ledger.core_cpu,
        "online_end_to_end_wall_seconds": online_end_to_end,
        "offline_materialization_wall_seconds": materialization["wall_seconds"] + ledger.offline_wall,
        "offline_materialization_cpu_seconds": materialization["cpu_seconds"] + ledger.offline_cpu,
        "offline_backtrack_wall_seconds": ledger.offline_wall,
        "offline_backtrack_cpu_seconds": ledger.offline_cpu,
        "phase_ledger": ledger.state_dict(),
        "resume_epochs": resumed_epochs,
        "oracle_precompute_seconds": oracle_precompute_seconds,
        "oracle_target": oracle_target if algorithm == "oracle_chernoff" else None,
        "n_stopping_checks": len(stopping_checks),
        "recorder": recorder_info,
        "materialization": materialization,
        "true_pwin": true_pwin.tolist(),
        "smoke_mode": smoke_mode,
        "smoke_observation_budget": smoke_observation_budget,
        "checkpoint_policy": {
            "rolling_full_snapshots": checkpoints.retain_recent,
            "completed_trial_full_snapshots": 1,
            "ledger": "checkpoint/checkpoint_ledger.jsonl",
        },
    }
    if rho10_mode:
        summary.update(rule_id=RULE_ID,primary_stopping_time="tau_certified_rho10",tau_primary=tau_online_grid,tau_certified_rho10=tau_online_grid,threshold_formula_id=RHO10_FORMULA_ID,rho=10,global_exact_first_passage_claimed=bool(stopped),evaluation_mode="online_sequential_certified",first_passage_scope=config.raw["stopping"]["first_passage_scope"],counts_at_stop=counts.tolist() if stopped else None)
        summary['stopping_variants']['tas_p_ours_certified'].update(threshold_formula_id=RHO10_FORMULA_ID,tau_certified_rho10=tau_online_grid,global_exact_first_passage_claimed=bool(stopped),claim='certified_fixed_rho10_threshold')
        if stopped:
            final_check=stopping_checks[-1]
            summary.update(threshold_at_stop=final_check['threshold']['threshold'],z_lower_at_stop=final_check['statistic']['z_lower'])
    atomic_json(trial_dir / "trial_summary.json", summary)
    atomic_json(trial_dir / "seed_manifest.json", seed_manifest(base_seed_id, k))
    atomic_json(trial_dir / "environment.json", environment_snapshot())
    checksums = [
        Path("trial_summary.json"),
        Path("seed_manifest.json"),
        Path("environment.json"),
        Path("chunk_manifest.json"),
        Path("round_metrics.parquet"),
        Path("round_metrics.csv.gz"),
        Path("stopping_checks.parquet"),
        Path("stopping_checks.csv.gz"),
        Path("cross_delta_reuse_manifest.json"),
    ]
    if stopped:
        checkpoint_manifest = checkpoints.finalize()
        checksums.extend(
            [
                Path("checkpoint/checkpoint_manifest.json"),
                Path("checkpoint/checkpoint_ledger.jsonl"),
                Path("checkpoint") / str(checkpoint_manifest["latest_path"]),
            ]
        )
    write_checksums(trial_dir, checksums)
    if stopped:
        incomplete_marker = trial_dir / "INCOMPLETE_RESUMABLE.json"
        if incomplete_marker.exists():
            incomplete_marker.unlink()
        complete_marker.write_text("COMPLETE\n", encoding="utf-8")
    else:
        atomic_json(
            trial_dir / "INCOMPLETE_RESUMABLE.json",
            {"status": status, "resume": True, "checkpoint": "checkpoint/checkpoint_manifest.json"},
        )
    return summary
