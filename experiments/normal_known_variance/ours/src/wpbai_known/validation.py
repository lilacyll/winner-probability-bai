from __future__ import annotations

from .outcomes import uncapped_record_errors, first_passage_claim_errors

import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .runner import delta_label
from .storage import sha256_file
from .stopping_schedule import scheduled_probe_times_through


def _record(checks: list[dict[str, Any]], name: str, passed: bool, detail: str) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})


def _validate_checksum_manifest(trial_dir: Path, checks: list[dict[str, Any]]) -> None:
    manifest = Path(trial_dir) / "checksums.sha256"
    _record(checks, "checksums_manifest_exists", manifest.is_file(), str(manifest))
    if not manifest.is_file():
        return
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            expected, relative = line.split("  ", 1)
        except ValueError:
            _record(checks, f"checksum_line_{line_number}", False, line)
            continue
        relative_path = Path(relative)
        safe = not relative_path.is_absolute() and ".." not in relative_path.parts
        path = Path(trial_dir) / relative_path
        actual = sha256_file(path) if safe and path.is_file() else None
        _record(
            checks,
            f"checksum:{relative}",
            bool(safe and actual == expected),
            str(actual),
        )


def _validate_final_checkpoint(trial_dir: Path, checks: list[dict[str, Any]]) -> None:
    root = Path(trial_dir) / "checkpoint"
    manifest_path = root / "checkpoint_manifest.json"
    ledger_path = root / "checkpoint_ledger.jsonl"
    _record(checks, "checkpoint_manifest_exists", manifest_path.is_file(), str(manifest_path))
    _record(checks, "checkpoint_ledger_exists", ledger_path.is_file(), str(ledger_path))
    if not manifest_path.is_file():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    latest = root / str(manifest.get("latest_path", ""))
    actual = sha256_file(latest) if latest.is_file() else None
    _record(
        checks,
        "checkpoint_latest_checksum",
        actual == manifest.get("latest_sha256"),
        str(actual),
    )
    _record(checks, "checkpoint_finalized", manifest.get("finalized") is True, str(manifest.get("finalized")))
    retained_files = [
        path for path in root.glob("checkpoint_*.json") if path.name != "checkpoint_manifest.json"
    ]
    _record(checks, "checkpoint_one_full_after_complete", len(retained_files) == 1, str(len(retained_files)))


def _validate_cross_delta_reuse(
    trial_dir: Path,
    summary: dict[str, Any],
    config: ExperimentConfig,
    checks: list[dict[str, Any]],
) -> int | None:
    prefix = summary.get("shared_trajectory_prefix")
    _record(
        checks,
        "no_backtracked_crossing_checkpoint",
        not (trial_dir / "continuation_checkpoint_at_backtracked_crossing.json").exists(),
        "online t_final checkpoint only",
    )
    if prefix is None:
        return None
    stopping = config.raw["stopping"]
    optimized = (
        summary.get("algorithm") == "tas_p_ours"
        and stopping.get("check_schedule_mode")
        == "instance_expected_probes_persistent_binary_v1"
    )
    _record(checks, "cross_delta_schema", prefix.get("schema_version") == "cross_delta_online_checkpoint_reuse_v2", str(prefix.get("schema_version")))
    if optimized:
        for manifest_key, config_key in (
            ("source_policy", "cross_delta_source_policy"),
            ("source_state_policy", "cross_delta_source_state"),
            ("probe_floor_policy", "cross_delta_probe_floor"),
            ("source_write_policy", "cross_delta_source_write_policy"),
            ("target_write_policy", "cross_delta_target_write_policy"),
        ):
            _record(checks, f"cross_delta_contract:{manifest_key}", prefix.get(manifest_key) == stopping.get(config_key), str(prefix.get(manifest_key)))
    manifest_path = trial_dir / "cross_delta_reuse_manifest.json"
    if optimized:
        _record(checks, "cross_delta_manifest_exists", manifest_path.is_file(), str(manifest_path))
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            _record(checks, "cross_delta_manifest_matches_summary", manifest == prefix, "exact JSON match")
    target_delta = float(summary["delta"])
    delta_order = list(config.deltas)
    target_position = delta_order.index(target_delta)
    expected_source = None if target_position == 0 else float(delta_order[target_position - 1])
    _record(checks, "cross_delta_immediate_predecessor", target_position > 0 and float(prefix["source_delta"]) == expected_source, str(prefix.get("source_delta")))
    _record(checks, "cross_delta_target_identity", float(prefix["target_delta"]) == target_delta and prefix["algorithm"] == summary["algorithm"] and int(prefix["base_seed_id"]) == int(summary["base_seed_id"]), "delta/algorithm/seed")
    source_t_final = int(prefix["source_t_final"])
    _record(checks, "cross_delta_online_endpoint", int(prefix["source_tau_backtracked"]) <= int(prefix["source_tau_online_grid"]) == source_t_final, str(source_t_final))
    if optimized:
        _record(checks, "cross_delta_probe_floor", int(prefix["minimum_probe_time"]) == source_t_final and summary.get("cross_delta_probe_floor_t_final") == source_t_final, str(source_t_final))
    _record(checks, "cross_delta_source_read_only_policy", prefix.get("source_write_policy") == "read_only_never_overwrite", str(prefix.get("source_write_policy")))
    source = Path(prefix["source_trial_dir"])
    source_files = {
        "source_summary_sha256": source / "trial_summary.json",
        "source_round_metrics_sha256": source / "round_metrics.parquet",
        "source_chunk_manifest_sha256": source / "chunk_manifest.json",
        "source_checkpoint_manifest_sha256": source / "checkpoint/checkpoint_manifest.json",
        "source_validation_report_sha256": source / "validation_report.json",
    }
    for field, path in source_files.items():
        expected = prefix.get(field)
        if expected is not None:
            _record(checks, f"cross_delta_source_unchanged:{field}", path.is_file() and sha256_file(path) == expected, str(path))
    return source_t_final


def validate_trial(trial_dir: Path, config: ExperimentConfig) -> dict[str, Any]:
    if config.raw['stopping'].get('check_schedule_mode') == 'every_round_rho10_certified_v1':
        from .rho10.validation import validate_trial as validate_rho10
        return validate_rho10(trial_dir,config)
    trial_dir = Path(trial_dir)
    checks: list[dict[str, Any]] = []
    summary_path = trial_dir / "trial_summary.json"
    _record(checks, "summary_exists", summary_path.is_file(), str(summary_path))
    if not summary_path.is_file():
        return {"passed": False, "checks": checks}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _record(checks, "config_hash", summary.get("config_hash") == config.config_hash, summary.get("config_hash"))
    lifecycle_errors = uncapped_record_errors(summary)
    claim_errors = first_passage_claim_errors(summary, config.raw["stopping"])
    _record(checks, "uncapped_record_invariants", not lifecycle_errors, repr(lifecycle_errors))
    _record(checks, "conditional_first_passage_claim", not claim_errors, repr(claim_errors))
    if lifecycle_errors or claim_errors:
        return {"passed": False, "checks": checks, "summary": summary}
    minimum_probe_time = _validate_cross_delta_reuse(trial_dir, summary, config, checks)
    frame = pd.read_parquet(trial_dir / "round_metrics.parquet")
    csv_frame = pd.read_csv(trial_dir / "round_metrics.csv.gz")
    _record(checks, "round_mirror_row_count", len(frame) == len(csv_frame), f"{len(frame)} vs {len(csv_frame)}")
    _record(checks, "round_t_contiguous", frame["t"].tolist() == list(range(1, len(frame) + 1)), "t=1..n")
    k = len(config.instance["mu"])
    count_sum = frame[[f"n_{arm}" for arm in range(k)]].sum(axis=1).to_numpy()
    _record(checks, "counts_sum_equals_t", np.array_equal(count_sum, frame["t"].to_numpy()), "all rows")
    pwin_columns = [f"pwin_hat_{arm}" for arm in range(k)]
    if all(column in frame for column in pwin_columns):
        complete = frame[pwin_columns].notna().all(axis=1)
        winners = np.argmax(frame.loc[complete, pwin_columns].to_numpy(), axis=1)
        stored = frame.loc[complete, "winner_hat"].astype(int).to_numpy()
        _record(checks, "winner_argmax_pwin", np.array_equal(winners, stored), f"n={len(stored)}")
        sums = frame.loc[complete, pwin_columns].sum(axis=1).to_numpy()
        _record(checks, "pwin_sums_one", bool(np.all(np.abs(sums - 1.0) <= 5e-12)), f"max_error={np.max(np.abs(sums-1.0), initial=0.0)}")
    check_frame = pd.read_parquet(trial_dir / "stopping_checks.parquet")
    if not check_frame.empty:
        scheduled = check_frame[check_frame["check_type"] == "scheduled_online"]
        expected_mode = (
            config.raw["stopping"].get("check_schedule_mode")
            == "instance_expected_probes_persistent_binary_v1"
        )
        interval = None if expected_mode else int(config.raw["stopping"]["check_interval_observations"])
        if expected_mode:
            estimate = summary["expected_stop_estimate"]
            expected_t = scheduled_probe_times_through(
                int(estimate["expected_stop_time_observations"]),
                int(estimate["initialization_total"]),
                int(summary["t_final"]),
                minimum_probe_time,
            )
            actual_t = scheduled["t"].astype(int).tolist()
            _record(checks, "scheduled_grid", actual_t == expected_t, f"actual={actual_t}, expected={expected_t}")
        else:
            _record(checks, "scheduled_grid", bool(np.all(scheduled["t"].astype(int) % int(interval) == 0)), f"m={interval}")
        algorithm = str(summary["algorithm"])
        non_glr = algorithm in {"lucb", "successive_elimination"}
        threshold_columns = {"threshold_recorded", "threshold_kind", "threshold_formula_id"}
        if not non_glr:
            _record(
                checks,
                "threshold_record_columns",
                threshold_columns.issubset(set(scheduled.columns)),
                repr(sorted(threshold_columns)),
            )
            _record(
                checks,
                "threshold_recorded_at_every_scheduled_check",
                bool(scheduled["threshold_recorded"].fillna(False).astype(bool).all()),
                f"n={len(scheduled)}",
            )
            _record(
                checks,
                "threshold_formula_present_at_every_scheduled_check",
                bool(scheduled["threshold_formula_id"].notna().all()),
                f"n={len(scheduled)}",
            )
        if interval == 1 and not non_glr and algorithm != "tas_p_ours":
            initialization_total = int(config.raw["sampling"]["init_pulls_per_arm"]) * k
            expected_t = frame.loc[
                (frame["t"].astype(int) >= initialization_total)
                & frame["decision_eligible"].astype(bool),
                "t",
            ].astype(int).tolist()
            actual_t = scheduled["t"].astype(int).tolist()
            _record(
                checks,
                "every_legal_round_has_scheduled_threshold",
                actual_t == expected_t,
                f"actual={len(actual_t)}, expected={len(expected_t)}",
            )
            round_scheduled = frame.loc[frame["scheduled_stopping_check"].astype(bool)]
            _record(
                checks,
                "round_metrics_embed_threshold_at_every_legal_round",
                "threshold_recorded" in round_scheduled
                and bool(round_scheduled["threshold_recorded"].fillna(False).astype(bool).all()),
                f"n={len(round_scheduled)}",
            )
        if non_glr:
            statuses = set(scheduled.get("statistic.status", pd.Series(dtype=str)).astype(str))
            _record(checks, "non_glr_status", all(item.startswith("not_applicable_non_glr") for item in statuses), repr(statuses))
            _record(
                checks,
                "non_glr_not_labeled_as_threshold",
                "threshold_recorded" in scheduled
                and bool((~scheduled["threshold_recorded"].fillna(False).astype(bool)).all()),
                f"n={len(scheduled)}",
            )
            _record(
                checks,
                "confidence_boundary_vector_recorded",
                "confidence_boundary_vector" in scheduled
                and bool(scheduled["confidence_boundary_recorded"].fillna(False).astype(bool).all())
                and bool(scheduled["confidence_boundary_vector"].notna().all()),
                f"n={len(scheduled)}",
            )
        else:
            z_values = scheduled["statistic.z"].astype(float)
            valid_z = np.isfinite(z_values)
            certified_inf_count = 0
            if algorithm == "tas_p_ours":
                certified_inf_columns = {
                    "statistic.z_lower",
                    "statistic.z_upper",
                    "statistic.certified",
                    "statistic.status",
                    "statistic.boxes_active",
                    "statistic.boxes_pruned_objective",
                    "statistic.max_boxes_triggered",
                    "statistic.crossing_authorized_by",
                    "statistic.pinsker_can_authorize_crossing",
                    "threshold_scalar",
                    "stopping_variants.tas_p_ours_certified.crossed",
                }
                if certified_inf_columns.issubset(scheduled.columns):
                    z_lower = scheduled["statistic.z_lower"].astype(float)
                    z_upper = scheduled["statistic.z_upper"].astype(float)
                    threshold_values = scheduled["threshold_scalar"].astype(float)
                    safe_certified_inf = (
                        np.isposinf(z_values)
                        & np.isposinf(z_lower)
                        & np.isfinite(z_upper)
                        & np.isfinite(threshold_values)
                        & (z_upper >= threshold_values)
                        & scheduled["statistic.certified"].fillna(False).astype(bool)
                        & scheduled["statistic.status"].eq("certified_above_threshold")
                        & scheduled["statistic.crossing_authorized_by"].eq(
                            "full_known_gaussian_bnb"
                        )
                        & (
                            ~scheduled["statistic.pinsker_can_authorize_crossing"]
                            .fillna(True)
                            .astype(bool)
                        )
                        & (
                            ~scheduled["statistic.max_boxes_triggered"]
                            .fillna(True)
                            .astype(bool)
                        )
                        & (
                            scheduled["statistic.boxes_active"]
                            .fillna(-1)
                            .astype(float)
                            == 0.0
                        )
                        & (
                            scheduled["statistic.boxes_pruned_objective"]
                            .fillna(0)
                            .astype(float)
                            > 0.0
                        )
                        & scheduled[
                            "stopping_variants.tas_p_ours_certified.crossed"
                        ].fillna(False).astype(bool)
                    )
                    valid_z = valid_z | safe_certified_inf
                    certified_inf_count = int(np.sum(safe_certified_inf))
            _record(
                checks,
                "glr_finite_at_checks",
                bool(np.all(valid_z)),
                f"n={len(scheduled)}, certified_inf_sentinel={certified_inf_count}",
            )
            _record(
                checks,
                "scalar_threshold_recorded",
                "threshold_scalar" in scheduled
                and bool(np.isfinite(scheduled["threshold_scalar"].astype(float)).all()),
                f"n={len(scheduled)}",
            )
        if algorithm == "tas_p_ours":
            required = {
                "stopping_variants.tas_p_ours_certified.threshold.threshold",
                "stopping_variants.tas_p_ours_certified.crossed",
                "stopping_variants.tas_p_ours_common_chernoff.threshold.threshold",
                "stopping_variants.tas_p_ours_common_chernoff.crossed",
                "statistic.pinsker_can_authorize_crossing",
                "statistic.crossing_authorized_by",
            }
            _record(
                checks,
                "tas_p_ours_dual_threshold_columns",
                required.issubset(check_frame.columns),
                repr(sorted(required - set(check_frame.columns))),
            )
            if required.issubset(check_frame.columns):
                _record(
                    checks,
                    "tas_p_ours_pinsker_reference_only",
                    bool(
                        (~check_frame["statistic.pinsker_can_authorize_crossing"]
                         .fillna(True).astype(bool)).all()
                    ),
                    "all checks must record false",
                )
                crossed_rows = check_frame[
                    check_frame[
                        "stopping_variants.tas_p_ours_certified.crossed"
                    ].fillna(False).astype(bool)
                    | check_frame[
                        "stopping_variants.tas_p_ours_common_chernoff.crossed"
                    ].fillna(False).astype(bool)
                ]
                _record(
                    checks,
                    "tas_p_ours_all_crossings_bnb_authorized",
                    bool(
                        (
                            crossed_rows["statistic.crossing_authorized_by"]
                            == "full_known_gaussian_bnb"
                        ).all()
                    ),
                    f"crossed_rows={len(crossed_rows)}",
                )
            variants = summary.get("stopping_variants") or {}
            _record(
                checks,
                "tas_p_ours_dual_summary",
                {
                    "tas_p_ours_certified",
                    "tas_p_ours_common_chernoff",
                }.issubset(variants),
                repr(sorted(variants)),
            )
            _record(
                checks,
                "tas_p_ours_native_tau_alias",
                summary.get("tau_online_grid")
                == (variants.get("tas_p_ours_certified") or {}).get("tau_online_grid"),
                repr(summary.get("tau_online_grid")),
            )
            common_tau = summary.get("tau_online_grid_common_chernoff")
            common_backtrack = summary.get(
                "tau_backtracked_block_exact_common_chernoff"
            )
            if common_tau is not None:
                _record(
                    checks,
                    "tas_p_ours_common_backtrack_not_after_online",
                    common_backtrack is not None
                    and int(common_backtrack) <= int(common_tau),
                    f"{common_backtrack} <= {common_tau}",
                )
                common_rows = check_frame[
                    check_frame.get(
                        "backtrack_target_variant",
                        pd.Series(index=check_frame.index, dtype=object),
                    )
                    == "tas_p_ours_common_chernoff"
                ]
                through_crossing = common_rows[
                    common_rows["t"].astype(int) <= int(common_backtrack)
                ].sort_values("t")
                initialization_total = (
                    int(config.raw["sampling"]["init_pulls_per_arm"]) * k
                )
                adjacent = bool(
                    (
                        int(common_backtrack) == initialization_total
                        and len(through_crossing) >= 1
                        and int(through_crossing["t"].astype(int).iloc[-1])
                        == initialization_total
                    )
                    or (
                        len(through_crossing) >= 2
                        and through_crossing["t"].astype(int).iloc[-1]
                        - through_crossing["t"].astype(int).iloc[-2]
                        == 1
                    )
                )
                inherited_equal = bool(
                    summary.get("shared_trajectory_prefix") is not None
                    and common_backtrack
                    == summary["shared_trajectory_prefix"].get(
                        "source_tau_backtracked_common_chernoff"
                    )
                    and "inherited_equal_crossing" in common_rows
                    and common_rows["inherited_equal_crossing"].fillna(False).astype(bool).any()
                )
                _record(
                    checks,
                    "tas_p_ours_common_backtrack_adjacent_predecessor",
                    adjacent or inherited_equal,
                    repr(through_crossing["t"].astype(int).tail(2).tolist()),
                )
    if summary["stopped"]:
        _record(checks, "complete_marker", (trial_dir / "COMPLETE").is_file(), "stopped trial")
        _record(checks, "tau_online_grid", summary["tau_online_grid"] is not None, str(summary["tau_online_grid"]))
        _validate_final_checkpoint(trial_dir, checks)
    else:
        _record(checks, "incomplete_marker", (trial_dir / "INCOMPLETE_RESUMABLE.json").is_file(), summary["status"])
    _validate_checksum_manifest(trial_dir, checks)
    return {"passed": all(item["passed"] for item in checks), "checks": checks, "summary": summary}


def validate_paired_prefix(run_root: Path, delta: float, seed: int) -> dict[str, Any]:
    left = Path(run_root) / "algorithms" / "tas_p_chernoff" / f"seed_{seed:03d}" / delta_label(delta) / "round_metrics.parquet"
    right = Path(run_root) / "algorithms" / "tas_p_ours" / f"seed_{seed:03d}" / delta_label(delta) / "round_metrics.parquet"
    if not left.exists() or not right.exists():
        return {"passed": False, "status": "missing_one_or_both_trials"}
    a = pd.read_parquet(left)
    b = pd.read_parquet(right)
    n = min(len(a), len(b))
    arm_equal = np.array_equal(a.observed_arm_t.to_numpy()[:n], b.observed_arm_t.to_numpy()[:n])
    reward_equal = np.array_equal(a.reward.to_numpy()[:n], b.reward.to_numpy()[:n])
    count_equal = all(
        np.array_equal(a[f"n_{arm}"].to_numpy()[:n], b[f"n_{arm}"].to_numpy()[:n])
        for arm in range(5)
    )
    return {"passed": arm_equal and reward_equal and count_equal, "n_common": n, "arm_equal": arm_equal, "reward_bitwise_equal": reward_equal, "counts_equal": count_equal}


