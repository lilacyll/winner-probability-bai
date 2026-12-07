from __future__ import annotations

import json
import gzip
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .storage import sha256_file
from .stopping_schedule import scheduled_probe_times_through


def _add(checks: list[dict[str, Any]], name: str, passed: bool, detail: Any) -> None:
    checks.append({"name": name, "passed": bool(passed), "detail": str(detail)})


def _checksums(trial_dir: Path, checks: list[dict[str, Any]]) -> None:
    path = trial_dir / "checksums.sha256"
    _add(checks, "checksums_exist", path.is_file(), path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, relative = line.split("  ", 1)
        relative_path = Path(relative)
        safe = not relative_path.is_absolute() and ".." not in relative_path.parts
        target = trial_dir / relative_path
        _add(
            checks,
            f"checksum:{relative}",
            safe and target.is_file() and sha256_file(target) == digest,
            target,
        )


def _validate_cross_delta_reuse(
    trial_dir: Path,
    summary: dict[str, Any],
    config: ExperimentConfig,
    checks: list[dict[str, Any]],
) -> int | None:
    prefix = summary.get("shared_trajectory_prefix")
    _add(checks, "no_backtracked_crossing_checkpoint", not (trial_dir / "continuation_checkpoint_at_backtracked_crossing.json").exists(), "online t_final checkpoint only")
    if prefix is None:
        return None
    stopping = config.raw["stopping"]
    _add(checks, "cross_delta_schema", prefix.get("schema_version") == "cross_delta_online_checkpoint_reuse_v2", prefix.get("schema_version"))
    for manifest_key, config_key in (
        ("source_policy", "cross_delta_source_policy"),
        ("source_state_policy", "cross_delta_source_state"),
        ("probe_floor_policy", "cross_delta_probe_floor"),
        ("source_write_policy", "cross_delta_source_write_policy"),
        ("target_write_policy", "cross_delta_target_write_policy"),
    ):
        _add(checks, f"cross_delta_contract:{manifest_key}", prefix.get(manifest_key) == stopping.get(config_key), prefix.get(manifest_key))
    manifest_path = trial_dir / "cross_delta_reuse_manifest.json"
    _add(checks, "cross_delta_manifest_exists", manifest_path.is_file(), manifest_path)
    if manifest_path.is_file():
        _add(checks, "cross_delta_manifest_matches_summary", json.loads(manifest_path.read_text(encoding="utf-8")) == prefix, "exact JSON match")
    target_delta = float(summary["delta"])
    delta_order = list(config.deltas)
    target_position = delta_order.index(target_delta)
    expected_source = None if target_position == 0 else float(delta_order[target_position - 1])
    _add(checks, "cross_delta_immediate_predecessor", target_position > 0 and float(prefix["source_delta"]) == expected_source, prefix.get("source_delta"))
    _add(checks, "cross_delta_target_identity", float(prefix["target_delta"]) == target_delta and prefix["algorithm"] == summary["algorithm"] and int(prefix["base_seed_id"]) == int(summary["base_seed_id"]), "delta/algorithm/seed")
    source_t_final = int(prefix["source_t_final"])
    _add(checks, "cross_delta_online_endpoint", int(prefix["source_tau_backtracked"]) <= int(prefix["source_tau_online_grid"]) == source_t_final, source_t_final)
    _add(checks, "cross_delta_probe_floor", int(prefix["minimum_probe_time"]) == source_t_final and summary.get("cross_delta_probe_floor_t_final") == source_t_final, source_t_final)
    _add(checks, "cross_delta_source_read_only_policy", prefix.get("source_write_policy") == "read_only_never_overwrite", prefix.get("source_write_policy"))
    inherited_tau = summary.get("backtrack_inherited_source_tau")
    current_tau = summary.get("tau_backtracked_adjacent")
    if inherited_tau is not None and current_tau is not None:
        _add(checks, "cross_delta_tau_not_before_predecessor", int(current_tau) >= int(inherited_tau), f"{current_tau}>={inherited_tau}")
        if int(current_tau) == int(inherited_tau):
            _add(checks, "cross_delta_equal_tau_has_nesting_evidence", summary.get("backtrack_inherited_equal_crossing") is True and summary.get("backtrack_inherited_predecessor_noncross_by_threshold_nesting") is True, current_tau)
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
            _add(checks, f"cross_delta_source_unchanged:{field}", path.is_file() and sha256_file(path) == expected, path)
    return source_t_final


def validate_trial(
    trial_dir: Path,
    config: ExperimentConfig,
    *,
    require_complete_marker: bool = True,
) -> dict[str, Any]:
    trial_dir = Path(trial_dir)
    checks: list[dict[str, Any]] = []
    summary_path = trial_dir / "trial_summary.json"
    _add(checks, "summary_exists", summary_path.is_file(), summary_path)
    if not summary_path.is_file():
        return {"passed": False, "checks": checks}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    _add(checks, "config_hash", summary.get("config_hash") == config.config_hash, summary.get("config_hash"))
    minimum_probe_time = _validate_cross_delta_reuse(trial_dir, summary, config, checks)
    _add(
        checks,
        "instance_hash",
        summary.get("instance_hash") == config.instance_hash,
        summary.get("instance_hash"),
    )
    _add(
        checks,
        "instance_id",
        summary.get("instance_id") == config.instance["instance_id"],
        summary.get("instance_id"),
    )
    _add(
        checks,
        "arm_order",
        summary.get("arm_order") == config.instance["arms"],
        summary.get("arm_order"),
    )
    _add(
        checks,
        "claim_boundary",
        summary.get("data_regime") == "semisynthetic_lognormal"
        and summary.get("truth_source")
        == "configured_lognormal_model"
        and summary.get("theorem_claim_applicability")
        == "conditional_exact_lognormal_negative_log_gaussian"
        and summary.get("fully_real_working_model_crossing_can_claim_unconditional_pac") is False,
        summary.get("theorem_claim_applicability"),
    )
    _add(checks, "pairwise_not_formal", not (summary["algorithm"] == "pairwise_operator" and summary.get("formal_results", False)), summary["algorithm"])
    frame = pd.read_parquet(trial_dir / "round_metrics.parquet")
    csv = pd.read_csv(trial_dir / "round_metrics.csv.gz")
    _add(checks, "round_mirror_rows", len(frame) == len(csv), f"{len(frame)} vs {len(csv)}")
    _add(checks, "trajectory_stride_one", frame.t.astype(int).tolist() == list(range(1, len(frame) + 1)), len(frame))
    required_operator_columns = {
        "observed_operator",
        "negative_log_reward",
        "service_duration_seconds",
        "data_regime",
        "truth_source",
        "theorem_claim_applicability",
        "winner_direction_duration",
        "winner_direction_algorithm",
    }
    _add(
        checks,
        "operator_semantics_columns",
        required_operator_columns.issubset(frame.columns),
        sorted(required_operator_columns - set(frame.columns)),
    )
    if required_operator_columns.issubset(frame.columns):
        transformed = np.exp(-frame.negative_log_reward.to_numpy(dtype=float))
        _add(
            checks,
            "duration_transform",
            np.allclose(
                transformed,
                frame.service_duration_seconds.to_numpy(dtype=float),
                rtol=2e-15,
                atol=0.0,
            ),
            "duration=exp(-negative_log_reward)",
        )
        _add(
            checks,
            "formal_regime_only",
            set(frame.data_regime.astype(str)) == {"semisynthetic_lognormal"}
            and set(frame.truth_source.astype(str))
            == {"configured_lognormal_model"},
            {
                "data_regime": sorted(set(frame.data_regime.astype(str))),
                "truth_source": sorted(set(frame.truth_source.astype(str))),
            },
        )
        expected_operators = np.asarray(config.instance["arms"], dtype=object)[
            frame.observed_arm_t.to_numpy(dtype=int)
        ]
        _add(
            checks,
            "operator_arm_mapping",
            np.array_equal(expected_operators, frame.observed_operator.to_numpy(dtype=object)),
            ",".join(config.instance["arms"]),
        )
        _add(
            checks,
            "positive_service_duration",
            bool((frame.service_duration_seconds.astype(float) > 0.0).all()),
            "all rows",
        )
    k = len(config.instance["mu"])
    count_columns = [f"n_{arm}" for arm in range(k)]
    _add(
        checks,
        "counts_sum_to_t",
        np.array_equal(frame[count_columns].sum(axis=1).to_numpy(), frame.t.to_numpy()),
        "all rows",
    )
    pwin_columns = [f"pwin_hat_{arm}" for arm in range(k)]
    pwin_true_columns = [f"pwin_true_{arm}" for arm in range(k)]
    expected_true = np.asarray(summary["pwin_true_semisynthetic_model"], dtype=float)
    _add(
        checks,
        "pwin_truth_frozen_every_round",
        all(
            np.allclose(frame[column].to_numpy(dtype=float), expected_true[arm], rtol=0.0, atol=0.0)
            for arm, column in enumerate(pwin_true_columns)
        ),
        expected_true.tolist(),
    )
    pwin_available = frame[pwin_columns].notna().all(axis=1)
    _add(
        checks,
        "winner_is_pwin_argmax_when_materialized",
        np.array_equal(
            np.argmax(frame.loc[pwin_available, pwin_columns].to_numpy(), axis=1),
            frame.loc[pwin_available, "winner_hat"].astype(int).to_numpy(),
        ),
        int(pwin_available.sum()),
    )
    _add(
        checks,
        "allocation_tracked_every_round",
        all(frame[f"allocation_{arm}"].notna().all() for arm in range(k)),
        "stride=1",
    )
    boundary_columns = [
        f"{parameter}_{side}_boundary_hit_{arm}"
        for parameter in ("mu", "sigma")
        for side in ("lower", "upper")
        for arm in range(k)
    ]
    _add(
        checks,
        "four_boundary_flags_per_arm",
        all(column in frame.columns for column in boundary_columns),
        len(boundary_columns),
    )
    first_check = int(config.raw["stopping"]["initialization_check_time"])
    if summary["algorithm"] in {"fl_tas_p_ours_operator", "pairwise_operator"} and len(frame) > first_check:
        adaptive = frame.loc[frame.t > first_check]
        _add(
            checks,
            "adaptive_target_every_round",
            all(adaptive[f"target_{arm}"].notna().all() for arm in range(k)),
            len(adaptive),
        )
    scheduled = frame.loc[frame.scheduled_stopping_check.astype(bool), "t"].astype(int).tolist()
    estimate = summary["expected_stop_estimate"]
    expected = scheduled_probe_times_through(
        int(estimate["expected_stop_time_observations"]),
        int(estimate["initialization_total"]),
        len(frame),
        minimum_probe_time,
    )
    _add(checks, "stopping_grid", scheduled == expected, f"actual={scheduled}, expected={expected}")
    check_frame = pd.read_parquet(trial_dir / "stopping_checks.parquet")
    if not check_frame.empty:
        _add(checks, "stopping_check_times", check_frame.t.astype(int).tolist() == scheduled[: len(check_frame)], len(check_frame))
        if "crossed" in check_frame and check_frame.crossed.astype(bool).any():
            crossed = check_frame.loc[check_frame.crossed.astype(bool)]
            _add(
                checks,
                "crossing_only_full_bnb",
                bool((crossed["statistic.crossing_authorized_by"] == "full_unknown_gaussian_bnb").all()),
                len(crossed),
            )
    with gzip.open(trial_dir / "events.jsonl.gz", "rt", encoding="utf-8") as stream:
        events = stream.read().splitlines()
    _add(checks, "pre_post_events", len(events) >= 2, len(events))
    if summary["stopped"]:
        if require_complete_marker:
            _add(checks, "complete_marker", (trial_dir / "COMPLETE").is_file(), "stopped")
        manifest = json.loads((trial_dir / "checkpoint/checkpoint_manifest.json").read_text(encoding="utf-8"))
        _add(checks, "checkpoint_finalized", manifest.get("finalized") is True, manifest.get("finalized"))
    else:
        _add(checks, "resumable_marker", (trial_dir / "INCOMPLETE_RESUMABLE.json").is_file(), summary["status"])
    _add(
        checks,
        "no_global_first_passage_claim",
        summary.get("first_passage_verified") is False
        and summary.get("global_exact_first_passage_claimed") is False,
        summary.get("global_exact_first_passage_claimed"),
    )
    _checksums(trial_dir, checks)
    return {"passed": all(item["passed"] for item in checks), "checks": checks, "summary": summary}
