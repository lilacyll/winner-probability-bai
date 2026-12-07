"""Run one algorithm/seed/delta for normal_unknown_variance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("tas-p", "oracle", "uniform"), required=True)
    parser.add_argument("--seed", type=int, choices=range(100), required=True)
    parser.add_argument("--delta", type=float, choices=(.1, .01, .001, .0001, .00001), required=True)
    parser.add_argument("--output", type=Path, help="Results directory shared across deltas; required unless --dry-run.")
    parser.add_argument("--resume", action="store_true", help="Resume an incomplete existing trial.")
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration and fixed Oracle identity without sampling or writing results.")
    args = parser.parse_args()
    if not args.dry_run and args.output is None:
        parser.error("--output is required unless --dry-run is used.")

    from wpbai_unknown.config import load_config
    from wpbai_unknown.oracle_target import load_frozen_oracle_target

    config = load_config(ROOT / "configs" / "normal_unknown_variance.json")
    target = load_frozen_oracle_target(config)
    algorithm = {"tas-p": "fl_tas_p_ours_unknown", "oracle": "oracle_unknown", "uniform": "uniform_unknown"}[args.algorithm]
    if args.dry_run:
        print(json.dumps({
            "distribution": "normal_unknown_variance", "mode": "dry-run",
            "release_config_hash": config.config_hash,
            "algorithm": args.algorithm, "algorithm_id": algorithm,
            "seed": args.seed, "delta": args.delta,
            "oracle_identity": {key: target[key] for key in (
                "experiment_id", "instance_id", "formula_id", "oracle_identity_sha256",
                "target_sha256", "frozen_target_file_sha256")},
            "oracle_validated": True, "sampling_performed": False,
        }, indent=2))
        return

    from wpbai_unknown.runner import delta_label, estimate_instance_stopping_time, run_trial
    from wpbai_unknown.storage import atomic_json
    from wpbai_unknown.vendor.validated_gaussian import DEFAULT_TABLE_PATH

    if not DEFAULT_TABLE_PATH.is_file():
        parser.error("Validated CDF table is missing. From the repository root, run python experiments/normal_unknown_variance/prepare.py first.")
    output = args.output.resolve()
    trial = output / "algorithms" / algorithm / f"seed_{args.seed:03d}" / delta_label(args.delta)
    if (trial / "COMPLETE").is_file():
        parser.error("This trial is already complete; use another output directory to rerun it.")
    if trial.exists() and not args.resume:
        parser.error("This trial exists; use --resume or another output directory.")

    # This implementation continues the immediately preceding delta's
    # completed trajectory. Requiring it preserves this protocol without
    # silently launching additional trials from a single CLI request.
    index = config.deltas.index(args.delta)
    previous = None
    if index:
        previous = output / "algorithms" / algorithm / f"seed_{args.seed:03d}" / delta_label(config.deltas[index - 1])
        if not (previous / "COMPLETE").is_file():
            parser.error(f"Run delta={config.deltas[index - 1]:g} first with the same algorithm, seed and output directory.")

    estimate_file = output / "expected_stopping_times" / algorithm / f"{delta_label(args.delta)}.json"
    if estimate_file.is_file():
        estimate = json.loads(estimate_file.read_text(encoding="utf-8"))
    else:
        estimate = estimate_instance_stopping_time(config, algorithm, args.delta, target)
        atomic_json(estimate_file, estimate)
    summary = run_trial(config, output, algorithm, args.delta, args.seed,
                        resume=args.resume, oracle_target=target,
                        expected_stop_estimate=estimate,
                        shared_trajectory_source=previous)
    print(json.dumps({key: summary.get(key) for key in
                      ("algorithm", "delta", "base_seed_id", "status", "stopped", "tau_online_grid", "tau_backtracked_adjacent", "recommendation")}, indent=2))
    if not summary.get("stopped", False):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
