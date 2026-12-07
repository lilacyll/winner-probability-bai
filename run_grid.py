"""Run a fresh grid for one experiment; --dry-run only prints the plan."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = (
    "normal_unknown_variance_fixed_budget",
    "normal_unknown_variance",
    "lognormal",
    "normal_known_variance",
)
DELTAS = ("0.1", "0.01", "0.001", "0.0001", "0.00001")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", "--distribution", dest="experiment",
                        choices=EXPERIMENTS, required=True,
                        help="Experiment directory; --distribution remains an alias")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--seed-stop", type=int, default=99, help="Inclusive")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seed_start <= args.seed_stop <= 99:
        parser.error("Seeds must satisfy 0 <= start <= stop <= 99")
    output = args.output.resolve()
    if not args.dry_run and output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("This driver starts a fresh grid and requires an empty output directory. See the experiment-specific driver for recovery options")
    driver = ROOT / "experiments" / args.experiment / "run.py"
    if args.experiment == "normal_unknown_variance_fixed_budget":
        commands = [[sys.executable, str(driver), "--algorithm", "all",
                     "--seed-start", str(args.seed_start), "--seed-stop", str(args.seed_stop),
                     "--output", str(output)]]
        cells = 5 * (args.seed_stop - args.seed_start + 1)
        record_kind = "method-seed records (fixed budget; no stopping risk level)"
    elif args.experiment == "normal_known_variance":
        commands = [[sys.executable, str(driver), "--algorithm", "all",
                     "--seed-start", str(args.seed_start), "--seed-stop", str(args.seed_stop),
                     "--output", str(output)]]
        cells = 7 * (args.seed_stop - args.seed_start + 1) * len(DELTAS)
        record_kind = "method-seed-tolerance records"
    else:
        commands = [
            [sys.executable, str(driver), "--algorithm", algorithm, "--seed", str(seed),
             "--delta", delta, "--output", str(output)]
            for algorithm in ("tas-p", "oracle", "uniform")
            for seed in range(args.seed_start, args.seed_stop + 1)
            for delta in DELTAS
        ]
        cells = len(commands)
        record_kind = "method-seed-tolerance records"
    print(f"{args.experiment}: {cells} {record_kind}; {len(commands)} driver invocation(s)", flush=True)
    if args.dry_run:
        for command in commands[:5]:
            print(subprocess.list2cmdline([*command, "--dry-run"]))
        if len(commands) > 5:
            print(f"... {len(commands) - 5} more invocations")
        return
    for command in commands:
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
