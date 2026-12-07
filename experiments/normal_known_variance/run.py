"""Run only the seven algorithms in the revised known-variance Gaussian comparison."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASELINES = ('tas_kaufmann', 'tas_p_chernoff', 'oracle_chernoff', 'uniform_chernoff', 'lucb')
ALGORITHMS = (*BASELINES, 'tas_p_ours', 'bt2_chernoff')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', required=True, choices=('all', *ALGORITHMS, 'bt2'),
                        help='bt2 is an alias for bt2_chernoff')
    parser.add_argument('--output', type=Path, default=ROOT / 'results')
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--seed-stop', type=int, default=99, help='Inclusive')
    parser.add_argument('--delta', type=float, choices=(.1, .01, .001, .0001, .00001),
                        help='Default: all five deltas')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true', help='Validate configurations and print the plan without sampling')
    args = parser.parse_args()
    if not 0 <= args.seed_start <= args.seed_stop <= 99:
        parser.error('Seeds must satisfy 0 <= start <= stop <= 99')
    selected = 'bt2_chernoff' if args.algorithm == 'bt2' else args.algorithm
    algorithms = ALGORITHMS if selected == 'all' else (selected,)
    output = args.output.resolve()
    for algorithm in algorithms:
        if algorithm == 'bt2_chernoff':
            command = [sys.executable, str(ROOT / 'bt2/run.py'), '--output', str(output),
                       '--seed-start', str(args.seed_start), '--seed-stop', str(args.seed_stop)]
        else:
            component = 'baseline' if algorithm in BASELINES else 'ours'
            command = [sys.executable, str(ROOT / 'run_component.py'), '--component', component,
                       '--algorithm', algorithm, '--output', str(output),
                       '--seed-start', str(args.seed_start), '--seed-stop', str(args.seed_stop)]
        if args.delta is not None:
            command += ['--delta', str(args.delta)]
        if args.resume:
            command.append('--resume')
        if args.dry_run:
            command.append('--dry-run')
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
