"""Run the Figure 3/4 fixed-budget Gaussian sampling comparisons."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=('all', 'tas-p', 'oracle', 'uniform', 'lucb-p', 'bt2-p'), default='all')
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--seed-stop', type=int, default=99, help='Inclusive final seed.')
    parser.add_argument('--output', type=Path, help='Required unless --dry-run.')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--resume', action='store_true', help='Reuse completed trials with identical code/configuration and valid output checksums.')
    args = parser.parse_args()
    if not 0 <= args.seed_start <= args.seed_stop <= 99:
        parser.error('Seeds must satisfy 0 <= seed-start <= seed-stop <= 99.')
    if args.output is None and not args.dry_run:
        parser.error('--output is required unless --dry-run is used.')
    from wpbai_fixed_budget.config import METHODS, config_hash, load_config
    config = load_config()
    methods = list(METHODS) if args.algorithm == 'all' else [args.algorithm]
    seeds = list(range(args.seed_start, args.seed_stop + 1))
    if args.dry_run:
        print(json.dumps({'experiment': 'normal_unknown_variance_fixed_budget', 'config_hash': config_hash(config),
                          'methods': methods, 'seeds': seeds, 'jobs': len(methods) * len(seeds),
                          'budget': config['budget'], 'initialization_observations': 50,
                          'report_every': config['report_every'], 'statistical_stopping_checks': False,
                          'oracle_weights_validated': True, 'sampling_performed': False}, indent=2))
        return
    from wpbai_fixed_budget.runner import run_trial, aggregate_reports
    for method in methods:
        for seed in seeds:
            summary = run_trial(method, seed, args.output, resume=args.resume)
            print(json.dumps({'method': method, 'seed': seed, 'status': summary['status'], 'observations': summary['observations']}), flush=True)
        aggregate_reports(args.output, method, seeds)


if __name__ == '__main__':
    main()
