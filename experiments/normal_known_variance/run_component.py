"""Run one uncapped known-variance Gaussian component with resumable checkpoints."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
CONFIGS = {'baseline': 'normal_known_v1_40.json', 'ours': 'normal_known_tas_p_ours_rho10_v1_42.json'}
ALLOWED = {'baseline': ('tas_kaufmann', 'tas_p_chernoff', 'oracle_chernoff', 'uniform_chernoff', 'lucb'),
           'ours': ('tas_p_ours',)}


def terminal_record(trial: Path, config, algorithm: str, seed: int, delta: float):
    complete = (trial / 'COMPLETE').is_file()
    if (trial / 'CENSORED').exists():
        raise RuntimeError(f'Legacy capped trial cannot be reused; choose a fresh output directory: {trial}')
    if not complete:
        return None
    saved = json.loads((trial / 'trial_summary.json').read_text(encoding='utf-8'))
    if (saved.get('algorithm'), saved.get('base_seed_id'), saved.get('delta'), saved.get('config_hash')) != (
            algorithm, seed, delta, config.config_hash):
        raise RuntimeError(f'Terminal trial has a different identity: {trial}')
    if saved.get('stopped') is not True or saved.get('censored', False) is not False:
        raise RuntimeError(f'Terminal marker and stopping record disagree: {trial}')
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--component', required=True, choices=tuple(CONFIGS))
    parser.add_argument('--algorithm', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--seed-stop', type=int, default=99)
    parser.add_argument('--delta', type=float)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.algorithm not in ALLOWED[args.component]:
        parser.error('Algorithm is not a published curve for this component')
    if not 0 <= args.seed_start <= args.seed_stop <= 99:
        parser.error('Seeds must satisfy 0 <= start <= stop <= 99')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    sys.dont_write_bytecode = True
    component = ROOT / args.component
    sys.path.insert(0, str(component / 'src'))
    from wpbai_known.config import load_config
    config = load_config(component / 'configs' / CONFIGS[args.component])
    if args.delta is not None and args.delta not in config.deltas:
        parser.error('--delta is not in the formal configuration')
    deltas = config.deltas if args.delta is None else (args.delta,)
    output = args.output.resolve()
    if args.dry_run:
        oracle_identity = {'status': 'not_applicable'}
        if args.component == 'baseline':
            from wpbai_known.oracle_target import load_frozen_oracle_target
            target = load_frozen_oracle_target(config)
            oracle_identity = {
                'status': 'verified',
                'target_sha256': target['target_sha256'],
                'file': Path(target['frozen_target_file']).relative_to(ROOT).as_posix(),
                'file_sha256': target['frozen_target_file_sha256'],
            }
        print(json.dumps({'component': args.component, 'algorithm': args.algorithm,
                          'config_hash': config.config_hash, 'seed_start': args.seed_start,
                          'seed_stop': args.seed_stop, 'deltas': deltas, 'output': str(output),
                          'oracle_target': oracle_identity,
                          'max_observations': config.raw['operational_limits']['max_observations']}, sort_keys=True))
        return
    if args.component == 'ours':
        required = [component / 'src/wpbai_known/vendor/validated_normal_cdf_table_v1.npz',
                    component / 'src/wpbai_known/rho10/validated_quadrature.npz']
        if any(not path.is_file() for path in required):
            parser.error('Run prepare.py --component ours to build the validated numerical tables first')
    from wpbai_known.runner import SHARED_DELTA_TRAJECTORY_ALGORITHMS, delta_label, run_trial
    for seed in range(args.seed_start, args.seed_stop + 1):
        previous = None
        if args.delta is not None and args.algorithm in SHARED_DELTA_TRAJECTORY_ALGORITHMS:
            position = config.deltas.index(args.delta)
            if position > 0:
                previous_delta = config.deltas[position - 1]
                candidate = output / 'algorithms' / args.algorithm / f'seed_{seed:03d}' / delta_label(previous_delta)
                saved = terminal_record(candidate, config, args.algorithm, seed, previous_delta)
                if saved is None:
                    raise RuntimeError('A selected later delta requires the preceding stopped delta in the same output root; run the full delta chain first')
                previous = candidate
        for delta in deltas:
            trial = output / 'algorithms' / args.algorithm / f'seed_{seed:03d}' / delta_label(delta)
            summary = terminal_record(trial, config, args.algorithm, seed, delta)
            if summary is None:
                resume_existing = args.resume and trial.exists() and any(trial.iterdir())
                summary = run_trial(config, output, args.algorithm, delta, seed, resume=resume_existing,
                                    shared_trajectory_source=previous)
            if not summary.get('stopped'):
                raise RuntimeError(f'Trial is interrupted; resume it before continuing: {trial}')
            if args.algorithm in SHARED_DELTA_TRAJECTORY_ALGORITHMS:
                previous = trial
            field = config.raw['stopping']['reported_stopping_time']
            print(json.dumps({'algorithm': args.algorithm, 'seed': seed, 'delta': delta,
                              'stopped': bool(summary['stopped']), 'censored': bool(summary.get('censored')),
                              'observations_used': summary.get('t_final'),
                              field: summary.get(field)}, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
