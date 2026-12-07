"""Known-variance Gaussian posterior-rank Top-Two (beta=1/2).

The sampler is a posterior-rank rule, not rejection TTTS. Every seed/delta
trial uses the same delta-independent reward and sampling streams. A selected
delta replays its seed's prefix from initialization; no preceding trial is needed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import time

import numpy as np
from scipy.special import ndtr, ndtri

CODE = Path(__file__).resolve().parent
CONFIG = CODE / 'configs' / 'bt2_protocol.json'
ALGORITHM = 'bt2_chernoff'
REVISION = 'uncapped_bt2_zero_based_v2'
CHECKPOINT_SCHEMA = 'bt2_per_trial_checkpoint_v2'
DELTAS = (.1, .01, .001, .0001, .00001)
CHECKPOINT_EVERY = 1000


def derive(seed, namespace, index=0):
    payload = f'wpbai/normal-known/v1.40\0{int(seed)}\0{namespace}\0{int(index)}'.encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'little')


def delta_label(delta):
    return (f'delta_{float(delta):.0e}'.replace('+', '').replace('-', 'm')
            if float(delta) < .01 else f'delta_{float(delta):g}'.replace('.', 'p'))


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf8')


def digest(path, length=None):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        remaining = length
        while remaining is None or remaining > 0:
            block = stream.read(1024 * 1024 if remaining is None else min(1024 * 1024, remaining))
            if not block:
                if remaining:
                    raise RuntimeError(f'Output is shorter than its saved prefix: {path}')
                break
            result.update(block)
            if remaining is not None:
                remaining -= len(block)
    return result.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        stream.write(json_bytes(payload))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_config(path=CONFIG):
    cfg = json.loads(Path(path).read_text(encoding='utf8'))
    if (cfg.get('public_revision') != REVISION or cfg.get('max_observations') is not None
            or cfg.get('arm_index_base') != 0 or cfg.get('algorithm') != ALGORITHM):
        raise ValueError('BT2 requires the uncapped, zero-based per-trial configuration')
    if (cfg['mu'] != [.5, .4, -.1, -.4, -.7] or cfg['sigma'] != [.2, .8, .2, .2, .2]
            or cfg['deltas'] != list(DELTAS) or cfg['seeds'] != [0, 99]
            or cfg['prior_mu'] != 0 or cfg['prior_kappa'] != .01
            or cfg['sampling_rng_namespace'] != 'bt2_posterior_rank_mean_known_beta0p5'):
        raise ValueError('BT2 model, prior, risk levels or random-stream identity changed')
    return cfg


def identity(cfg, seed, delta):
    return {'algorithm': ALGORITHM, 'base_seed_id': int(seed), 'delta': float(delta),
            'config_hash': hashlib.sha256(json_bytes(cfg)).hexdigest(),
            'code_hash': digest(Path(__file__)), 'public_revision': REVISION}


def statistic(n, sums, sigma):
    means = np.clip(sums / n, -1, 1)
    leader = int(means.argmax())
    values = (means[leader] - means) ** 2 / (2 * (sigma[leader] ** 2 / n[leader] + sigma ** 2 / n))
    values[leader] = np.inf
    return float(values.min()), leader


def threshold(t, delta, k):
    # Preserve the original arithmetic order: (log(K-1) + 1.1 log(t+1)) + log(1/delta).
    return float((np.log(k - 1) + 1.1 * np.log(t + 1)) + np.log(1 / delta))


def select_arm(n, sums, sigma, sampler):
    kn = n + .01
    mean = sums / kn
    sd = sigma / np.sqrt(kn)
    uniforms = sampler.random(6)
    lower = ndtr((-1 - mean) / sd)
    upper = ndtr((1 - mean) / sd)
    quantile = np.clip(lower + uniforms[:5] * (upper - lower),
                       np.nextafter(0., 1.), np.nextafter(1., 0.))
    draws = mean + sd * ndtri(quantile)
    ranking = np.argsort(-draws, kind='stable')
    return int(ranking[0 if uniforms[5] < .5 else 1])


def _terminal(trial, expected):
    if (trial / 'CENSORED').exists():
        raise RuntimeError('Old capped BT2 results cannot be reused; use a new output directory')
    if not (trial / 'COMPLETE').is_file():
        return None
    manifest = json.loads((trial / 'checksums.json').read_text(encoding='utf8'))
    required = {'trial_summary.json', 'round_metrics.csv', 'stopping_checks.csv', 'checkpoint/checkpoint.json'}
    if set(manifest) != required or any(digest(trial / name) != value for name, value in manifest.items()):
        raise RuntimeError('Completed BT2 output checksum mismatch')
    summary = json.loads((trial / 'trial_summary.json').read_text(encoding='utf8'))
    if summary.get('identity') != expected:
        raise RuntimeError('Completed BT2 trial belongs to a different code/configuration/seed/delta')
    tau = summary.get('t_final')
    if (summary.get('stopped') is not True or summary.get('censored') is not False
            or not isinstance(tau, int) or tau < 50
            or summary.get('tau_online_grid') != tau or summary.get('tau_backtracked_block_exact') != tau
            or summary.get('recommendation') not in range(5)
            or sum(summary.get('counts_final', [])) != tau):
        raise RuntimeError('Invalid completed BT2 stopping record')
    return summary


def run_trial(cfg, output, seed, delta, *, resume=False):
    if not 0 <= int(seed) <= 99 or delta not in DELTAS:
        raise ValueError('Unsupported seed or risk level')
    seed, delta = int(seed), float(delta)
    trial = Path(output).resolve() / 'algorithms' / ALGORITHM / f'seed_{seed:03d}' / delta_label(delta)
    expected = identity(cfg, seed, delta)
    if trial.exists():
        terminal = _terminal(trial, expected)
        if terminal is not None:
            return terminal
        if not resume:
            raise FileExistsError(f'Incomplete BT2 trial exists: {trial}; use --resume or a fresh output')
    elif resume:
        # Like the other components, resume continues saved cells and starts missing cells.
        resume = False
    trial.mkdir(parents=True, exist_ok=True)
    mu, sigma = np.asarray(cfg['mu']), np.asarray(cfg['sigma'])
    k = len(mu)
    sampler = np.random.Generator(np.random.PCG64DXSM(derive(seed, cfg['sampling_rng_namespace'])))
    reward_rng = [np.random.Generator(np.random.PCG64DXSM(derive(seed, 'reward', i))) for i in range(k)]
    state = {'t': 0, 'checked': False, 'last_statistic': None, 'last_threshold': None,
             'last_leader': None, 'n_stopping_checks': 0, 'resume_epochs': 0}
    n = np.zeros(k, dtype=np.int64)
    sums = np.zeros(k)
    prefixes = None
    checkpoint = trial / 'checkpoint/checkpoint.json'
    if resume:
        envelope = json.loads(checkpoint.read_text(encoding='utf8'))
        saved = envelope['payload']
        if (envelope.get('schema_version') != CHECKPOINT_SCHEMA
                or hashlib.sha256(json_bytes(saved)).hexdigest() != envelope.get('sha256')
                or saved.get('identity') != expected):
            raise RuntimeError('BT2 checkpoint checksum, schema or identity mismatch')
        prefixes = saved['outputs']
        if set(prefixes) != {'round_metrics.csv', 'stopping_checks.csv'}:
            raise RuntimeError('BT2 checkpoint output manifest mismatch')
        for name, prefix in prefixes.items():
            if digest(trial / name, prefix['bytes']) != prefix['sha256']:
                raise RuntimeError('BT2 checkpoint output prefix checksum mismatch')
        state = saved['state']
        n = np.asarray(saved['counts'], dtype=np.int64)
        sums = np.asarray(saved['sums'], dtype=float)
        if n.shape != (k,) or sums.shape != (k,) or int(n.sum()) != state['t'] or state['t'] < 50 or (n < 10).any():
            raise RuntimeError('BT2 checkpoint counts are inconsistent')
        sampler.bit_generator.state = saved['sampler_state']
        for rng, rng_state in zip(reward_rng, saved['reward_states'], strict=True):
            rng.bit_generator.state = rng_state
        state['resume_epochs'] += 1
    round_fields = ['t', 'observed_arm_t', 'reward', *[f'n_{i}' for i in range(k)], *[f'sum_{i}' for i in range(k)]]
    check_fields = ['t', 'leader', 'statistic', 'threshold', 'crossed']
    streams, writers = {}, {}
    for name, fields in [('round_metrics.csv', round_fields), ('stopping_checks.csv', check_fields)]:
        path = trial / name
        if prefixes is not None:
            # Only tails newer than the last verified checkpoint are discarded.
            with path.open('r+b') as stream:
                stream.truncate(prefixes[name]['bytes'])
        streams[name] = path.open('a' if resume else 'w', newline='', encoding='utf8')
        writers[name] = csv.DictWriter(streams[name], fieldnames=fields)
        if not resume:
            writers[name].writeheader()
    interrupted = [False]
    old_handlers = {}

    def request_pause(signum, frame):
        interrupted[0] = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        old_handlers[sig] = signal.signal(sig, request_pause)

    def save_checkpoint():
        outputs = {}
        for name, stream in streams.items():
            stream.flush()
            os.fsync(stream.fileno())
            outputs[name] = {'bytes': (trial / name).stat().st_size, 'sha256': digest(trial / name)}
        payload = {'identity': expected, 'state': state.copy(), 'counts': n.tolist(), 'sums': sums.tolist(),
                   'sampler_state': sampler.bit_generator.state,
                   'reward_states': [rng.bit_generator.state for rng in reward_rng], 'outputs': outputs}
        atomic_json(checkpoint, {'schema_version': CHECKPOINT_SCHEMA, 'payload': payload,
                                 'sha256': hashlib.sha256(json_bytes(payload)).hexdigest()})

    def observe(arm):
        value = float(reward_rng[arm].normal(mu[arm], sigma[arm]))
        sums[arm] += value
        n[arm] += 1
        state['t'] += 1
        state['checked'] = False
        row = {'t': state['t'], 'observed_arm_t': arm, 'reward': value}
        row.update({f'n_{i}': int(n[i]) for i in range(k)})
        row.update({f'sum_{i}': float(sums[i]) for i in range(k)})
        writers['round_metrics.csv'].writerow(row)

    began = time.perf_counter()
    final_check = None
    status = 'interrupted_resumable'
    try:
        while state['t'] < 50:
            observe(state['t'] % k)
        while True:
            t = state['t']
            if not state['checked']:
                z, leader = statistic(n, sums, sigma)
                boundary = threshold(t, delta, k)
                hit = z >= boundary
                final_check = {'statistic': z, 'threshold': boundary,
                               'previous_statistic': state['last_statistic'],
                               'previous_threshold': state['last_threshold']}
                writers['stopping_checks.csv'].writerow({'t': t, 'leader': leader, 'statistic': z,
                                                         'threshold': boundary, 'crossed': hit})
                state.update(checked=True, last_statistic=z, last_threshold=boundary, last_leader=leader)
                state['last_check_details'] = final_check
                state['n_stopping_checks'] += 1
                if hit:
                    status = 'stopped'
                    break
            elif state['last_statistic'] >= state['last_threshold']:
                # A crash can occur after the final checkpoint but before COMPLETE.
                status = 'stopped'
                final_check = state['last_check_details']
                break
            if interrupted[0]:
                break
            if t == 50 or t % CHECKPOINT_EVERY == 0:
                save_checkpoint()
            observe(select_arm(n, sums, sigma, sampler))
        save_checkpoint()
        stopped = status == 'stopped'
        recommendation = int(state['last_leader']) if stopped else None
        summary = {'schema_version': 'normal_known_variance_bt2_trial_summary_v2', 'plan_version': REVISION,
                   **expected, 'identity': expected, 'status': status, 'stopped': stopped, 'censored': False,
                   'censoring_reason': None, 'observation_cap': None, 'observations_used': int(state['t']),
                   't_final': int(state['t']), 'tau_online_grid': state['t'] if stopped else None,
                   'tau_backtracked_block_exact': state['t'] if stopped else None,
                   'tau_backtracked': state['t'] if stopped else None,
                   'recommendation': recommendation, 'true_winner': int(mu.argmax()),
                   'error': None if not stopped else bool(recommendation != int(mu.argmax())),
                   'counts_final': n.tolist(), 'sums_final': sums.tolist(), 'arm_index_base': 0,
                   'n_stopping_checks': state['n_stopping_checks'], 'resume_epochs': state['resume_epochs'],
                   'first_crossing_checked_every_observation': True, 'global_exact_first_passage_claimed': False,
                   'shared_delta_path_mode': 'deterministic_replay_from_initialization',
                   'wall_seconds_this_invocation': time.perf_counter() - began,
                   'stopping_check': final_check if stopped else None}
        atomic_json(trial / 'trial_summary.json', summary)
        if stopped:
            names = ['trial_summary.json', 'round_metrics.csv', 'stopping_checks.csv', 'checkpoint/checkpoint.json']
            atomic_json(trial / 'checksums.json', {name: digest(trial / name) for name in names})
            incomplete = trial / 'INCOMPLETE_RESUMABLE.json'
            if incomplete.exists():
                incomplete.unlink()
            atomic_json(trial / 'COMPLETE', {'status': 'stopped'})
        else:
            atomic_json(trial / 'INCOMPLETE_RESUMABLE.json', {'status': status, 'resume': True})
        return summary
    finally:
        for stream in streams.values():
            stream.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def aggregate(output, summaries):
    """Summarize exactly the completed cells selected by this invocation."""
    import pandas as pd
    target = Path(output) / 'algorithms' / ALGORITHM
    target.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in summaries:
        row = {key: s[key] for key in ('algorithm', 'base_seed_id', 'delta', 'stopped', 'censored',
                                      't_final', 'observations_used', 'tau_online_grid',
                                      'tau_backtracked_block_exact', 'recommendation', 'error')}
        row.update({f'n_{i}': value for i, value in enumerate(s['counts_final'])})
        row.update({f'sum_{i}': value for i, value in enumerate(s['sums_final'])})
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values(['delta', 'base_seed_id'])
    frame.to_csv(target / 'bt2_trials.csv', index=False)
    summary = frame.groupby('delta', as_index=False).agg(n_runs=('base_seed_id', 'size'),
                mean_stopping_time=('tau_backtracked_block_exact', 'mean'),
                std_stopping_time=('tau_backtracked_block_exact', 'std'), n_errors=('error', 'sum'))
    summary['ci95_half_width'] = 1.959963984540054 * summary.std_stopping_time / np.sqrt(summary.n_runs)
    summary['log10_inv_delta'] = np.log10(1 / summary.delta)
    summary.to_csv(target / 'bt2_summary.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed-start', type=int, default=0)
    parser.add_argument('--seed-stop', type=int, default=99, help='Inclusive final seed')
    parser.add_argument('--delta', type=float, choices=DELTAS)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.seed_start <= args.seed_stop <= 99:
        parser.error('Seeds must satisfy 0 <= start <= stop <= 99')
    cfg = load_config()
    deltas = DELTAS if args.delta is None else (args.delta,)
    if args.dry_run:
        print(json.dumps({'component': 'bt2', 'algorithm': ALGORITHM,
                          'config_hash': identity(cfg, args.seed_start, deltas[0])['config_hash'],
                          'seed_start': args.seed_start, 'seed_stop': args.seed_stop, 'deltas': deltas,
                          'output': str(args.output.resolve()), 'max_observations': None,
                          'arm_index_base': 0, 'shared_delta_path_mode': 'deterministic_replay_from_initialization'}, sort_keys=True))
        return
    summaries = []
    for seed in range(args.seed_start, args.seed_stop + 1):
        for delta in deltas:
            result = run_trial(cfg, args.output, seed, delta, resume=args.resume)
            print(json.dumps({key: result[key] for key in ('algorithm', 'base_seed_id', 'delta', 'stopped',
                             't_final', 'tau_backtracked_block_exact')}, sort_keys=True), flush=True)
            if not result['stopped']:
                raise SystemExit('BT2 trial was interrupted; resume before continuing')
            summaries.append(result)
    aggregate(args.output, summaries)


if __name__ == '__main__':
    main()
