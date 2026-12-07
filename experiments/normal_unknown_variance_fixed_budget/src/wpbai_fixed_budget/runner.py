from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from .algorithms import MU, SIG, MB, SB, OW, probability, confidence, fisher_target, posterior_draw
from .config import METHODS, config_hash, load_config
from .numerics import CumulativeCTracking, constrained_estimates
from .rng import ArmwiseRewardStreams, derive_uint64, oracle_generator, PROTOCOL_NAMESPACE


def code_hash():
    root = Path(__file__).resolve().parent
    files = {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.rglob("*.py"))}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def simulate(algorithm, seed, horizon=4000):
    """Run the source sampling recursion; shorter prefixes are used only in tests."""
    if algorithm not in METHODS.values() or not 0 <= int(seed) <= 99 or int(horizon) < 50:
        raise ValueError("Unsupported method, seed or observation count")
    rewards = ArmwiseRewardStreams(seed, MU, SIG)
    rng = np.random.Generator(np.random.PCG64DXSM(derive_uint64(seed, 'fixed_horizon_' + algorithm)))
    oracle_rng = oracle_generator(seed)
    tracker = CumulativeCTracking(5)
    n = np.zeros(5, dtype=int)
    sums = np.zeros(5)
    squares = np.zeros(5)
    target = None
    pending = []
    p = np.full(5, np.nan)
    estimates = None
    ci = None
    ci_stamp = -1
    rows = []
    for t in range(1, horizon + 1):
        used_target = None
        leader = -1
        challenger = -1
        post_rank = -1
        if t <= 50:
            arm = (t - 1) % 5
        elif algorithm == 'Uniform':
            arm = int(np.argmin(n - 10))
        elif algorithm == 'Oracle':
            arm = int(oracle_rng.choice(5, p=OW))
            used_target = dict(w_raw=OW, w=OW, geometry_id='frozen_numerical_oracle', success=True, leader=int(p.argmax()))
        elif algorithm == 'FL':
            target = fisher_target(estimates['mu'], estimates['sigma'])
            arm, deficit, projected, epsilon = tracker.choose(n - 10, target['w_raw'], global_t=t - 1)
            used_target = {**target, 'w': projected, 'deficit': deficit, 'epsilon_t': epsilon, 'cumulative_target': tracker.cumulative_target.copy()}
        elif algorithm == 'LUCB-P':
            if not pending:
                ci = confidence(n, sums, squares)
                ci_stamp = t - 1
                leader = int(p.argmax())
                upper = ci[1].copy()
                upper[leader] = -np.inf
                challenger = int(upper.argmax())
                pending = [leader, challenger]
            arm = pending.pop(0)
        elif algorithm == 'BT2-P':
            pm, ps = posterior_draw(n, sums, squares, rng)
            ranking = np.argsort(-probability(pm, ps), kind='stable')
            leader = int(ranking[0])
            challenger = int(ranking[1])
            post_rank = 0 if rng.random() < 0.5 else 1
            arm = int(ranking[post_rank])
        else:
            raise ValueError(algorithm)
        reward, pull_index = rewards.draw(arm)
        n[arm] += 1
        sums[arm] += reward
        squares[arm] += reward ** 2
        if np.all(n > 0):
            estimates = constrained_estimates(n, sums, squares, mu_bounds=MB, sigma_bounds=SB)
            p = probability(estimates['mu'], estimates['sigma'])
            estimates.update(pwin=p, winner=int(p.argmax()))
        row = dict(t=t, observed_arm_t=arm, arm_pull_index=pull_index, reward=reward,
                   next_arm_t_plus_1=None, winner_hat=None if estimates is None else int(p.argmax()),
                   selection_leader=leader, selection_challenger=challenger,
                   posterior_rank_selected=post_rank, ci_data_t=ci_stamp,
                   target_data_t=t-1 if used_target is not None else -1,
                   epsilon_t=None if used_target is None else used_target.get('epsilon_t'))
        for i in range(5):
            row.update({f'n_{i}': int(n[i]), f'sum_{i}': float(sums[i]), f'sum_sq_{i}': float(squares[i]),
                        f'mu_hat_{i}': None if estimates is None else float(estimates['mu'][i]),
                        f'sigma_hat_{i}': None if estimates is None else float(estimates['sigma'][i]),
                        f'pwin_hat_{i}': None if estimates is None else float(p[i]),
                        f'target_raw_{i}': None if used_target is None else float(used_target['w_raw'][i]),
                        f'target_{i}': None if used_target is None else float(used_target['w'][i]),
                        f'pwin_lcb_{i}': None if ci is None else float(ci[0][i]),
                        f'pwin_ucb_{i}': None if ci is None else float(ci[1][i])})
        if rows:
            rows[-1]['next_arm_t_plus_1'] = arm
        rows.append(row)
    return rows


def report_rows(rows, stride=250):
    """Window counts include initialization; gap estimates use all data to t."""
    previous = np.zeros(5, dtype=int)
    reports = []
    for row in rows:
        if row['t'] % stride:
            continue
        counts = np.array([row[f'n_{i}'] for i in range(5)], dtype=int)
        window = counts - previous
        if int(window.sum()) != stride:
            raise RuntimeError("Allocation window does not contain exactly the reporting stride")
        report = {'t': row['t'], 'gap_hat': row['pwin_hat_1'] - row['pwin_hat_0']}
        for i in range(5):
            report.update({f'n_{i}': int(counts[i]), f'window_samples_{i}': int(window[i]),
                           f'allocation_share_{i}': float(window[i] / stride),
                           f'pwin_hat_{i}': row[f'pwin_hat_{i}']})
        reports.append(report)
        previous = counts
    return reports


def _write_csv(path, rows):
    with Path(path).open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_trial(method, seed, output, *, resume=False):
    config = load_config()
    algorithm = METHODS[method]
    trial = Path(output).resolve() / method / f'seed_{seed:03d}'
    identity = {'config_hash': config_hash(config), 'code_hash': code_hash(), 'method': method, 'seed': int(seed), 'budget': config['budget']}
    if trial.exists():
        if not resume or not (trial / 'COMPLETE').is_file():
            raise FileExistsError(f'Trial exists or is incomplete: {trial}. Use a fresh output directory; --resume only reuses completed trials.')
        summary = json.loads((trial / 'summary.json').read_text(encoding='utf8'))
        if summary.get('identity') != identity:
            raise RuntimeError('Completed trial belongs to different code or configuration')
        counts = summary.get('counts_final', [])
        if (summary.get('status') != 'complete_fixed_budget'
                or summary.get('observations') != config['budget']
                or len(counts) != 5
                or any(not isinstance(count, int) or count < 10 for count in counts)
                or sum(counts) != config['budget']):
            raise RuntimeError('Completed trial has inconsistent status or observation counts')
        if set(summary.get('output_sha256', {})) != {'trajectory.csv', 'reports.csv'}:
            raise RuntimeError('Completed trial is missing the required output checksums')
        for name, digest in summary['output_sha256'].items():
            if hashlib.sha256((trial / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Completed output checksum mismatch')
        return summary
    trial.mkdir(parents=True)
    rows = simulate(algorithm, seed, config['budget'])
    reports = report_rows(rows, config['report_every'])
    _write_csv(trial / 'trajectory.csv', rows)
    _write_csv(trial / 'reports.csv', reports)
    summary = {'identity': identity, 'status': 'complete_fixed_budget', 'algorithm': algorithm,
               'observations': len(rows), 'initialization_observations': 50,
               'report_times': [row['t'] for row in reports],
               'counts_final': [rows[-1][f'n_{i}'] for i in range(5)],
               'winner_hat': rows[-1]['winner_hat'], 'statistical_stopping_evaluated': False,
               'rng_namespace': PROTOCOL_NAMESPACE,
               'output_sha256': {name: hashlib.sha256((trial / name).read_bytes()).hexdigest() for name in ['trajectory.csv', 'reports.csv']}}
    (trial / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf8')
    (trial / 'COMPLETE').write_text('fixed budget reached\n', encoding='utf8')
    return summary


def aggregate_reports(output, method, seeds):
    grouped = {}
    for seed in seeds:
        path = Path(output).resolve() / method / f'seed_{seed:03d}' / 'reports.csv'
        with path.open(encoding='utf8', newline='') as stream:
            for row in csv.DictReader(stream):
                grouped.setdefault(int(row['t']), []).append(row)
    result = []
    for t, rows in sorted(grouped.items()):
        report = {'t': t, 'n_runs': len(rows)}
        for key in rows[0]:
            if key != 't':
                report['mean_' + key] = math.fsum(float(row[key]) for row in rows) / len(rows)
        result.append(report)
    _write_csv(Path(output).resolve() / method / 'reports_mean.csv', result)
