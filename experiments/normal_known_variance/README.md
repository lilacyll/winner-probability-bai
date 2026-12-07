# Gaussian rewards with known variances

```text
means                = [0.50, 0.40, -0.10, -0.40, -0.70]
known std. devs.      = [0.20, 0.80, 0.20, 0.20, 0.20]
mean domain          = [-1, 1]^5
initial observations = 10 per arm, 50 total
error tolerances     = [0.1, 0.01, 0.001, 0.0001, 0.00001]
base seeds           = 0, ..., 99
maximum observations = no limit
```

| CLI algorithm | Curve | Component | Stopping-time field |
| --- | --- | --- | --- |
| `tas_p_ours` | TaS-P (Ours) | `ours/` | `tau_certified_rho10` |
| `tas_p_chernoff` | TaS-P (Chernoff) | `baseline/` | `tau_backtracked_block_exact` |
| `oracle_chernoff` | Oracle (Chernoff) | `baseline/` | `tau_backtracked_block_exact` |
| `uniform_chernoff` | Uniform (Chernoff) | `baseline/` | `tau_backtracked_block_exact` |
| `tas_kaufmann` | Classical TaS | `baseline/` | `tau_backtracked_block_exact` |
| `lucb` | LUCB | `baseline/` | `tau_backtracked_block_exact` |
| `bt2_chernoff` (alias `bt2`) | BT2 | `bt2/` | `tau_backtracked_block_exact` |

## Run

Install the repository's `requirements.txt` in an environment where python-flint
can load, then run from the repository root:

```bash
# Validate configurations and fixed Oracle inputs without drawing observations.
python experiments/normal_known_variance/run.py --algorithm all --dry-run

# Build deterministic numerical enclosure tables; this does not run experiments.
python experiments/normal_known_variance/prepare.py --component ours

# Seven methods, 100 seeds, five risk levels: 3500 result cells.
python experiments/normal_known_variance/run.py --algorithm all --output results/normal_known_variance

# One method and one seed, across the five risk levels.
python experiments/normal_known_variance/run.py --algorithm tas_p_ours --seed-start 0 --seed-stop 0 --output results/normal_known_variance_one_seed

# Resume interrupted runs and continue any remaining cells.
python experiments/normal_known_variance/run.py --algorithm all --resume --output results/normal_known_variance
```

All algorithms accept `--seed-start`, `--seed-stop`, an optional
`--delta`, and `--resume`. Omitting `--delta` runs all five risk levels. The same
options are accepted with `--algorithm all`. For example:

```bash
python experiments/normal_known_variance/run.py --algorithm bt2_chernoff --seed-start 0 --seed-stop 0 --delta 0.1 --output results/normal_known_variance_bt2
```

## Stopping, outputs and recovery

The 50 initialization observations are included in the total. All methods save
each trial under `<output>/algorithms/<algorithm>/seed_NNN/delta_*/`, write
`trial_summary.json`, and create a `COMPLETE` marker only after stopping. The
shared summary fields include
`algorithm`, `base_seed_id`, `delta`, `stopped`, `t_final`, `recommendation`, and
`error`.

`--resume` restores validated checkpoints, configuration and trial identities,
RNG state, stored observations and pending work. An unfinished check is handled
before further sampling. Completed trials are reused; unstarted trials start
normally.

For Ours and the shared-trajectory baseline methods, risk levels run in their
configured order. A completed preceding level provides a read-only observation
prefix; the next level recomputes stopping checks. Selecting a later `--delta` on its own
requires the immediately preceding level to have stopped in the same output
root. LUCB uses separate delta-dependent paths.

The baseline runner retains `tau_online_grid` and the reported stopping field
`tau_backtracked_block_exact`. Ours checks every observation after initialization
and sets `tau_certified_rho10` at its certified crossing; it does not use sparse
grid binary backtracking.

## Numerical interpretation

Ours uses the fixed-rho Gaussian-mixture threshold with `rho=10`, conservative
threshold enclosures, a representable-center correction and a validated
threshold-sublevel certificate.

Every earlier Ours check must resolve as a certified noncrossing decision before
sampling continues.
The Ours configuration retains `global_exact_first_passage_claimed=true` only
with `exactness_condition="all_prior_rounds_certified"` and
`first_passage_scope="implemented_corrected_boundary_procedure"`. A summary sets
this flag only for a stopped, successfully completed online rho10 run.
Interrupted runs do not make this claim. The active validator checks full round
coverage, every decision-certification flag, and the final stopping certificate.
