# Best Arm Identification via Winner Probability
[![arXiv](https://img.shields.io/badge/arXiv-2612.25988-b31b1b.svg)](https://arxiv.org/abs/2612.25988)

Algorithm implementations for four experiments in three distribution settings.

## Experiments and directory layout

| Directory | Setting / paper figures | Algorithms |
| --- | --- | --- |
| [normal_unknown_variance_fixed_budget](experiments/normal_unknown_variance_fixed_budget/) | Normal with unknown variance; fixed-budget sampling; Figures 3 and 4 | TaS-P, Oracle, Uniform, LUCB-P, BT2-P |
| [normal_unknown_variance](experiments/normal_unknown_variance/) | Normal with unknown variance; stopping; Figure 5 left | TaS-P, Oracle, Uniform |
| [lognormal](experiments/lognormal/) | Lognormal; stopping; Figure 5 right | TaS-P, Oracle, Uniform |
| [normal_known_variance](experiments/normal_known_variance/) | Normal with known variance; stopping; Figure 6 | TaS-P (Ours), TaS-P / Oracle / Uniform (Chernoff), Classical TaS, BT2, LUCB |

## Installation

The target environment is **CPython 3.11**, using CPU computation. From the repository root, create an environment and install the pinned dependencies.

Linux/macOS:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If activation is unavailable, call the environment's Python directly (`.venv/bin/python` or `.\.venv\Scripts\python.exe`) in place of `python` for dependency installation and the run commands. This does not require changing the system execution policy.

The Windows setup command uses the Python Launcher; if `py` is unavailable, use the path to your CPython 3.11 executable instead of `py -3.11`.

`requirements.txt` pins NumPy 1.26.4, SciPy 1.11.4, pandas 2.1.4, PyArrow 14.0.2, python-flint 0.8.0, and mpmath 1.3.0. These are recorded dependency versions, not a minimum-version specification. No GPU or commercial optimizer is required. The fixed-budget runtime uses NumPy and SciPy; interval-based stopping additionally requires a working native `python-flint` installation for Arb arithmetic. Full-grid runtime and memory requirements have not been benchmarked.

## Prepare and run

Run all examples from the repository root, in the environment above. Use a new output directory for a new experiment run. Seed ranges are inclusive and restricted to `0,...,99`. The stopping experiments support only `delta = 0.1, 0.01, 0.001, 0.0001, 0.00001`; this minimum risk is unrelated to the exploration floor.

First inspect component configurations without sampling:

```sh
python experiments/normal_unknown_variance_fixed_budget/run.py --algorithm all --seed-start 0 --seed-stop 0 --dry-run
python experiments/normal_unknown_variance/run.py --algorithm tas-p --seed 0 --delta 0.1 --dry-run
python experiments/lognormal/run.py --algorithm tas-p --seed 0 --delta 0.1 --dry-run
python experiments/normal_known_variance/run.py --algorithm all --dry-run
```

These component dry runs inspect configurations and, where applicable, fixed Oracle identities. They do not execute the sampling or certification routines and do not establish that native numerical dependencies can load.

Prepare deterministic enclosure tables before running the interval-based stopping methods:

```sh
python experiments/normal_unknown_variance/prepare.py
python experiments/lognormal/prepare.py
python experiments/normal_known_variance/prepare.py --component ours
```

Preparation builds numerical tables without drawing experimental observations. It requires `python-flint` to load successfully. The fixed-budget experiment needs no preparation. The selected known-variance baselines and BT2 do not require these tables; `--component all` also prepares unused shared certificate utilities in the baseline component.

Start with one seed:

```sh
python experiments/normal_unknown_variance_fixed_budget/run.py --algorithm all --seed-start 0 --seed-stop 0 --output results/fixed_budget
python experiments/normal_unknown_variance/run.py --algorithm tas-p --seed 0 --delta 0.1 --output results/unknown
python experiments/lognormal/run.py --algorithm tas-p --seed 0 --delta 0.1 --output results/lognormal
python experiments/normal_known_variance/run.py --algorithm tas_p_ours --seed-start 0 --seed-stop 0 --delta 0.1 --output results/known
```

| Experiment | Accepted `--algorithm` values |
| --- | --- |
| Unknown variance, fixed budget | `all`, `tas-p`, `oracle`, `uniform`, `lucb-p`, `bt2-p` |
| Unknown variance / lognormal stopping | `tas-p`, `oracle`, `uniform` |
| Known variance | `all`, `tas_p_ours`, `tas_p_chernoff`, `oracle_chernoff`, `uniform_chernoff`, `tas_kaufmann` (Classical TaS), `bt2_chernoff` (alias `bt2`), `lucb` |

The Figure 5 drivers require an explicit algorithm, seed, and delta for each call. For each algorithm/seed, run deltas in the order listed above using the same resolved output root: a later delta requires the immediately preceding trial to be complete. For example, after the `results/unknown` trial above succeeds:

```sh
python experiments/normal_unknown_variance/run.py --algorithm tas-p --seed 0 --delta 0.01 --output results/unknown
```

All known-variance methods accept a seed range, an optional `--delta`, and `--resume`, including with `--algorithm all`. Omitting `--delta` runs all five levels. Ours and the shared-trajectory baselines require the preceding level to have stopped before a selected later delta can run. LUCB uses separate delta-dependent paths. BT2 replays the same deterministic seed path from initialization for each selected delta and does not require preceding output. BT2 is included among the seven methods; its alias `bt2` is not an eighth method.

### Fresh full grids

After any required preparation:

```sh
python run_grid.py --experiment normal_unknown_variance_fixed_budget --output results/grid_fixed_budget
python run_grid.py --experiment normal_unknown_variance --output results/grid_unknown
python run_grid.py --experiment lognormal --output results/grid_lognormal
python run_grid.py --experiment normal_known_variance --output results/grid_known
```

The default grids contain 500, 1,500, 1,500, and 3,500 method/seed[/delta] records, respectively, using seeds 0 through 99. Shared trajectories mean that different delta records are not independent runs. The driver runs sequentially, requires a nonexistent or empty output directory, and has no `--workers` or `--resume` option. `--distribution` is an alias for `--experiment`. All four grids accept seed subsets.

Appending `--dry-run` to a root grid command prints its size and a preview of commands only. It does not invoke the component validators or validate every configuration. Use the component dry runs above for those checks.

## Checkpoints and recovery

A **checkpoint** saves computation state for recovery. A **stopping check** evaluates a statistical rule. **Backtracking** searches stored observations for an earlier crossing. These are separate operations.

| Experiment / component | Supported recovery |
| --- | --- |
| Fixed budget | `--resume` reuses completed trials after checking configuration, code, and output digests, and starts unstarted trials normally. It does not resume a partial trajectory; rerun only the affected method/seed in a fresh output directory, preserving the other completed results. |
| Unknown variance / lognormal stopping | `--resume` restores an incomplete trial from a valid checkpoint, including sampling, pending certification, and backtracking state. A completed trial is rejected rather than rerun. |
| Known variance: Ours, five baselines and BT2 | `--resume` restores interrupted trials, reuses valid stopped cells, and starts unstarted cells in the requested range. Pending checks finish before further sampling. Old capped configurations, checkpoints and terminal results require a fresh output root. |

If one of the single-seed stopping examples above was interrupted before completion, repeat its original selection and output path with `--resume`. Do not run the Figure 5 recovery command for a trial that already completed:

```sh
python experiments/normal_unknown_variance/run.py --algorithm tas-p --seed 0 --delta 0.1 --output results/unknown --resume
python experiments/lognormal/run.py --algorithm tas-p --seed 0 --delta 0.1 --output results/lognormal --resume
python experiments/normal_known_variance/run.py --algorithm tas_p_ours --seed-start 0 --seed-stop 0 --delta 0.1 --output results/known --resume
```

For a previously completed fixed-budget selection, this checks and reuses its results:

```sh
python experiments/normal_unknown_variance_fixed_budget/run.py --algorithm all --seed-start 0 --seed-stop 0 --output results/fixed_budget --resume
```

Resume through the experiment-specific entry point, not `run_grid.py`. After an interrupted full grid, recover the affected method/seed/delta and continue remaining selections with the component driver. The original full-grid command will reject a nonempty output directory. For Figure 5, do not include already completed trials in a recovery loop; recover the incomplete trial, then invoke the remaining deltas in order.

Keep the same resolved output root, source code, configuration, and numerical-table files. Checkpoints include identities and checksums as well as random states, counts, observations, and algorithm state; saved identity checks reject incompatible checkpoints. Preserve preceding-delta outputs used by shared trajectories. Changing the working directory changes the meaning of a relative output path. Checksum validation establishes saved-state integrity, not the mathematical validity of the saved numerical decisions.

For all checkpoint-enabled stopping runners, retain the entire trial directory, not just a checkpoint JSON file. SIGINT/SIGTERM request a cooperative pause; allow current work to reach a checkpointable boundary. Recovery after forced termination requires a valid saved checkpoint, and unsaved progress may be lost. For Figure 5, an online crossing followed by an unfinished backtracking stage is still an incomplete trial and does not receive a `COMPLETE` marker.

## Stopping checks, backtracking, and outputs

All observation counts include the 50 initialization observations. Fixed-budget runs end at 4,000 by design. Their `trajectory.csv`, `reports.csv`, `summary.json`, and completion marker `COMPLETE` are stored under `<output>/<method>/seed_NNN/`. Reports occur every 250 observations; the first window includes initialization. `<output>/<method>/reports_mean.csv` averages only the seed range requested in the latest invocation and records `n_runs`.

| Stopping methods | Checks and reported count |
| --- | --- |
| Unknown variance / lognormal | An instance- and method-dependent sparse grid, then binary backtracking under a **persistent-crossing assumption**. `tau_online_grid` is the online detection time; `tau_backtracked_adjacent` is the reported recovered count. |
| Known variance: TaS-P (Ours) | Checks each observation from `t = 50` using the corrected rho10 procedure. `tau_certified_rho10` records its certified crossing. |
| Known variance: five baselines | Checks each observation from `t = 50`, except LUCB, which checks after a completed two-arm update. `tau_backtracked_block_exact` is obtained by replaying legal checks within the detected block; `tau_online_grid` retains the detection time. The active configuration uses an observation interval of one. |
| Known variance: BT2 | Checks each observation from `t = 50`; `tau_backtracked_block_exact = tau_online_grid`. `tau_backtracked` is retained as an alias. |

The `exact` suffix in `tau_backtracked_block_exact` refers to the stored block-replay procedure. 

All seven known-variance methods run without a maximum observation count. Reaching 4000 observations does not stop or censor a trial. Results use `<output>/algorithms/<algorithm>/seed_NNN/delta_*/trial_summary.json` and a `COMPLETE` marker after stopping. BT2 uses `algorithm="bt2_chernoff"`; all methods use zero-based recommendation and arm indices. The 4000-observation fixed budget applies only to Figures 3 and 4.

## Numerical scope and reproducibility

- Both known-variance TaS-P variants use FL allocation and cumulative C-Tracking with `epsilon_t = 1 / (2 sqrt(K^2 + t))`.
- Winner-probability Chernoff projections use multistart SLSQP. Classical TaS and BT2 use mean-based pairwise statistics; LUCB uses confidence-bound separation.
- Ours uses a corrected Gaussian-mixture boundary with `rho = 10`; unknown-variance and lognormal stopping use NIG-mixture boundaries. The fixed-budget component retains its separate GL16 probability/analytic-gradient implementation. Its LUCB-P bounds use ordinary floating-point padding, not the Arb stopping certificate.

This repository excludes raw data, fitting/selection pipelines, historical results, plotting scripts, paper files, server-operation scripts, and experiments outside the four directories. The fitted model originates from the Technion 1999 Anonymous Bank call-center data. Consult the provider's acknowledgment and notification instructions in the [data documentation](https://serveng.technion.ac.il/files/Homeworks/callcenterdata/documentation.pdf) when using the underlying data or fitting study.

## Paper and license

The companion manuscript's working title is *Best Arm Identification via Winner Probability*. A public paper link and final citation will be added when available.

