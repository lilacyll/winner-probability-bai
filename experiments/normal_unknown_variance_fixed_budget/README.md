# Normal with unknown variance: fixed budget

This directory contains the sampling experiment for Figures 3 and 4: TaS-P,
Oracle, Uniform, LUCB-P, and BT2-P. Figure 3 displays four methods, omitting
Uniform; Figure 4 includes all five. All methods share this runner and model.

The five Gaussian means are `(0.50, 0.40, -0.10, -0.40, -0.70)` and standard
deviations are `(0.10, 1.50, 1.00, 1.10, 1.50)`. Each unknown mean and standard
deviation belongs to `[-1,1] x [0.10,1.50]`.

The historical simulations ran for 4,000 observations, including ten
round-robin initialization observations per arm (50 observations in total).
The sampling recursion does not depend on the eventual horizon. There is
**no statistical stopping rule or stopping-risk delta** in this experiment.

## Run

Run commands from the repository root after installing `requirements.txt`.
No `prepare.py`, CDF cache, or interval-certification setup is needed here.
The runtime uses NumPy and SciPy; it does not import the stopping experiments.

Inspect a five-method plan without sampling or writing an output directory:

```sh
python experiments/normal_unknown_variance_fixed_budget/run.py --algorithm all --seed-start 0 --seed-stop 0 --dry-run
```

Run one method and seed:

```sh
python experiments/normal_unknown_variance_fixed_budget/run.py --algorithm tas-p --seed-start 0 --seed-stop 0 --output results/normal_unknown_variance_fixed_budget
```

Run the complete five-method, 100-seed grid:

```sh
python experiments/normal_unknown_variance_fixed_budget/run.py --algorithm all --seed-start 0 --seed-stop 99 --output results/normal_unknown_variance_fixed_budget
```

Method choices are `all`, `tas-p`, `oracle`, `uniform`, `lucb-p`, and `bt2-p`.
Both seed endpoints are inclusive and must be between 0 and 99. The budget and
reporting interval are fixed in `configs/normal_unknown_variance_fixed_budget.json`.
Trials run sequentially; TaS-P solves its allocation problem before each adaptive
observation. `--resume` reuses completed trials only when configuration, code,
and output checksums match. An incomplete trial requires a fresh output
directory; this wrapper does not resume a partial trajectory.

## Sampling implementation

The numerical and sampling functions were extracted from the verified source
behind the paper's per-seed plotting inputs. Probability integration uses
16-point Gauss–Legendre quadrature on intervals determined by the current
Gaussian parameters. TaS-P uses analytic probability gradients, an SLSQP
allocation solve, and cumulative C-Tracking with the original vanishing floor
`1 / (2 * sqrt(K*K + t))`. Here `t` includes initialization. This is the
fixed-budget source implementation, whose probability/gradient computation
differs from the separate stopping experiment's Gauss–Hermite computation.

The plug-in Gaussian estimates clip the empirical mean to the model domain.
The variance uses denominator `n`, is centered at this clipped mean, and is
clipped to the allowed variance interval. Uniform selects the least-sampled
arm, breaking ties by the smallest index. Oracle draws categorically from the
supplied fixed weights. Their float64 digest is checked when loading the
configuration. These numerical weights carry no global optimality claim; an
offline Oracle optimizer is not included.

LUCB-P chooses the plug-in winner-probability leader and the other arm with
the largest winner-probability upper bound, then samples those two arms in
sequence. Its parameter intervals use Student's t and chi-squared quantiles
with `alpha_n = 0.05 / (2*K*n*(n-1))`, and sample variance with denominator
`n-1`. The intervals are intersected with the model domain; an empty
intersection falls back to that arm's full domain. Probability bounds use
513 quantile intervals and the source's floating-point padding. The constant
`0.05` controls sampling confidence intervals; it is not a stopping tolerance.
These calculations are not the interval branch-and-bound stopping certificate.

BT2-P uses independent normal–inverse-gamma priors with mean `0`, precision
coefficient `0.01`, shape `2`, and scale `0.5`. Each round draws one joint
parameter vector from the posterior restricted to the compact model, ranks
the arms by their sampled winner probabilities, and chooses uniformly between
the top two. It is a posterior-rank rule, not rejection top-two Thompson
sampling. The original reward and algorithm random-stream namespaces are
retained; internal `FL` denotes the public `tas-p` method.

## Outputs

Each `<output>/<method>/seed_NNN/` contains:

- `trajectory.csv`: observations, selected arms, counts, sufficient statistics,
  plug-in parameters/probabilities, and sampling diagnostics at every step.
- `reports.csv`: cumulative counts/probabilities and gap estimates at
  `t = 250, 500, ..., 4000`, plus allocation shares for each consecutive
  250-observation window. The first window includes the 50 initial observations.
- `summary.json` and `COMPLETE`: completion status, identities, and output digests.

Column indices are zero-based: `pwin_hat_0` is paper arm 1, and
`gap_hat = pwin_hat_1 - pwin_hat_0` is the paper's estimated `P2 - P1`.
Gap estimates use all observations through `t`, rather than only that window.
`<output>/<method>/reports_mean.csv` averages the report rows over the seeds
requested in the latest invocation and records `n_runs`.
