# Lognormal

TaS-P, fixed-allocation Oracle, and Uniform for the five-arm lognormal model
used in Figure 5, right. Algorithms operate on `X = -log(D)`, so maximizing
winner probability corresponds to the shortest service duration `D`.
`instances/simulation_data.json` contains the fitted means, standard deviations,
and arm labels. Each arm's parameter domain is `[-6,-4] x [0.50,1.00]`.
Observations are generated from this configured distribution.

The model was fitted to the Technion 1999 Anonymous Bank call-center data;
see the [data documentation](https://serveng.technion.ac.il/files/Homeworks/callcenterdata/documentation.pdf).
Consult the provider's acknowledgment and notification instructions when
using the source data. The inherited labels identify simulation arms. Raw records, fitting scripts,
instance-selection records, and historical trial outputs are not distributed.
Any statistical guarantee is conditional on the exact configured lognormal /
negative-log Gaussian model, rather than an unconditional claim for real calls.

## Run

Run all commands from the repository root after installing the requirements.
Validate the configuration and fixed Oracle allocation without sampling,
creating results, or preparing a numerical table:

```sh
python experiments/lognormal/run.py --algorithm tas-p --seed 0 --delta 0.1 --dry-run
```

The output includes the canonical configuration hash and checked allocation
identity. The dry run does not require a preceding delta's trajectory.
Prepare the numerical table, then run one trial:

```sh
python experiments/lognormal/prepare.py
python experiments/lognormal/run.py --algorithm tas-p --seed 0 --delta 0.1 --output results/lognormal
```

Preparation builds an 80,000-cell interval Gaussian CDF table under
`src/wpbai_operator/vendor`; it performs no experiment but requires the numerical
dependencies and can take several minutes. `prepare.py --force` rebuilds it.

`run.py` runs exactly one method, seed and risk level. Methods are `tas-p`,
`oracle`, and `uniform`; seeds are 0–99. Run risk levels in order
`0.1`, `0.01`, `0.001`, `0.0001`, `0.00001` for each method and seed, with the same
output directory. The smallest supported delta is `0.00001`; this is a risk
level, not an exploration floor. Each subsequent trial reuses the completed
trajectory at the immediately preceding risk level. For example:

```sh
python experiments/lognormal/run.py --algorithm tas-p --seed 0 --delta 0.01 --output results/lognormal
```

The chain is located by the resolved absolute `--output` path. Keep the same
working directory across commands, or use the same absolute output path.
`--resume` continues an incomplete trial with matching configuration and code
identity; use a new output directory after changing the implementation.

## Implementation and reporting

`configs/lognormal.json` contains the runtime settings. Oracle reads
`oracle_targets/lognormal_oracle.json` and samples categorically with the supplied
fixed weights. The loader verifies the model identity, file digest, weight
digest, and simplex constraints. The allocation is a fixed numerical input
with no global optimality claim. An offline Oracle optimizer is not included.
Runtime local allocation and KL-projection optimization remain in `numerics.py`
because the algorithms use them.

Internal method IDs are `fl_tas_p_ours_operator`, `oracle_operator`, and
`uniform_operator`; their public labels are TaS-P, Oracle, and Uniform.
The internal module name and fixed random-stream namespace are retained.
Pairwise compatibility branches are not exposed or scheduled by this CLI.

`certificate.py` performs interval branch and bound over Gaussian
winner-probability alternatives. `thresholds.py` uses the NIG mixture boundary
with the finite-precision center correction.

Stopping checks use a sparse, instance-dependent grid. After an online crossing,
binary backtracking uses the persistent-crossing assumption and fails closed
when it detects a violation. `tau_online_grid` records the online detection;
`tau_backtracked_adjacent` records the recovered adjacent crossing. The
successful recommendation is the certified leader at the online crossing.
The Gauss-Hermite plug-in winner is retained separately in diagnostic records.
