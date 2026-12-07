from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .numerics import winner_probabilities, wp_glr_numeric


MEAN_GLR_FORMULA_ID = "gaussian_known_sigma_mean_chernoff_pairwise_v1"
CS_FORMULA_ID = "gaussian_known_sigma_anytime_union_pi2_over3_n2_v1"
LUCB_FORMULA_ID = "lucb_classic_two_arm_predecision_pair_v1"
SE_FORMULA_ID = "successive_elimination_simultaneous_commit_v1"


def mean_chernoff_statistic(counts: Sequence[int], mu_hat: Sequence[float], sigma: Sequence[float]) -> dict[str, Any]:
    counts_array = np.asarray(counts, dtype=float)
    means = np.asarray(mu_hat, dtype=float)
    sigma_array = np.asarray(sigma, dtype=float)
    leader = int(np.argmax(means))
    values = []
    for challenger in range(len(means)):
        if challenger == leader:
            continue
        denominator = sigma_array[leader] ** 2 / counts_array[leader] + sigma_array[challenger] ** 2 / counts_array[challenger]
        value = (means[leader] - means[challenger]) ** 2 / (2.0 * denominator)
        values.append((float(value), challenger))
    active_value, active_challenger = min(values, key=lambda item: (item[0], item[1]))
    return {
        "z": active_value,
        "leader": leader,
        "active_challenger": int(active_challenger),
        "formula_id": MEAN_GLR_FORMULA_ID,
        "status": "finite_mean_glr",
    }


def wp_chernoff_statistic(
    counts: Sequence[int],
    mu_hat: Sequence[float],
    sigma_known: Sequence[float],
    *,
    bounds: tuple[float, float],
    n_gh: int,
) -> dict[str, Any]:
    result = wp_glr_numeric(
        counts,
        mu_hat,
        sigma_known,
        bounds=bounds,
        n_gh=n_gh,
    )
    return {
        **result,
        "status": "finite_numeric_wp_glr",
        "solver_all_feasible": all(
            bool(item["feasible_numeric"]) for item in result["projections"]
        ),
    }


def confidence_intervals(
    counts: Sequence[int],
    mu_hat: Sequence[float],
    sigma_known: Sequence[float],
    delta: float,
) -> dict[str, np.ndarray]:
    counts_array = np.asarray(counts, dtype=float)
    means = np.asarray(mu_hat, dtype=float)
    sigma = np.asarray(sigma_known, dtype=float)
    if np.any(counts_array <= 0):
        raise ValueError("confidence intervals require positive intrinsic counts")
    beta = np.log(math.pi**2 * len(counts_array) * counts_array**2 / (3.0 * float(delta)))
    radius = sigma * np.sqrt(2.0 * beta / counts_array)
    return {
        "beta": beta,
        "radius": radius,
        "lower": means - radius,
        "upper": means + radius,
        "formula_id": CS_FORMULA_ID,
    }


def lucb_decision(
    counts: Sequence[int], mu_hat: Sequence[float], sigma_known: Sequence[float], delta: float
) -> dict[str, Any]:
    intervals = confidence_intervals(counts, mu_hat, sigma_known, delta)
    means = np.asarray(mu_hat, dtype=float)
    best = int(np.argmax(means))
    challengers = [arm for arm in range(len(means)) if arm != best]
    challenger = min(
        challengers,
        key=lambda arm: (-float(intervals["upper"][arm]), int(arm)),
    )
    stopped = bool(intervals["lower"][best] > intervals["upper"][challenger])
    return {
        **intervals,
        "best": best,
        "challenger": int(challenger),
        "pair": (best, int(challenger)),
        "stopped": stopped,
        "strict_margin": float(intervals["lower"][best] - intervals["upper"][challenger]),
        "sampling_formula_id": LUCB_FORMULA_ID,
        "confidence_formula_id": CS_FORMULA_ID,
    }


def successive_elimination_update(
    active_before: Sequence[int],
    counts: Sequence[int],
    mu_hat: Sequence[float],
    sigma_known: Sequence[float],
    delta: float,
) -> dict[str, Any]:
    intervals = confidence_intervals(counts, mu_hat, sigma_known, delta)
    active = tuple(sorted(int(arm) for arm in active_before))
    best_active_lcb = max(float(intervals["lower"][arm]) for arm in active)
    eliminated = tuple(
        arm for arm in active if float(intervals["upper"][arm]) < best_active_lcb
    )
    active_after = tuple(arm for arm in active if arm not in set(eliminated))
    if not active_after:
        raise AssertionError("strict simultaneous elimination removed every arm")
    return {
        **intervals,
        "active_before": active,
        "eliminated": eliminated,
        "active_after": active_after,
        "stopped": len(active_after) == 1,
        "winner": int(active_after[0]) if len(active_after) == 1 else None,
        "formula_id": CS_FORMULA_ID,
        "confidence_formula_id": CS_FORMULA_ID,
        "sampling_formula_id": SE_FORMULA_ID,
    }


def offline_round_metrics(
    counts: Sequence[int],
    sums: Sequence[float],
    mu_true: Sequence[float],
    sigma_known: Sequence[float],
    *,
    mu_bounds: tuple[float, float],
    n_gh: int,
) -> dict[str, Any]:
    counts_array = np.asarray(counts, dtype=float)
    observed = counts_array > 0
    mu_unconstrained = np.full(len(counts_array), np.nan)
    mu_unconstrained[observed] = np.asarray(sums, dtype=float)[observed] / counts_array[observed]
    mu_constrained = np.clip(mu_unconstrained, float(mu_bounds[0]), float(mu_bounds[1]))
    if np.all(observed):
        pwin = winner_probabilities(mu_constrained, sigma_known, n_gh=n_gh)
        winner = int(np.argmax(pwin))
    else:
        pwin = np.full(len(counts_array), np.nan)
        winner = None
    kl = np.full(len(counts_array), np.nan)
    if np.all(observed):
        kl = (
            (np.asarray(mu_constrained) - np.asarray(mu_true, dtype=float)) ** 2
            / (2.0 * np.asarray(sigma_known, dtype=float) ** 2)
        )
    return {
        "mu_hat_unconstrained": mu_unconstrained,
        "mu_hat": mu_constrained,
        "mu_boundary_hit": np.isfinite(mu_unconstrained)
        & (mu_unconstrained != mu_constrained),
        "pwin_hat": pwin,
        "winner_hat": winner,
        "kl_hat_to_true": kl,
    }
