"""Gaussian probability and allocation helpers used by this experiment.

Selected without mathematical changes from the audited shared library. The
release omits unrelated simulation entry points and plotting implementations.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, roots_hermite

@lru_cache(maxsize=16)
def hermgauss_cached(n_gh: int) -> Tuple[np.ndarray, np.ndarray]:
    """Stable Gauss-Hermite nodes and weights for exp(-x**2)."""
    x, w = roots_hermite(n_gh)
    return x.astype(float), w.astype(float)


def winner_probabilities(mu: Sequence[float], sigma: Sequence[float], n_gh: int = 384) -> np.ndarray:
    """Winner probabilities for independent Gaussian location-scale arms.

    P_k(theta) = E[prod_{j != k} Phi((X_k - mu_j) / sigma_j)].
    Gauss-Hermite quadrature is accurate and deterministic for the smooth
    Gaussian instances used in the paper experiments.
    """
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if mu.ndim != 1 or sigma.ndim != 1 or len(mu) != len(sigma):
        raise ValueError("mu and sigma must be one-dimensional arrays of the same length")
    if np.any(sigma <= 0):
        raise ValueError("All sigma values must be positive")

    x, w = hermgauss_cached(n_gh)
    root_pi = math.sqrt(math.pi)
    root_two = math.sqrt(2.0)
    k = len(mu)
    probs = np.zeros(k, dtype=float)
    for arm in range(k):
        y = mu[arm] + root_two * sigma[arm] * x
        z = (y[:, None] - mu[None, :]) / sigma[None, :]
        cdfs = ndtr(z)
        cdfs[:, arm] = 1.0
        probs[arm] = float(np.dot(w, np.prod(cdfs, axis=1)) / root_pi)

    probs = np.clip(probs, 0.0, 1.0)
    total = float(probs.sum())
    if total > 0:
        probs = probs / total
    return probs


def allocation_rate(w: Sequence[float], deltas: Sequence[float], q: np.ndarray) -> float:
    w_arr = np.asarray(w, dtype=float)
    deltas_arr = np.asarray(deltas, dtype=float)
    q_arr = np.asarray(q, dtype=float)
    safe_w = np.maximum(w_arr, 1e-12)
    denom = np.sum(q_arr / safe_w[:, None], axis=0)
    denom = np.maximum(denom, 1e-18)
    rates = (deltas_arr**2) / (2.0 * denom)
    return float(np.min(rates))


def optimize_local_allocation(
    deltas: Sequence[float],
    q: np.ndarray,
    min_weight: float = 1e-5,
    random_fallback_points: int = 256,
    seed: int = 12345,
) -> Dict[str, Any]:
    """Maximize the local Fisher min-rate over the simplex.

    The epigraph variable keeps all challenger rates smooth.  Directly
    minimizing ``-min(rate_j)`` is both nonsmooth and badly scaled for K>=5,
    where the rate is often around 1e-3 or below.
    """
    q_arr = np.asarray(q, dtype=float)
    deltas_arr = np.asarray(deltas, dtype=float)
    k = q_arr.shape[0]
    if k == 0 or q_arr.shape[1] == 0:
        w = np.ones(max(k, 1), dtype=float) / max(k, 1)
        return {"w": w, "rate": math.inf, "success": True, "message": "No challengers"}

    min_weight = min(min_weight, 0.5 / k)
    numerical_floor = max(float(min_weight), 1e-12)
    delta_squares = deltas_arr**2

    def rates_fast(w: np.ndarray) -> np.ndarray:
        safe_w = np.maximum(w, numerical_floor)
        denom = np.sum(q_arr / safe_w[:, None], axis=0)
        denom = np.maximum(denom, 1e-18)
        return delta_squares / (2.0 * denom)

    def rate_fast(w: np.ndarray) -> float:
        return float(np.min(rates_fast(w)))

    importance = np.sqrt(np.sum(q_arr / np.maximum(deltas_arr[None, :] ** 2, 1e-12), axis=1))
    if float(importance.sum()) <= 0:
        starts = [np.ones(k, dtype=float) / k]
    else:
        starts = [
            np.ones(k, dtype=float) / k,
            (importance + min_weight) / float((importance + min_weight).sum()),
        ]

    best_w = starts[0]
    best_rate = rate_fast(best_w)
    best_message = "initial"
    success = False
    for start in starts:
        start = np.maximum(start, numerical_floor)
        start = start / float(start.sum())
        scale = max(rate_fast(start), 1e-15)
        initial = np.concatenate([start, [rate_fast(start) / scale]])
        constraints = [
            {"type": "eq", "fun": lambda vector: float(np.sum(vector[:k]) - 1.0)}
        ]
        constraints.extend(
            {
                "type": "ineq",
                "fun": lambda vector, challenger=challenger: float(
                    rates_fast(vector[:k])[challenger] / scale - vector[-1]
                ),
            }
            for challenger in range(q_arr.shape[1])
        )
        result = minimize(
            lambda vector: -float(vector[-1]),
            initial,
            method="SLSQP",
            bounds=[(numerical_floor, 1.0)] * k + [(0.0, None)],
            constraints=constraints,
            options={"maxiter": 2000, "ftol": 1e-13, "disp": False},
        )
        candidate = np.asarray(
            result.x[:k] if result.x is not None else start, dtype=float
        )
        candidate = np.maximum(candidate, numerical_floor)
        candidate = candidate / float(candidate.sum())
        rate = rate_fast(candidate)
        if rate > best_rate or (
            math.isclose(rate, best_rate, rel_tol=0.0, abs_tol=1e-15)
            and tuple(candidate.tolist()) < tuple(best_w.tolist())
        ):
            best_w = candidate
            best_rate = rate
            best_message = str(result.message)
            success = bool(result.success)

    if not success:
        rng = np.random.default_rng(seed)
        alpha = np.ones(k, dtype=float)
        for _ in range(random_fallback_points):
            candidate = rng.dirichlet(alpha)
            candidate = np.maximum(candidate, numerical_floor)
            candidate = candidate / float(candidate.sum())
            rate = rate_fast(candidate)
            if rate > best_rate:
                best_w = candidate
                best_rate = rate
                best_message = "random_fallback"

    return {"w": best_w, "rate": best_rate, "success": success, "message": best_message}
