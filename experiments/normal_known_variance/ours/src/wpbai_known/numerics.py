from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, roots_hermite


@lru_cache(maxsize=16)
def hermgauss_cached(n_gh: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = roots_hermite(int(n_gh))
    return nodes.astype(float), weights.astype(float)


def winner_probabilities(
    mu: Sequence[float], sigma: Sequence[float], n_gh: int = 64
) -> np.ndarray:
    mu_array = np.asarray(mu, dtype=float)
    sigma_array = np.asarray(sigma, dtype=float)
    if mu_array.ndim != 1 or sigma_array.shape != mu_array.shape:
        raise ValueError("mu and sigma must be same-length vectors")
    if np.any(sigma_array <= 0.0):
        raise ValueError("sigma must be positive")
    nodes, weights = hermgauss_cached(int(n_gh))
    result = np.empty(len(mu_array), dtype=float)
    for arm in range(len(mu_array)):
        latent = mu_array[arm] + math.sqrt(2.0) * sigma_array[arm] * nodes
        standardized = (latent[:, None] - mu_array[None, :]) / sigma_array[None, :]
        cdf = ndtr(standardized)
        cdf[:, arm] = 1.0
        result[arm] = float(np.dot(weights, np.prod(cdf, axis=1)) / math.sqrt(math.pi))
    result = np.clip(result, 0.0, 1.0)
    total = float(math.fsum(result.tolist()))
    if not total > 0.0:
        raise FloatingPointError("winner probabilities have nonpositive sum")
    return result / total


def known_variance_kl(mu_from: Sequence[float], mu_to: Sequence[float], sigma: Sequence[float]) -> np.ndarray:
    source = np.asarray(mu_from, dtype=float)
    target = np.asarray(mu_to, dtype=float)
    sigma_array = np.asarray(sigma, dtype=float)
    return (source - target) ** 2 / (2.0 * sigma_array**2)


def constrained_means(counts: np.ndarray, sums: np.ndarray, bounds: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    counts_array = np.asarray(counts, dtype=float)
    if np.any(counts_array <= 0.0):
        raise ValueError("all arms must be observed before estimating all means")
    unconstrained = np.asarray(sums, dtype=float) / counts_array
    constrained = np.clip(unconstrained, float(bounds[0]), float(bounds[1]))
    return unconstrained, constrained


def wp_local_geometry(
    mu: Sequence[float], sigma: Sequence[float], n_gh: int, rel_step: float
) -> dict[str, Any]:
    mu_array = np.asarray(mu, dtype=float)
    sigma_array = np.asarray(sigma, dtype=float)
    pwin = winner_probabilities(mu_array, sigma_array, n_gh=n_gh)
    leader = int(np.argmax(pwin))
    challengers = tuple(arm for arm in range(len(mu_array)) if arm != leader)
    gaps = np.asarray([pwin[leader] - pwin[c] for c in challengers], dtype=float)
    gradients = np.empty((len(mu_array), len(challengers)), dtype=float)
    # A perturbed parameter point determines the complete P(win) vector.  It
    # does not depend on which challenger column consumes that vector, so each
    # unique point is evaluated exactly once per observation.
    for arm in range(len(mu_array)):
        step = float(rel_step) * max(
            1.0, abs(float(mu_array[arm])), float(sigma_array[arm])
        )
        plus = mu_array.copy()
        minus = mu_array.copy()
        plus[arm] += step
        minus[arm] -= step
        p_plus = winner_probabilities(plus, sigma_array, n_gh=n_gh)
        p_minus = winner_probabilities(minus, sigma_array, n_gh=n_gh)
        for column, challenger in enumerate(challengers):
            gradients[arm, column] = (
                (p_plus[leader] - p_plus[challenger])
                - (p_minus[leader] - p_minus[challenger])
            ) / (2.0 * step)
    q = sigma_array[:, None] ** 2 * gradients**2
    return {
        "pwin": pwin,
        "leader": leader,
        "challengers": challengers,
        "gaps": gaps,
        "gradient_mu": gradients,
        "q": q,
    }


def mean_local_geometry(mu: Sequence[float], sigma: Sequence[float]) -> dict[str, Any]:
    mu_array = np.asarray(mu, dtype=float)
    sigma_array = np.asarray(sigma, dtype=float)
    leader = int(np.argmax(mu_array))
    challengers = tuple(arm for arm in range(len(mu_array)) if arm != leader)
    gaps = np.asarray([mu_array[leader] - mu_array[c] for c in challengers], dtype=float)
    q = np.zeros((len(mu_array), len(challengers)), dtype=float)
    for column, challenger in enumerate(challengers):
        q[leader, column] = sigma_array[leader] ** 2
        q[challenger, column] = sigma_array[challenger] ** 2
    return {
        "leader": leader,
        "challengers": challengers,
        "gaps": gaps,
        "q": q,
    }


def allocation_rate(weights: Sequence[float], gaps: Sequence[float], q: np.ndarray) -> float:
    weights_array = np.maximum(np.asarray(weights, dtype=float), 1e-15)
    gaps_array = np.asarray(gaps, dtype=float)
    denominator = np.sum(np.asarray(q, dtype=float) / weights_array[:, None], axis=0)
    rates = gaps_array**2 / (2.0 * np.maximum(denominator, 1e-300))
    return float(np.min(rates))


def optimize_local_allocation(
    gaps: Sequence[float],
    q: np.ndarray,
    min_weight: float,
    *,
    tie_tolerance_relative: float = 1e-12,
) -> dict[str, Any]:
    q_array = np.asarray(q, dtype=float)
    k = q_array.shape[0]
    floor = min(float(min_weight), 0.5 / k)
    uniform = np.full(k, 1.0 / k)
    importance = np.sqrt(
        np.sum(q_array / np.maximum(np.asarray(gaps)[None, :] ** 2, 1e-18), axis=1)
    )
    starts = [uniform]
    if float(np.sum(importance)) > 0.0:
        starts.append(np.maximum(importance, floor) / np.sum(np.maximum(importance, floor)))
    candidates: list[tuple[float, np.ndarray, bool, str, int]] = []
    for start in starts:
        result = minimize(
            lambda w: -allocation_rate(w, gaps, q_array),
            np.asarray(start, dtype=float),
            method="SLSQP",
            bounds=[(floor, 1.0) for _ in range(k)],
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
            options={"maxiter": 400, "ftol": 1e-13, "disp": False},
        )
        candidate = np.asarray(result.x if result.x is not None else start, dtype=float)
        candidate = np.maximum(candidate, floor)
        candidate /= float(np.sum(candidate))
        candidates.append(
            (
                allocation_rate(candidate, gaps, q_array),
                candidate,
                bool(result.success),
                str(result.message),
                int(getattr(result, "nit", 0)),
            )
        )
    best_rate = max(item[0] for item in candidates)
    tolerance = tie_tolerance_relative * max(1.0, abs(best_rate))
    tied = [item for item in candidates if best_rate - item[0] <= tolerance]
    selected = min(tied, key=lambda item: tuple(float(x) for x in item[1]))
    return {
        "w_raw": selected[1],
        "rate": selected[0],
        "success": selected[2],
        "message": selected[3],
        "nit": selected[4],
        "candidate_count": len(candidates),
        "tie_count": len(tied),
        "min_weight": floor,
    }


from .vendor.theory_aligned import project_with_vanishing_floor


def blend_forced_mass(weights: Sequence[float], forced_mass: float) -> np.ndarray:
    weights_array = np.maximum(np.asarray(weights, dtype=float), 0.0)
    weights_array /= float(np.sum(weights_array))
    k = len(weights_array)
    mass = float(forced_mass)
    if not 0.0 <= mass < 1.0:
        raise ValueError("forced_mass must lie in [0,1)")
    return (1.0 - mass) * weights_array + mass / k


def plugin_target(
    algorithm: str,
    mu_hat: np.ndarray,
    sigma_known: np.ndarray,
    *,
    n_gh: int,
    rel_step: float,
    min_weight: float,
    forced_mass: float,
    global_t: int | None = None,
) -> dict[str, Any]:
    if algorithm == "tas_kaufmann":
        geometry = mean_local_geometry(mu_hat, sigma_known)
        geometry_id = "gaussian_mean_bai_local_exact_v1"
    elif algorithm in {"tas_p_chernoff", "tas_p_ours"}:
        geometry = wp_local_geometry(mu_hat, sigma_known, n_gh=n_gh, rel_step=rel_step)
        geometry_id = "known_sigma_wp_local_fisher_mu_only_v1"
    else:
        raise ValueError(f"algorithm {algorithm} has no plug-in target")
    is_tas_p = algorithm in {"tas_p_chernoff", "tas_p_ours"}
    optimized = optimize_local_allocation(
        geometry["gaps"], geometry["q"], min_weight=0.0 if is_tas_p else min_weight
    )
    epsilon = None
    if is_tas_p:
        # No permanent uniform mixture or optimization floor for TaS-P.
        # Offline asymptotic-rate diagnostics have no time index and use raw w.
        forced = np.asarray(optimized["w_raw"], dtype=float).copy()
        if global_t is not None:
            forced, epsilon = project_with_vanishing_floor(forced, int(global_t))
    else:
        forced = blend_forced_mass(optimized["w_raw"], forced_mass)
    return {
        **optimized,
        "w": forced,
        "geometry_id": geometry_id,
        "leader": int(geometry["leader"]),
        "pwin": geometry.get("pwin"),
        "forced_mass": 0.0 if is_tas_p else float(forced_mass),
        "epsilon_t": epsilon,
        "exploration_rule": "vanishing_floor_projection" if is_tas_p else "fixed_uniform_mixture",
        "target_global_t": global_t if is_tas_p else None,
    }



def wp_challenger_projection(
    weights: Sequence[float],
    mu_center: Sequence[float],
    sigma_known: Sequence[float],
    leader: int,
    challenger: int,
    *,
    bounds: tuple[float, float],
    n_gh: int,
    maxiter: int = 300,
    feasibility_tol: float = 1e-8,
) -> dict[str, Any]:
    weights_array = np.asarray(weights, dtype=float)
    center = np.asarray(mu_center, dtype=float)
    sigma = np.asarray(sigma_known, dtype=float)
    low, high = map(float, bounds)

    def objective(candidate: np.ndarray) -> float:
        return float(np.dot(weights_array, known_variance_kl(center, candidate, sigma)))

    def constraint(candidate: np.ndarray) -> float:
        pwin = winner_probabilities(candidate, sigma, n_gh=n_gh)
        return float(pwin[challenger] - pwin[leader])

    extreme = np.full(len(center), low)
    extreme[challenger] = high
    starts = [np.clip(center, low, high), extreme]
    swapped = np.clip(center.copy(), low, high)
    swapped[leader], swapped[challenger] = swapped[challenger], swapped[leader]
    starts.append(swapped)
    feasible: list[tuple[float, np.ndarray, bool, str, int, float]] = []
    for start in starts:
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=[(low, high) for _ in center],
            constraints=[{"type": "ineq", "fun": constraint}],
            options={"maxiter": int(maxiter), "ftol": 1e-12, "disp": False},
        )
        candidate = np.clip(
            np.asarray(result.x if result.x is not None else start, dtype=float), low, high
        )
        gap = constraint(candidate)
        if gap >= -float(feasibility_tol):
            feasible.append(
                (
                    objective(candidate),
                    candidate,
                    bool(result.success),
                    str(result.message),
                    int(getattr(result, "nit", 0)),
                    gap,
                )
            )
    if not feasible:
        gap = constraint(extreme)
        if gap < -float(feasibility_tol):
            raise RuntimeError("declared compact model contains no verified numerical challenger point")
        feasible.append((objective(extreme), extreme, False, "extreme_fallback", 0, gap))
    selected = min(feasible, key=lambda item: (item[0], tuple(float(x) for x in item[1])))
    return {
        "challenger": int(challenger),
        "upper_numeric": float(max(selected[0], 0.0)),
        "mu_alt": selected[1],
        "solver_success": selected[2],
        "message": selected[3],
        "nit": selected[4],
        "constraint_value": selected[5],
        "feasible_numeric": bool(selected[5] >= -float(feasibility_tol)),
    }


def wp_glr_numeric(
    counts_or_weights: Sequence[float],
    mu_center: Sequence[float],
    sigma_known: Sequence[float],
    *,
    bounds: tuple[float, float],
    n_gh: int,
    maxiter: int = 300,
) -> dict[str, Any]:
    center = np.asarray(mu_center, dtype=float)
    pwin = winner_probabilities(center, sigma_known, n_gh=n_gh)
    leader = int(np.argmax(pwin))
    projections = [
        wp_challenger_projection(
            counts_or_weights,
            center,
            sigma_known,
            leader,
            challenger,
            bounds=bounds,
            n_gh=n_gh,
            maxiter=maxiter,
        )
        for challenger in range(len(center))
        if challenger != leader
    ]
    active = min(projections, key=lambda item: (item["upper_numeric"], item["challenger"]))
    return {
        "z": float(active["upper_numeric"]),
        "leader": leader,
        "pwin": pwin,
        "active_challenger": int(active["challenger"]),
        "projections": projections,
        "formula_id": "known_sigma_wp_chernoff_glr_numeric_v1",
    }




@dataclass
class CumulativeCTracking:
    n_arms: int

    def __post_init__(self) -> None:
        self.cumulative_target = np.zeros(int(self.n_arms), dtype=float)
        self.steps = 0

    def choose(self, adaptive_counts: Sequence[int], target: Sequence[float]) -> tuple[int, np.ndarray]:
        target_array = np.asarray(target, dtype=float)
        if target_array.shape != (self.n_arms,):
            raise ValueError("target shape mismatch")
        self.cumulative_target += target_array
        self.steps += 1
        deficit = self.cumulative_target - np.asarray(adaptive_counts, dtype=float)
        return int(np.argmax(deficit)), deficit

    def state_dict(self) -> dict[str, Any]:
        return {"cumulative_target": self.cumulative_target.tolist(), "steps": self.steps}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cumulative_target = np.asarray(state["cumulative_target"], dtype=float)
        self.steps = int(state["steps"])
