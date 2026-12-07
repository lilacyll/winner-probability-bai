from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import minimize

from .vendor.theory_aligned import (
    GaussianModelBox,
    constrained_gaussian_point_estimate,
    project_with_vanishing_floor,
)
from .vendor.wpb_experiment_lib import (
    allocation_rate,
    optimize_local_allocation,
    winner_probabilities,
)


def gaussian_kl(
    mu_from: Sequence[float],
    sigma_from: Sequence[float],
    mu_to: Sequence[float],
    sigma_to: Sequence[float],
) -> np.ndarray:
    source_mu = np.asarray(mu_from, dtype=float)
    source_sigma = np.asarray(sigma_from, dtype=float)
    target_mu = np.asarray(mu_to, dtype=float)
    target_sigma = np.asarray(sigma_to, dtype=float)
    if not (
        source_mu.shape == source_sigma.shape == target_mu.shape == target_sigma.shape
        and source_mu.ndim == 1
    ):
        raise ValueError("Gaussian KL vectors must have the same one-dimensional shape")
    if np.any(source_sigma <= 0.0) or np.any(target_sigma <= 0.0):
        raise ValueError("Gaussian KL requires positive standard deviations")
    return (
        np.log(target_sigma / source_sigma)
        + (source_sigma**2 + (source_mu - target_mu) ** 2) / (2.0 * target_sigma**2)
        - 0.5
    )


def constrained_estimates(
    counts: Sequence[int],
    sums: Sequence[float],
    sums_sq: Sequence[float],
    *,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
) -> dict[str, np.ndarray]:
    n = np.asarray(counts, dtype=float)
    s1 = np.asarray(sums, dtype=float)
    s2 = np.asarray(sums_sq, dtype=float)
    if np.any(n <= 0.0):
        raise ValueError("all arms must be observed before estimating unknown variances")
    mu_unconstrained = s1 / n
    raw_variance = np.maximum(s2 / n - mu_unconstrained**2, 0.0)
    sigma_unconstrained = np.sqrt(raw_variance)
    model = GaussianModelBox(
        float(mu_bounds[0]),
        float(mu_bounds[1]),
        float(sigma_bounds[0]),
        float(sigma_bounds[1]),
    )
    mu, sigma = constrained_gaussian_point_estimate(n, s1, s2, model)
    return {
        "mu_unconstrained": mu_unconstrained,
        "sigma_unconstrained": sigma_unconstrained,
        "mu": mu,
        "sigma": sigma,
        "mu_boundary_hit": mu != mu_unconstrained,
        "sigma_boundary_hit": sigma != sigma_unconstrained,
        "mu_lower_boundary_hit": mu == float(mu_bounds[0]),
        "mu_upper_boundary_hit": mu == float(mu_bounds[1]),
        "sigma_lower_boundary_hit": sigma == float(sigma_bounds[0]),
        "sigma_upper_boundary_hit": sigma == float(sigma_bounds[1]),
    }


def offline_round_metrics(
    counts: Sequence[int],
    sums: Sequence[float],
    sums_sq: Sequence[float],
    mu_true: Sequence[float],
    sigma_true: Sequence[float],
    *,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    n_gh: int,
) -> dict[str, Any]:
    estimates = constrained_estimates(
        counts,
        sums,
        sums_sq,
        mu_bounds=mu_bounds,
        sigma_bounds=sigma_bounds,
    )
    pwin = winner_probabilities(estimates["mu"], estimates["sigma"], n_gh=int(n_gh))
    forward = gaussian_kl(estimates["mu"], estimates["sigma"], mu_true, sigma_true)
    reverse = gaussian_kl(mu_true, sigma_true, estimates["mu"], estimates["sigma"])
    return {
        **estimates,
        "pwin": pwin,
        "winner": int(np.argmax(pwin)),
        "top_two_gap": float(np.sort(pwin)[-1] - np.sort(pwin)[-2]),
        "kl_hat_to_true": forward,
        "kl_true_to_hat": reverse,
    }


def _gap(
    mu: np.ndarray,
    sigma: np.ndarray,
    leader: int,
    challenger: int,
    n_gh: int,
) -> float:
    pwin = winner_probabilities(mu, sigma, n_gh=int(n_gh))
    return float(pwin[int(leader)] - pwin[int(challenger)])


def _bounded_gap_derivatives(
    point: np.ndarray,
    index: int,
    step: float,
    bounds: tuple[float, float],
    evaluate_pwin: Callable[[np.ndarray], np.ndarray],
    leader: int,
    challengers: Sequence[int],
    center_pwin: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    low, high = map(float, bounds)
    x = float(point[index])
    h = min(float(step), max(high - low, np.finfo(float).eps) / 4.0)
    if x - h >= low and x + h <= high:
        plus = point.copy()
        minus = point.copy()
        plus[index] = x + h
        minus[index] = x - h
        p_plus = evaluate_pwin(plus)
        p_minus = evaluate_pwin(minus)
        values = np.asarray(
            [
                (
                    (p_plus[leader] - p_plus[challenger])
                    - (p_minus[leader] - p_minus[challenger])
                )
                / (2.0 * h)
                for challenger in challengers
            ],
            dtype=float,
        )
        stencil = "central_second_order"
        actual = h
    elif x + 2.0 * h <= high:
        p1 = point.copy()
        p2 = point.copy()
        p1[index] = x + h
        p2[index] = x + 2.0 * h
        p1_value = evaluate_pwin(p1)
        p2_value = evaluate_pwin(p2)
        values = np.asarray(
            [
                (
                    -3.0 * (center_pwin[leader] - center_pwin[challenger])
                    + 4.0 * (p1_value[leader] - p1_value[challenger])
                    - (p2_value[leader] - p2_value[challenger])
                )
                / (2.0 * h)
                for challenger in challengers
            ],
            dtype=float,
        )
        stencil = "forward_second_order"
        actual = h
    elif x - 2.0 * h >= low:
        p1 = point.copy()
        p2 = point.copy()
        p1[index] = x - h
        p2[index] = x - 2.0 * h
        p1_value = evaluate_pwin(p1)
        p2_value = evaluate_pwin(p2)
        values = np.asarray(
            [
                (
                    3.0 * (center_pwin[leader] - center_pwin[challenger])
                    - 4.0 * (p1_value[leader] - p1_value[challenger])
                    + (p2_value[leader] - p2_value[challenger])
                )
                / (2.0 * h)
                for challenger in challengers
            ],
            dtype=float,
        )
        stencil = "backward_second_order"
        actual = h
    else:
        raise ValueError("compact interval is too narrow for a second-order finite difference")
    return values, {
        "coordinate": int(index),
        "step": float(actual),
        "stencil": stencil,
        "boundary_flag": stencil != "central_second_order",
    }


def local_fisher_geometry(
    mu: Sequence[float],
    sigma: Sequence[float],
    *,
    n_gh: int,
    rel_step: float,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    variant: str = "full",
) -> dict[str, Any]:
    mu_array = np.asarray(mu, dtype=float)
    sigma_array = np.asarray(sigma, dtype=float)
    pwin = winner_probabilities(mu_array, sigma_array, n_gh=int(n_gh))
    leader = int(np.argmax(pwin))
    challengers = tuple(arm for arm in range(len(mu_array)) if arm != leader)
    gaps = np.asarray([pwin[leader] - pwin[c] for c in challengers], dtype=float)
    grad_mu = np.zeros((len(mu_array), len(challengers)), dtype=float)
    grad_sigma = np.zeros_like(grad_mu)
    mu_diagnostics: list[dict[str, Any]] = []
    sigma_diagnostics: list[dict[str, Any]] = []
    for arm in range(len(mu_array)):
        mu_step = float(rel_step) * max(
            1.0, abs(float(mu_array[arm])), float(sigma_array[arm])
        )
        derivatives, info = _bounded_gap_derivatives(
            mu_array,
            arm,
            mu_step,
            mu_bounds,
            lambda candidate: winner_probabilities(
                candidate, sigma_array, n_gh=int(n_gh)
            ),
            leader,
            challengers,
            pwin,
        )
        grad_mu[arm, :] = derivatives
        mu_diagnostics.append(info)
        sigma_step = float(rel_step) * max(0.1, float(sigma_array[arm]))
        derivatives, info = _bounded_gap_derivatives(
            sigma_array,
            arm,
            sigma_step,
            sigma_bounds,
            lambda candidate: winner_probabilities(
                mu_array, candidate, n_gh=int(n_gh)
            ),
            leader,
            challengers,
            pwin,
        )
        grad_sigma[arm, :] = derivatives
        sigma_diagnostics.append(info)
    diagnostics: list[dict[str, Any]] = []
    # Preserve the registered challenger-major diagnostic ordering.
    for challenger in challengers:
        for arm in range(len(mu_array)):
            diagnostics.append(
                {
                    **mu_diagnostics[arm],
                    "parameter": "mu",
                    "challenger": int(challenger),
                }
            )
            diagnostics.append(
                {
                    **sigma_diagnostics[arm],
                    "parameter": "sigma",
                    "challenger": int(challenger),
                }
            )
    q = sigma_array[:, None] ** 2 * grad_mu**2 + 0.5 * sigma_array[:, None] ** 2 * grad_sigma**2
    if variant == "pair":
        restricted = np.zeros_like(q)
        for column, challenger in enumerate(challengers):
            restricted[leader, column] = q[leader, column]
            restricted[challenger, column] = q[challenger, column]
        q = restricted
    elif variant != "full":
        raise ValueError("variant must be full or pair")
    return {
        "pwin": pwin,
        "leader": leader,
        "challengers": challengers,
        "gaps": gaps,
        "q": q,
        "grad_mu": grad_mu,
        "grad_sigma": grad_sigma,
        "finite_difference_diagnostics": diagnostics,
        "variant": variant,
    }


def plugin_target(
    algorithm: str,
    mu_hat: Sequence[float],
    sigma_hat: Sequence[float],
    *,
    n_gh: int,
    rel_step: float,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    min_weight: float = 0.0,
) -> dict[str, Any]:
    variant_by_algorithm = {
        "fl_tas_p_ours_operator": "full",
        "pairwise_operator": "pair",
    }
    if algorithm not in variant_by_algorithm:
        raise ValueError(f"algorithm {algorithm} has no plug-in target")
    geometry = local_fisher_geometry(
        mu_hat,
        sigma_hat,
        n_gh=int(n_gh),
        rel_step=float(rel_step),
        mu_bounds=mu_bounds,
        sigma_bounds=sigma_bounds,
        variant=variant_by_algorithm[algorithm],
    )
    optimized = optimize_local_allocation(
        geometry["gaps"], geometry["q"], min_weight=float(min_weight), random_fallback_points=0
    )
    raw = np.maximum(np.asarray(optimized["w"], dtype=float), 0.0)
    raw /= float(math.fsum(raw.tolist()))
    return {
        "w_raw": raw,
        "rate": float(optimized["rate"]),
        "success": bool(optimized["success"]),
        "message": str(optimized["message"]),
        "geometry_id": f"unknown_sigma_wp_local_fisher_{variant_by_algorithm[algorithm]}_v1",
        "leader": int(geometry["leader"]),
        "pwin": geometry["pwin"],
        "active_constraints": [int(x) for x in geometry["challengers"]],
        "finite_difference_diagnostics": geometry["finite_difference_diagnostics"],
        "min_weight": float(min_weight),
        "forced_mass": 0.0,
    }


@dataclass
class CumulativeCTracking:
    n_arms: int

    def __post_init__(self) -> None:
        self.cumulative_target = np.zeros(int(self.n_arms), dtype=float)
        self.last_projected_target = np.ones(int(self.n_arms), dtype=float) / int(self.n_arms)
        self.last_epsilon = math.nan
        self.steps = 0

    def choose(
        self,
        adaptive_counts: Sequence[int],
        raw_target: Sequence[float],
        *,
        global_t: int,
    ) -> tuple[int, np.ndarray, np.ndarray, float]:
        projected, epsilon = project_with_vanishing_floor(raw_target, int(global_t))
        self.cumulative_target += projected
        self.last_projected_target = projected
        self.last_epsilon = float(epsilon)
        self.steps += 1
        deficit = self.cumulative_target - np.asarray(adaptive_counts, dtype=float)
        return int(np.argmax(deficit)), deficit, projected, float(epsilon)

    def state_dict(self) -> dict[str, Any]:
        return {
            "cumulative_target": self.cumulative_target.tolist(),
            "last_projected_target": self.last_projected_target.tolist(),
            "last_epsilon": self.last_epsilon,
            "steps": self.steps,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.cumulative_target = np.asarray(state["cumulative_target"], dtype=float)
        self.last_projected_target = np.asarray(state["last_projected_target"], dtype=float)
        self.last_epsilon = float(state["last_epsilon"])
        self.steps = int(state["steps"])


def _full_alternative_projection(
    weights: np.ndarray,
    mu_center: np.ndarray,
    sigma_center: np.ndarray,
    leader: int,
    challenger: int,
    *,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    n_gh: int,
) -> dict[str, Any]:
    k = len(mu_center)
    low_mu, high_mu = map(float, mu_bounds)
    low_sigma, high_sigma = map(float, sigma_bounds)

    def unpack(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(vector[:k], dtype=float), np.exp(np.asarray(vector[k:], dtype=float))

    def objective(vector: np.ndarray) -> float:
        candidate_mu, candidate_sigma = unpack(vector)
        return float(np.dot(weights, gaussian_kl(mu_center, sigma_center, candidate_mu, candidate_sigma)))

    def constraint(vector: np.ndarray) -> float:
        candidate_mu, candidate_sigma = unpack(vector)
        pwin = winner_probabilities(candidate_mu, candidate_sigma, n_gh=int(n_gh))
        return float(pwin[challenger] - pwin[leader])

    center = np.concatenate([np.clip(mu_center, low_mu, high_mu), np.log(np.clip(sigma_center, low_sigma, high_sigma))])
    extreme_mu = np.full(k, low_mu, dtype=float)
    extreme_mu[challenger] = high_mu
    extreme_sigma = np.clip(sigma_center.copy(), low_sigma, high_sigma)
    starts = [center, np.concatenate([extreme_mu, np.log(extreme_sigma)])]
    bounds = [(low_mu, high_mu)] * k + [(math.log(low_sigma), math.log(high_sigma))] * k
    candidates: list[tuple[float, np.ndarray, float, bool, str]] = []
    for start in starts:
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": constraint}],
            options={"maxiter": 400, "ftol": 1e-12, "disp": False},
        )
        vector = np.asarray(result.x if result.x is not None else start, dtype=float)
        gap = constraint(vector)
        if gap >= -1e-9:
            candidates.append((objective(vector), vector, gap, bool(result.success), str(result.message)))
    if not candidates:
        fallback = starts[-1]
        if constraint(fallback) < 0.0:
            raise RuntimeError("compact alternative set has no numerical challenger point")
        candidates.append((objective(fallback), fallback, constraint(fallback), False, "extreme_fallback"))
    selected = min(candidates, key=lambda item: (item[0], tuple(float(x) for x in item[1])))
    alt_mu, alt_sigma = unpack(selected[1])
    return {
        "challenger": int(challenger),
        "objective_upper": float(max(0.0, selected[0])),
        "mu_alt": alt_mu,
        "sigma_alt": alt_sigma,
        "kl_vector": gaussian_kl(mu_center, sigma_center, alt_mu, alt_sigma),
        "constraint_value": float(selected[2]),
        "solver_success": bool(selected[3]),
        "message": selected[4],
    }


def numerical_full_glr(
    weights_or_counts: Sequence[float],
    mu_center: Sequence[float],
    sigma_center: Sequence[float],
    *,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    n_gh: int,
) -> dict[str, Any]:
    weights = np.asarray(weights_or_counts, dtype=float)
    mu = np.asarray(mu_center, dtype=float)
    sigma = np.asarray(sigma_center, dtype=float)
    pwin = winner_probabilities(mu, sigma, n_gh=int(n_gh))
    leader = int(np.argmax(pwin))
    projections = [
        _full_alternative_projection(
            weights,
            mu,
            sigma,
            leader,
            challenger,
            mu_bounds=mu_bounds,
            sigma_bounds=sigma_bounds,
            n_gh=int(n_gh),
        )
        for challenger in range(len(mu))
        if challenger != leader
    ]
    active = min(projections, key=lambda item: (item["objective_upper"], item["challenger"]))
    return {
        "z_upper_numeric": float(active["objective_upper"]),
        "leader": leader,
        "pwin": pwin,
        "active_challenger": int(active["challenger"]),
        "projections": projections,
        "formula_id": "full_unknown_gaussian_wp_glr_numeric_primal_v1",
    }
