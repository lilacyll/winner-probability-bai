from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .vendor.theory_aligned import (
    KnownVarianceNormalPrior,
    ValidatedGaussianStatistics,
    validated_joint_known_variance_threshold,
)


CHERNOFF_FORMULA_ID = "chernoff_polynomial_alpha1p1_c1_kminus1_tplus1_v1"
PROPOSED_FORMULA_ID = "joint_known_variance_normal_mixture_regret_arb_v1"


def chernoff_threshold(t: int, delta: float, k: int) -> dict[str, Any]:
    components = {
        "log_one_over_delta": math.log(1.0 / float(delta)),
        "log_k_minus_one": math.log(float(k - 1)),
        "alpha_log_t_plus_one": 1.1 * math.log(float(int(t) + 1)),
        "log_c": 0.0,
    }
    return {
        "threshold": float(math.fsum(components.values())),
        "certified": False,
        "status": "configured_chernoff_kaufmann_style_boundary",
        "formula_id": CHERNOFF_FORMULA_ID,
        "components": components,
    }


def proposed_threshold(
    delta: float,
    sample_lists: Sequence[Sequence[float]],
    mu_point: Sequence[float],
    sigma_known: Sequence[float],
    *,
    mu_bounds: tuple[float, float],
    precision_schedule: Sequence[int] = (192, 256, 384),
    prior_means: Sequence[float] = (-1.0, 0.0, 1.0),
    prior_kappas: Sequence[float] = (0.01, 0.10),
) -> dict[str, Any]:
    priors = tuple(
        KnownVarianceNormalPrior(float(mean), float(kappa))
        for mean in prior_means
        for kappa in prior_kappas
    )
    attempts: list[dict[str, Any]] = []
    for bits in precision_schedule:
        statistics = ValidatedGaussianStatistics(len(sample_lists), precision_bits=int(bits))
        for arm, observations in enumerate(sample_lists):
            for observation in observations:
                statistics.update(int(arm), float(observation))
        result = validated_joint_known_variance_threshold(
            float(delta),
            statistics,
            np.asarray(mu_point, dtype=float),
            np.asarray(sigma_known, dtype=float),
            tuple(map(float, mu_bounds)),
            priors,
            precision_bits=int(bits),
        )
        attempts.append(
            {
                "precision_bits": int(bits),
                "certified": bool(result["certified"]),
                "status": str(result["status"]),
            }
        )
        if bool(result["certified"]) and math.isfinite(float(result["beta"])):
            return {
                "threshold": float(result["beta"]),
                "certified": True,
                "status": str(result["status"]),
                "formula_id": PROPOSED_FORMULA_ID,
                "precision_bits": int(bits),
                "precision_attempts": attempts,
                "leading_log_delta_coefficient": float(
                    result["leading_log_delta_coefficient"]
                ),
                "arm_regret_upper": result["arm_regret_upper"],
                "arm_kkt_defect_upper": result["arm_kkt_defect_upper"],
                "arm_status": result["arm_status"],
                "prior_components": [prior.to_dict() for prior in priors],
            }
    return {
        "threshold": math.inf,
        "certified": False,
        "status": "failed_closed_after_precision_schedule",
        "formula_id": PROPOSED_FORMULA_ID,
        "precision_bits": int(precision_schedule[-1]),
        "precision_attempts": attempts,
        "leading_log_delta_coefficient": 1.0,
        "arm_regret_upper": [math.inf] * len(sample_lists),
        "arm_kkt_defect_upper": [math.inf] * len(sample_lists),
        "arm_status": ["failed_closed"] * len(sample_lists),
        "prior_components": [prior.to_dict() for prior in priors],
    }
