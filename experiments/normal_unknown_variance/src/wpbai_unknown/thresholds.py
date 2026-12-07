from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .vendor.theory_aligned import (
    GaussianModelBox,
    NIGPrior,
    ValidatedGaussianStatistics,
    validated_joint_nig_threshold,
)


FORMULA_ID = "joint_unknown_variance_normal_nig_mixture_regret_arb_v1"


def _priors(config: dict[str, Any]) -> tuple[NIGPrior, ...]:
    return tuple(
        NIGPrior(
            mean=float(mean),
            kappa=float(config["prior_kappa"]),
            alpha=float(config["prior_alpha"]),
            beta=float(beta),
        )
        for mean in config["prior_means"]
        for beta in config["prior_beta_grid"]
    )


def proposed_threshold(
    delta: float,
    samples: Sequence[Sequence[float]],
    mu_hat: Sequence[float],
    sigma_hat: Sequence[float],
    *,
    mu_bounds: tuple[float, float],
    sigma_bounds: tuple[float, float],
    threshold_config: dict[str, Any],
) -> dict[str, Any]:
    attempts: list[dict[str, Any]] = []
    priors = _priors(threshold_config)
    if len(priors) != 12:
        raise ValueError("the registered unknown-variance threshold requires 12 NIG components")
    model = GaussianModelBox(
        float(mu_bounds[0]),
        float(mu_bounds[1]),
        float(sigma_bounds[0]),
        float(sigma_bounds[1]),
    )
    for precision_bits in threshold_config["precision_bits_schedule"]:
        statistics = ValidatedGaussianStatistics(len(samples), precision_bits=int(precision_bits))
        try:
            for arm, values in enumerate(samples):
                for value in values:
                    statistics.update(arm, float(value))
            result = validated_joint_nig_threshold(
                float(delta),
                statistics,
                np.asarray(mu_hat, dtype=float),
                np.asarray(sigma_hat, dtype=float),
                model,
                priors,
                precision_bits=int(precision_bits),
            )
            attempt = {**result, "precision_bits": int(precision_bits)}
        except Exception as error:
            attempt = {
                "beta": math.inf,
                "certified": False,
                "status": f"failed:{type(error).__name__}:{error}",
                "precision_bits": int(precision_bits),
                "arm_regret_upper": [math.inf] * len(samples),
                "arm_kkt_defect_upper": [math.inf] * len(samples),
                "arm_status": ["failed"] * len(samples),
                "leading_log_delta_coefficient": 1.0,
            }
        attempts.append(attempt)
        if bool(attempt["certified"]) and math.isfinite(float(attempt["beta"])):
            return {
                "threshold": float(attempt["beta"]),
                "certified": True,
                "status": str(attempt["status"]),
                "formula_id": FORMULA_ID,
                "precision_bits": int(precision_bits),
                "precision_attempts": attempts,
                "leading_log_delta_coefficient": 1.0,
                "arm_regret_upper": attempt["arm_regret_upper"],
                "arm_kkt_defect_upper": attempt["arm_kkt_defect_upper"],
                "arm_status": attempt["arm_status"],
                "prior_components": [prior.to_dict() for prior in priors],
            }
    return {
        "threshold": math.inf,
        "certified": False,
        "status": "failed_closed_after_precision_schedule",
        "formula_id": FORMULA_ID,
        "precision_bits": int(threshold_config["precision_bits_schedule"][-1]),
        "precision_attempts": attempts,
        "leading_log_delta_coefficient": 1.0,
        "arm_regret_upper": [math.inf] * len(samples),
        "arm_kkt_defect_upper": [math.inf] * len(samples),
        "arm_status": ["failed_closed"] * len(samples),
        "prior_components": [prior.to_dict() for prior in priors],
    }
