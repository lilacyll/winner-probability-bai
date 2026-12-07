"""Shared lifecycle invariants; these checks do not certify numerical bounds."""
from __future__ import annotations

FIRST_PASSAGE_SCOPE = "implemented_corrected_boundary_procedure"


def uncapped_record_errors(summary: dict) -> list[str]:
    """Reject cap artifacts; pausing does not create a stopping event."""
    errors = []
    if summary.get("censored", False) is not False:
        errors.append("uncapped trials cannot be censored at an observation limit")
    if summary.get("observation_cap") is not None or summary.get("censoring_reason") is not None:
        errors.append("uncapped trials have no observation cap or censoring reason")
    if summary.get("status") == "censored_observation_cap":
        errors.append("legacy capped outcome is not a valid uncapped result")
    return errors


def first_passage_claim_errors(summary: dict, stopping: dict) -> list[str]:
    active = (stopping.get("check_schedule_mode") == "every_round_rho10_certified_v1"
              and summary.get("algorithm") == "tas_p_ours")
    expected = active and summary.get("stopped") is True and not summary.get("censored", False)
    errors = []
    if summary.get("global_exact_first_passage_claimed") is not expected:
        errors.append("first-passage flag must match successful active rho10 completion")
    if active:
        if (stopping.get("global_exact_first_passage_claimed") is not True
                or stopping.get("exactness_condition") != "all_prior_rounds_certified"
                or stopping.get("first_passage_scope") != FIRST_PASSAGE_SCOPE):
            errors.append("rho10 configuration lacks the conditional implemented-procedure scope")
        if expected and (summary.get("evaluation_mode") != "online_sequential_certified"
                         or summary.get("first_passage_scope") != FIRST_PASSAGE_SCOPE):
            errors.append("successful rho10 first passage must identify the implemented online procedure")
    return errors
