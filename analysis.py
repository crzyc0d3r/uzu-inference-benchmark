"""Small analytical illustrations; these functions perform no model inference."""

import math
from collections.abc import Sequence


def expected_accepted_prefix(probabilities: Sequence[float]) -> float:
    """E[K] = sum(P(first k proposals all accepted)) under independent acceptance."""
    prefix_probability = 1.0
    expectation = 0.0
    for probability in probabilities:
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("acceptance probabilities must be between zero and one")
        prefix_probability *= probability
        expectation += prefix_probability
    return expectation


def verify_paths(target: Sequence[str], candidates: Sequence[Sequence[str]]) -> dict:
    """Use a known target sequence as an oracle to illustrate longest-prefix verification."""
    if not target:
        raise ValueError("target must contain at least one token")
    best: list[str] = []
    for candidate in candidates:
        accepted: list[str] = []
        for proposal, truth in zip(candidate, target):
            if proposal != truth:
                break
            accepted.append(proposal)
        if len(accepted) > len(best):
            best = accepted
    fallback = target[len(best)] if len(best) < len(target) else None
    return {
        "accepted_draft_tokens": best,
        "target_fallback_token": fallback,
        "committed_tokens": best + ([] if fallback is None else [fallback]),
    }


def analytical_demo() -> dict:
    positions = 16
    return {
        "mode": "offline_analytical_demo",
        "hardware_measurements": False,
        "meaning": "Independent acceptance arithmetic and oracle prefix verification; no model is executed.",
        "proposal_positions": positions,
        "assumptions": [
            "Every position has the same independent acceptance probability in the expectation table.",
            "The path example uses hand-written token strings and a known target sequence.",
            "Expected accepted tokens are not tokens/second or a speedup estimate.",
        ],
        "expectations": [
            {"acceptance_probability": probability,
             "expected_accepted_draft_tokens": expected_accepted_prefix([probability] * positions),
             "probability_all_16_accepted": probability ** positions}
            for probability in (0.5, 0.8, 0.95)
        ],
        "path_verification": verify_paths(
            ["the", "cat", "sat", "on", "the", "mat"],
            [["the", "dog", "ran"], ["the", "cat", "sat", "under"], ["a", "cat"]],
        ),
    }
