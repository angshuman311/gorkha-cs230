"""Simple survey plans used as baselines."""

import numpy as np

from env import BUDGET, Campaign

PLANNERS = ["Kriging + Random", "Kriging + Min total variance", "Kriging + Max variance", "Kriging + Nearby clusters"]


def pick(rng, candidates: np.ndarray, score: np.ndarray) -> int:
    """The candidate with the lowest score. A tie is broken at random with the seeded generator."""
    best = score.min()
    tied = candidates[np.isclose(score, best, rtol=1e-9, atol=1e-12)]
    return int(tied[0]) if len(tied) == 1 else int(rng.choice(tied))




