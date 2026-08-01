"""Uniform-placement negative control: is an observed alignment nearer its targets than chance?"""
from __future__ import annotations

import numpy as np


def uniform_placement_null(candidate_positions, targets) -> np.ndarray:
    """For each candidate placement, the distance to the nearest target (the null of 'nearest-target
    distance under uniform placement over the candidate grid')."""
    c = np.asarray(candidate_positions, dtype=float)
    t = np.asarray(targets, dtype=float)
    return np.min(np.abs(c[:, None] - t[None, :]), axis=1)


def alignment_vs_null(observed_positions, candidate_positions, targets, within: float | None = None) -> dict:
    """Are observed positions nearer their nearest target than uniform placement would be?"""
    obs = uniform_placement_null(observed_positions, targets)
    null = uniform_placement_null(candidate_positions, targets)
    out = {
        "obs_median": float(np.median(obs)),
        "null_median": float(np.median(null)),
        "closer_than_chance": bool(np.median(obs) < np.median(null)),
    }
    if within is not None:
        out["obs_within"] = float(np.mean(obs <= within))
        out["null_within"] = float(np.mean(null <= within))
    return out
