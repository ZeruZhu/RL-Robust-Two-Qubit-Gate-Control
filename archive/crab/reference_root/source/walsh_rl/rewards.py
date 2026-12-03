"""Reward functions."""

from __future__ import annotations

import numpy as np


def log_infidelity_reward(fidelity: float, eps: float = 1e-12) -> float:
    clipped = min(max(float(fidelity), 0.0), 1.0)
    return float(-np.log10(max(eps, 1.0 - clipped)))


def old_progress_reward(fidelity: float, previous_fidelity: float, eps: float = 1e-12) -> float:
    current = min(max(float(fidelity), 0.0), 1.0)
    previous = min(max(float(previous_fidelity), 0.0), 1.0)
    current_infidelity = max(eps, 1.0 - current)
    previous_infidelity = max(eps, 1.0 - previous)
    return float(
        (-3.0 * np.log10(current_infidelity) + np.log10(previous_infidelity))
        + (3.0 * current - previous)
    )
