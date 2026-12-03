"""Small compatibility layer for optional Gymnasium support."""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - exercised only when gymnasium is installed.
    import gymnasium as gym
except ImportError:  # pragma: no cover - simple fallback tested through envs.
    gym = None


class Box:
    """Minimal subset of gymnasium.spaces.Box used by smoke tests."""

    def __init__(self, low, high, shape=None, dtype=np.float64):
        self.dtype = dtype
        if shape is None:
            low_arr = np.asarray(low, dtype=dtype)
            high_arr = np.asarray(high, dtype=dtype)
            shape = low_arr.shape
        self.shape = tuple(shape)
        self.low = np.broadcast_to(np.asarray(low, dtype=dtype), self.shape).copy()
        self.high = np.broadcast_to(np.asarray(high, dtype=dtype), self.shape).copy()

    def sample(self):
        return np.random.uniform(self.low, self.high).astype(self.dtype)

    def contains(self, x):
        x = np.asarray(x)
        return x.shape == self.shape and np.all(x >= self.low) and np.all(x <= self.high)


class Env:
    """Fallback base class matching the small API surface we need."""

    observation_space: Box
    action_space: Box

    def reset(self, *, seed=None, options=None):  # pragma: no cover - abstract.
        raise NotImplementedError

    def step(self, action):  # pragma: no cover - abstract.
        raise NotImplementedError


if gym is not None:  # pragma: no cover - depends on optional dependency.
    EnvBase = gym.Env
    spaces = gym.spaces
else:
    EnvBase = Env

    class _Spaces:
        Box = Box

    spaces = _Spaces()

