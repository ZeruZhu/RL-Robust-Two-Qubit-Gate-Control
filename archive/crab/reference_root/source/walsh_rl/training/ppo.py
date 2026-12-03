"""Backward-compatible PPO wrapper.

New code should use :mod:`walsh_reproduction.walsh_rl.training.sb3`.
"""

from __future__ import annotations

from .sb3 import train_sb3


def train_ppo(config: dict, output_dir: str):
    ppo_config = {"algorithm": "ppo", **config.get("ppo", {})}
    return train_sb3({**config, "training": ppo_config}, output_dir)

