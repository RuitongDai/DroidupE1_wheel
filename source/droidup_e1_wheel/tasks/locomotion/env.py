# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from copy import copy
from functools import wraps

import torch

from isaaclab.envs import ManagerBasedRLEnv


def _mask_nan_termination_reward(func):
    @wraps(func)
    def reward(env, **params):
        value = func(env, **params)
        return torch.where(env.termination_manager.get_term("nan"), 0.0, value)

    return reward


class E1WheelEnv(ManagerBasedRLEnv):
    """Recover individual worlds with nonfinite robot state during an episode."""

    def load_managers(self):
        super().load_managers()
        if "nan" in self.termination_manager.active_terms:
            for name in self.reward_manager.active_terms:
                # Keep the original config and any stateful term's reset hook intact.
                term_cfg = copy(self.reward_manager.get_term_cfg(name))
                term_cfg.func = _mask_nan_termination_reward(term_cfg.func)
                self.reward_manager.set_term_cfg(name, term_cfg)

    def step(self, action):
        obs, reward, terminated, truncated, extras = super().step(action)
        if "nan" in self.termination_manager.active_terms:
            # A physics failure takes precedence over a simultaneous timeout for bootstrapping.
            truncated = truncated & ~self.termination_manager.get_term("nan")
        return obs, reward, terminated, truncated, extras
