# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def nan_detection(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Flag environments with NaN or Inf in the robot's root or joint state."""
    robot = env.scene["robot"].data
    state = (robot.root_link_pose_w, robot.root_com_vel_w, robot.joint_pos, robot.joint_vel)
    state_tensor = torch.cat([value if isinstance(value, torch.Tensor) else value.torch for value in state], dim=1)
    return ~torch.isfinite(state_tensor).all(dim=1)
