# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

"""Check E1 task discovery and the configuration used by existing policies."""

import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest


@pytest.mark.parametrize("terrain", ["Flat", "Rough"])
def test_e1_wheel_configuration_matches_urdf(terrain):
    from isaaclab_tasks.utils import resolve_task_config

    from droidup_e1_wheel.tasks.locomotion import mdp

    task = f"RobotLab-Isaac-Velocity-{terrain}-E1-Wheel-v0"
    env, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
    env.validate()
    asset_path = Path(env.scene.robot.spawn.asset_path)
    assert asset_path.name == "E1_DOG_wheel_no_head.urdf"
    robot = ET.parse(asset_path).getroot()
    for mesh in robot.iter("mesh"):
        assert (asset_path.parent / mesh.attrib["filename"]).is_file()
    joints = {joint.get("name"): joint for joint in robot.findall("joint") if joint.get("type") != "fixed"}
    leg_names = env.actions.joint_pos.joint_names
    wheel_names = env.actions.joint_vel.joint_names
    assert len(leg_names) == 16 and len(wheel_names) == 4
    assert not set(leg_names) & set(wheel_names)
    assert set(leg_names + wheel_names) == set(joints)

    # Policies rely on all joint dimensions, with the wheel angles zeroed.
    for group in (env.observations.policy, env.observations.critic):
        assert group.joint_pos.func is mdp.joint_pos_rel_without_wheel
        assert group.joint_pos.params["wheel_asset_cfg"].joint_names == wheel_names
    for term in (env.observations.policy.joint_pos, env.observations.policy.joint_vel):
        assert term.params["asset_cfg"].joint_names == leg_names + wheel_names
        assert term.params["asset_cfg"].preserve_order
    assert env.rewards.joint_pos_limits.params["asset_cfg"].joint_names == leg_names
    assert env.actions.joint_pos.clip == {".*": (-100.0, 100.0)}
    assert env.actions.joint_vel.clip == {".*": (-100.0, 100.0)}
    assert env.actions.joint_pos.preserve_order
    assert env.actions.joint_vel.preserve_order
    for name in leg_names:
        scales = [value for pattern, value in env.actions.joint_pos.scale.items() if re.fullmatch(pattern, name)]
        assert scales == [0.125 if "_hip_" in name else 0.25]
    assert env.actions.joint_vel.scale == 5.0
    assert env.rewards.wheel_vel_penalty.weight == -0.10
    assert env.terminations.illegal_contact is None
    base = env.base_link_name
    assert base in {link.get("name") for link in robot.findall("link")}
    assert agent.experiment_name == f"e1_wheel_{terrain.lower()}"
    if terrain == "Flat":
        assert env.scene.terrain.terrain_type == "plane"
        assert env.scene.height_scanner is None
        assert env.rewards.base_height_l2 is None
        assert env.curriculum.terrain_levels is None
    else:
        assert env.scene.terrain.terrain_type == "generator"
        assert env.scene.height_scanner.prim_path.endswith(f"/Geometry/{base}")
        assert env.scene.height_scanner_base.prim_path.endswith(f"/Geometry/{base}")
        assert env.curriculum.terrain_levels is not None


def test_cli_discovers_e1_wheel_tasks_without_manual_import():
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab", "list_envs", "--keyword", "RobotLab-Isaac-Velocity"],
        capture_output=True,
        text=True,
        check=True,
    )
    for terrain in ("Flat", "Rough"):
        assert f"RobotLab-Isaac-Velocity-{terrain}-E1-Wheel-v0" in result.stdout
        assert f"RobotLab-Isaac-Velocity-{terrain}-e1-wheeled" in result.stdout


@pytest.mark.parametrize("terrain", ["Flat", "Rough"])
def test_e1_wheel_cusrl_config_resolves(terrain):
    pytest.importorskip("cusrl")
    from isaaclab_tasks.utils import resolve_task_config

    import droidup_e1_wheel.tasks.locomotion  # noqa: F401

    env, agent = resolve_task_config(
        f"RobotLab-Isaac-Velocity-{terrain}-E1-Wheel-v0", "cusrl_cfg_entry_point", overrides=[]
    )
    env.validate()
    assert agent.experiment_name == f"e1_wheel_{terrain.lower()}"


def test_e1_wheels_are_continuous_in_urdf():
    from droidup_e1_wheel.assets.e1_wheel import E1_WHEEL_CFG

    robot = ET.parse(E1_WHEEL_CFG.spawn.asset_path).getroot()
    wheels = [joint for joint in robot.findall("joint") if joint.get("name", "").endswith("_wheel_joint")]
    assert len(wheels) == 4
    assert all(joint.get("type") == "continuous" for joint in wheels)
