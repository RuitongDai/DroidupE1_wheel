"""Run RSL-RL with NaN diagnostics and optional --urdf-action-limits."""

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch


def nonfinite_rows(value):
    tensor = value if isinstance(value, torch.Tensor) else value.torch
    return ~torch.isfinite(tensor.reshape(tensor.shape[0], -1)).all(dim=1)


def state_masks(env):
    data = env.scene["robot"].data
    fields = ("root_pos_w", "root_quat_w", "root_lin_vel_w", "root_ang_vel_w", "joint_pos", "joint_vel")
    return {name: nonfinite_rows(getattr(data, name)) for name in fields}


def observation_masks(env, observations):
    manager = env.observation_manager
    masks = {}
    for group_name, observations_group in observations.items():
        names = manager.active_terms[group_name]
        shapes = manager.group_obs_term_dim[group_name]
        if observations_group.ndim == 2 and all(len(shape) == 1 for shape in shapes):
            terms = observations_group.split([shape[0] for shape in shapes], dim=1)
            for name, term in zip(names, terms, strict=True):
                masks[f"{group_name}.{name}"] = nonfinite_rows(term)
        else:
            masks[group_name] = nonfinite_rows(observations_group)
    return masks


def apply_urdf_action_limits(cfg):
    urdf = Path(cfg.scene.robot.spawn.asset_path)
    joints = {joint.attrib["name"]: joint for joint in ET.parse(urdf).getroot().findall("joint")}

    position_limits = {}
    for name in cfg.actions.joint_pos.joint_names:
        joint = joints[name]
        limit = joint.find("limit")
        if joint.attrib["type"] != "revolute" or limit is None:
            raise ValueError(f"Expected a bounded revolute joint in {urdf}: {name}")
        lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
        if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
            raise ValueError(f"Invalid URDF position limits for {name}: {(lower, upper)}")
        position_limits[name] = (lower, upper)

    velocity_limits = {}
    for name in cfg.actions.joint_vel.joint_names:
        joint = joints[name]
        limit = joint.find("limit")
        if joint.attrib["type"] != "continuous" or limit is None:
            raise ValueError(f"Expected a continuous wheel joint in {urdf}: {name}")
        velocity = float(limit.attrib["velocity"])
        if not math.isfinite(velocity) or velocity <= 0:
            raise ValueError(f"Invalid URDF velocity limit for {name}: {velocity}")
        velocity_limits[name] = (-velocity, velocity)

    cfg.actions.joint_pos.clip = position_limits
    cfg.actions.joint_vel.clip = velocity_limits


def joint_targets(env, env_id):
    targets = {}
    for name in ("joint_pos", "joint_vel"):
        action = env.action_manager.get_term(name)
        joint_names = action.IO_descriptor.joint_names
        values = action.processed_actions[env_id].tolist()
        targets[name] = {
            joint: value if math.isfinite(value) else None for joint, value in zip(joint_names, values, strict=True)
        }
    return targets


def write_report(env, before_reset, observations, rewards, dones):
    observations_bad = observation_masks(env, observations)
    outputs_bad = observations_bad | {"reward": nonfinite_rows(rewards), "done": nonfinite_rows(dones)}
    affected = torch.stack(tuple(outputs_bad.values())).any(dim=0).nonzero(as_tuple=True)[0]
    after_step = state_masks(env)
    report = {
        "environment_step": env.common_step_counter,
        "nonfinite_output_env_count": affected.numel(),
        "environments": [],
    }
    for env_id in affected[:16].tolist():
        report["environments"].append({
            "env_id": env_id,
            "reset_this_step": bool(env.reset_buf[env_id]),
            "episode_step": int(env.episode_length_buf[env_id]),
            "nonfinite_outputs": [name for name, mask in outputs_bad.items() if bool(mask[env_id])],
            "nonfinite_before_reset": [name for name, mask in before_reset.items() if bool(mask[env_id])],
            "nonfinite_robot_state_after_step": [name for name, mask in after_step.items() if bool(mask[env_id])],
            "joint_targets": joint_targets(env, env_id),
        })
    text = json.dumps(report, indent=2)
    print(text, file=sys.stderr, flush=True)
    if env.cfg.log_dir is not None:
        path = Path(env.cfg.log_dir) / "nan_diagnostics.json"
        path.write_text(text + "\n", encoding="utf-8")
        print(f"NaN diagnostics saved to {path}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--urdf-action-limits", action="store_true")
    options, training_args = parser.parse_known_args()

    from isaaclab.cli import train
    from isaaclab.managers import TerminationManager
    from isaaclab_rl.entrypoints.backends import train_rsl_rl
    from rsl_rl.runners import on_policy_runner

    original_learn = on_policy_runner.OnPolicyRunner.learn
    original_termination_compute = TerminationManager.compute
    original_check_nan = on_policy_runner.check_nan
    original_resolve_task_config = train_rsl_rl.resolve_task_config

    def resolve_with_action_limits(*args, **kwargs):
        env_cfg, agent_cfg = original_resolve_task_config(*args, **kwargs)
        apply_urdf_action_limits(env_cfg)
        return env_cfg, agent_cfg

    def learn_with_diagnostics(runner, *args, **kwargs):
        env = runner.env.unwrapped
        before_reset = {}

        def capture_before_reset(manager):
            if manager is env.termination_manager:
                before_reset.update(state_masks(env))
                before_reset["action_input"] = nonfinite_rows(env.action_manager.action)
            return original_termination_compute(manager)

        def check_and_report(observations, rewards, dones):
            try:
                original_check_nan(observations, rewards, dones)
            except ValueError:
                try:
                    write_report(env, before_reset, observations, rewards, dones)
                except Exception as error:
                    print(f"Could not write NaN diagnostics: {error}", file=sys.stderr, flush=True)
                raise

        with (
            patch.object(TerminationManager, "compute", capture_before_reset),
            patch.object(on_policy_runner, "check_nan", check_and_report),
        ):
            return original_learn(runner, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(on_policy_runner.OnPolicyRunner, "learn", learn_with_diagnostics))
        if options.urdf_action_limits:
            stack.enter_context(patch.object(train_rsl_rl, "resolve_task_config", resolve_with_action_limits))
        train(training_args)


if __name__ == "__main__":
    main()
