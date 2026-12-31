from pathlib import Path
from types import SimpleNamespace

import numpy as np

from sim2real.rl_policy.inference import build_inference_module
from sim2real.rl_policy.inference.c_tracker_module import HeuristicHumanoidCModule
from sim2real.rl_policy.observations import Observation
from sim2real.rl_policy.observations.heuristic_humanoid import (
    base_ang_vel,
    command_window,
    joint_pos_rel,
    joint_vel,
    prev_action,
    projected_gravity,
)


def test_heuristic_humanoid_observations_registered_and_shapes():
    assert Observation.resolve("heuristic_humanoid.joint_pos_rel") is joint_pos_rel
    assert Observation.resolve("heuristic_humanoid.joint_vel") is joint_vel
    assert Observation.resolve("heuristic_humanoid.base_ang_vel") is base_ang_vel
    assert Observation.resolve("heuristic_humanoid.projected_gravity") is projected_gravity
    assert Observation.resolve("heuristic_humanoid.prev_action") is prev_action
    assert Observation.resolve("heuristic_humanoid.command_window") is command_window

    joint_names = [f"j{i}" for i in range(29)]
    # Reverse state joint order to verify index remapping.
    state_joint_names = list(reversed(joint_names))
    q = np.arange(29, dtype=np.float32) * 0.01
    dq = np.arange(29, dtype=np.float32) * -0.02
    neutral = np.ones(29, dtype=np.float32) * 0.05

    state = SimpleNamespace(
        joint_names=state_joint_names,
        joint_pos=q[::-1].copy(),
        joint_vel=dq[::-1].copy(),
        root_ang_vel_b=np.array([0.1, -0.2, 0.3], dtype=np.float32),
        root_quat_w=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        motion_dataset=object(),
        motion_joint_names=joint_names,
        motion_body_names=["pelvis"],
        motion_data=SimpleNamespace(
            joint_pos=np.zeros((1, 10, 29), dtype=np.float32),
            joint_vel=np.ones((1, 10, 29), dtype=np.float32) * 0.5,
            body_pos_w=np.arange(30, dtype=np.float32).reshape(1, 10, 1, 3) * 0.1,
            body_quat_w=np.tile(
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (1, 10, 1, 1)
            ),
        ),
    )
    env = SimpleNamespace(
        state_processor=state,
        policy_joint_names=joint_names,
        joint_names_simulation=joint_names,
        action_joint_names=joint_names,
        default_dof_angles=neutral,
        num_actions=29,
        state_dict={"paused": False, "action": np.full(29, 0.25, dtype=np.float32)},
    )

    terms = [
        joint_pos_rel(env=env),
        joint_vel(env=env),
        base_ang_vel(env=env),
        projected_gravity(env=env),
        prev_action(env=env),
        command_window(env=env),
    ]
    for term in terms:
        term.reset()
        term.update(env.state_dict)

    obs = np.concatenate([term.compute() for term in terms], axis=-1)
    assert obs.shape == (763,)
    np.testing.assert_allclose(obs[:29], q - neutral, atol=1e-6)
    np.testing.assert_allclose(obs[29:58], dq, atol=1e-6)
    np.testing.assert_allclose(obs[58:61], [0.1, -0.2, 0.3], atol=1e-6)
    np.testing.assert_allclose(obs[61:64], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(obs[64:93], np.full(29, 0.25), atol=1e-6)

    # First preview frame displacement must be zero; rot6d must be identity [1,0,0,1,0,0].
    win = obs[93:].reshape(10, 67)
    np.testing.assert_allclose(win[0, 58:61], [0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(win[0, 61:67], [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], atol=1e-6)

    # Paused mode zeros preview joint velocities and pelvis displacement.
    env.state_dict["paused"] = True
    paused_win = terms[-1].compute().reshape(10, 67)
    np.testing.assert_array_equal(paused_win[:, 29:58], 0.0)
    np.testing.assert_array_equal(paused_win[:, 58:61], 0.0)


def test_c_tracker_module_reset_determinism():
    g1_c = Path("checkpoints/heuristic-humanoid/g1.c")
    if not g1_c.is_file():
        return

    mod = build_inference_module(str(g1_c), "onnx-cpu")
    assert isinstance(mod, HeuristicHumanoidCModule)

    obs = np.zeros(763, dtype=np.float32)
    obs[61:64] = [0.0, 0.0, -1.0]
    win = obs[93:].reshape(10, 67)
    win[:, :29] = mod.neutral.astype(np.float32)
    win[:, 61:67] = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]

    first = mod({"policy": obs})["action"].copy()
    for _ in range(10):
        mod({"policy": obs})
    mod.reset()
    again = mod({"policy": obs})["action"].copy()
    np.testing.assert_array_equal(first, again)
