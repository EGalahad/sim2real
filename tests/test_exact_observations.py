from types import SimpleNamespace

import numpy as np

from sim2real.rl_policy.observations import Observation
from sim2real.rl_policy.observations.exact import (
    DEFAULT_MOTION_TARGET_FPS,
    _inverse_rotate,
    _motion_holder,
    _relative_rot6d,
    _resolve_target_fps,
    body_history,
    motion_goal,
    valid_history,
)


def test_exact_observations_registered_and_joint_order_safe():
    assert Observation.resolve("exact.body_history") is body_history
    assert Observation.resolve("exact.valid_history") is valid_history
    assert Observation.resolve("exact.motion_goal") is motion_goal

    # Deliberately permute state_processor.joint_names vs action_joint_names vs policy_joint_names.
    state = SimpleNamespace(
        joint_names=["j1", "j0"],
        joint_pos=np.array([1.2, 0.5], dtype=np.float32),
        joint_vel=np.array([0.4, -0.3], dtype=np.float32),
        root_ang_vel_b=np.array([0.1, 0.2, 0.3], dtype=np.float32),
        root_quat_w=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    env = SimpleNamespace(
        state_processor=state,
        policy_joint_names=["j0", "j1"],
        action_joint_names=["j0", "j1"],
        joint_names_simulation=["j1", "j0"],
        default_dof_angles=np.array([0.1, 0.2], dtype=np.float32),
    )
    hist = body_history(env=env, history_steps=3)
    valid = valid_history(env=env, history_steps=3)
    hist.reset()
    valid.reset()
    assert hist.compute().shape == (1, 3, 12)
    assert valid.compute().shape == (1, 3)
    assert valid.compute().dtype == np.bool_
    assert not valid.compute().any()

    action = np.array([0.7, -0.8], dtype=np.float32)
    hist.update({"action": action})
    valid.update({"action": action})
    expected = np.array(
        [0.5 - 0.1, 1.2 - 0.2, -0.3, 0.4, 0.1, 0.2, 0.3, 0.0, 0.0, -1.0, 0.7, -0.8],
        dtype=np.float32,
    )
    np.testing.assert_allclose(hist.compute()[0, -1], expected, atol=1e-6)
    np.testing.assert_array_equal(valid.compute()[0], [False, False, True])


def test_exact_rotation_helpers():
    q_yaw90 = np.array([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)], dtype=np.float32)
    np.testing.assert_allclose(
        _inverse_rotate(q_yaw90, np.array([[1.0, 0.0, 0.0]], dtype=np.float32)),
        [[0.0, -1.0, 0.0]],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        _relative_rot6d(q_yaw90, q_yaw90[None]),
        [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]],
        atol=1e-6,
    )


def test_exact_motion_goal_rejects_unsupported_backend_and_keeps_dataset_fps():
    state = SimpleNamespace(joint_names=["j0"])
    env = SimpleNamespace(state_processor=state, motion_backend="zmq")
    try:
        _motion_holder(env)
    except ValueError as exc:
        assert "motion_backend='npz'" in str(exc)
    else:
        raise AssertionError("Expected ValueError for non-npz motion backend")

    holder = SimpleNamespace(motion_config={"motion_dt_s": 0.01})
    assert _resolve_target_fps(holder) == DEFAULT_MOTION_TARGET_FPS == 50


def test_exact_motion_goal_zeros_root_velocity_when_paused():
    preview = SimpleNamespace(
        joint_pos=np.zeros((1, 2, 1), dtype=np.float32),
        joint_vel=np.zeros((1, 2, 1), dtype=np.float32),
        body_quat_w=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (1, 2, 1, 1)),
    )
    holder = SimpleNamespace(
        motion_data=preview,
        motion_t=np.array([0], dtype=int),
        motion_future_steps=np.array([0, 1], dtype=int),
        motion_length=3,
    )
    state = SimpleNamespace(root_quat_w=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    env = SimpleNamespace(state_processor=state, state_dict={"paused": True})

    obs = object.__new__(motion_goal)
    obs.env = env
    obs.state_processor = state
    obs.holder = holder
    obs.indices = [0]
    obs.pelvis = 0
    obs.root_velocity = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32)

    paused_out = obs.compute()
    np.testing.assert_array_equal(paused_out[0, -6:], np.zeros(6, dtype=np.float32))

    env.state_dict["paused"] = False
    active_out = obs.compute()
    np.testing.assert_allclose(active_out[0, -6:], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], atol=1e-6)
