from types import SimpleNamespace

import numpy as np

from sim2real.rl_policy.observations import Observation
from sim2real.rl_policy.observations.exact import (
    _inverse_rotate,
    _relative_rot6d,
    body_history,
    valid_history,
)


def test_exact_observations_registered_and_joint_order_safe():
    assert Observation.resolve("exact.body_history") is body_history
    assert Observation.resolve("exact.valid_history") is valid_history
    assert Observation.resolve("exact.motion_goal").__name__ == "motion_goal"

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
