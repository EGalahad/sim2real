"""Observation terms for the heuristic-humanoid G1 feedback tracker (g1.c).

Flat 763-D observation layout expected by ``g1_step``:
    [0:29]    joint positions relative to neutral pose (Unitree 29-DOF order)
    [29:58]   joint velocities (Unitree 29-DOF order)
    [58:61]   pelvis-frame base angular velocity (gyro)
    [61:64]   unit downward direction in pelvis frame (projected gravity)
    [64:93]   normalized previous action (0 right after reset)
    [93:763]  10 preview goals x 67 dims each:
              - 29 absolute reference joint positions
              - 29 reference joint velocities
              - 3 pelvis displacement relative to the first goal, in first goal frame
              - 6 relative pelvis rotation (first 2 columns of R_meas.T @ R_goal, row-major)
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from sim2real.rl_policy.observations.base import Observation
from sim2real.utils.math import matrix_from_quat, quat_rotate_inverse_numpy


def _motion_holder(env: Any) -> Any:
    if hasattr(env, "motion_dataset"):
        return env
    state_processor = getattr(env, "state_processor", None)
    if state_processor is not None and hasattr(state_processor, "motion_dataset"):
        return state_processor
    backend = getattr(
        env,
        "motion_backend",
        getattr(state_processor, "motion_backend", None),
    )
    raise ValueError(
        "heuristic_humanoid.command_window requires motion_backend='npz' with a loaded "
        f"motion_dataset, got motion_backend={backend!r}"
    )


class joint_pos_rel(Observation, namespace="heuristic_humanoid"):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        names = list(self.env.policy_joint_names)
        state_names = list(self.state_processor.joint_names)
        default_names = list(
            getattr(self.env, "action_joint_names", self.env.joint_names_simulation)
        )
        self.state_indices = [state_names.index(name) for name in names]
        self.neutral = np.asarray(self.env.default_dof_angles, dtype=np.float32)[
            [default_names.index(name) for name in names]
        ]

    def compute(self) -> np.ndarray:
        return (self.state_processor.joint_pos[self.state_indices] - self.neutral).astype(
            np.float32
        )


class joint_vel(Observation, namespace="heuristic_humanoid"):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        names = list(self.env.policy_joint_names)
        state_names = list(self.state_processor.joint_names)
        self.state_indices = [state_names.index(name) for name in names]

    def compute(self) -> np.ndarray:
        return np.asarray(self.state_processor.joint_vel[self.state_indices], dtype=np.float32)


class base_ang_vel(Observation, namespace="heuristic_humanoid"):
    def compute(self) -> np.ndarray:
        return np.asarray(self.state_processor.root_ang_vel_b, dtype=np.float32)


class projected_gravity(Observation, namespace="heuristic_humanoid"):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._down = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)

    def compute(self) -> np.ndarray:
        quat = np.asarray(self.state_processor.root_quat_w, dtype=np.float64).reshape(1, 4)
        return quat_rotate_inverse_numpy(quat, self._down)[0].astype(np.float32)


class prev_action(Observation, namespace="heuristic_humanoid"):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._prev = np.zeros(self.env.num_actions, dtype=np.float32)

    def reset(self) -> None:
        self._prev.fill(0.0)

    def update(self, data: Dict[str, Any]) -> None:
        action = data.get("action")
        if action is None:
            self._prev.fill(0.0)
        else:
            self._prev[:] = np.asarray(action, dtype=np.float32)

    def compute(self) -> np.ndarray:
        return self._prev.copy()


class command_window(Observation, namespace="heuristic_humanoid"):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.holder = _motion_holder(self.env)
        self.joint_indices = [
            self.holder.motion_joint_names.index(name)
            for name in self.env.policy_joint_names
        ]
        self.pelvis_idx = self.holder.motion_body_names.index("pelvis")

    def compute(self) -> np.ndarray:
        preview = self.holder.motion_data
        if preview is None:
            raise RuntimeError("motion_data is not initialized")

        paused = bool(getattr(self.env, "state_dict", {}).get("paused", False))
        joints = np.asarray(preview.joint_pos[0][:, self.joint_indices], dtype=np.float64)
        rates = np.asarray(preview.joint_vel[0][:, self.joint_indices], dtype=np.float64)
        ref_pos = np.asarray(preview.body_pos_w[0, :, self.pelvis_idx], dtype=np.float64)
        ref_quat = np.asarray(preview.body_quat_w[0, :, self.pelvis_idx], dtype=np.float64)
        meas_quat = np.asarray(self.state_processor.root_quat_w, dtype=np.float64)

        ref_rot = matrix_from_quat(ref_quat)  # (K, 3, 3)
        meas_rot = matrix_from_quat(meas_quat)  # (3, 3)

        if paused:
            rates = np.zeros_like(rates)
            displacement = np.zeros((joints.shape[0], 3), dtype=np.float64)
        else:
            displacement = (ref_pos - ref_pos[0:1]) @ ref_rot[0]

        rel_rot = np.einsum("ji,kjl->kil", meas_rot, ref_rot)  # R_meas.T @ R_ref_k
        rot6d = rel_rot[:, :, :2].reshape(joints.shape[0], 6)

        window = np.concatenate((joints, rates, displacement, rot6d), axis=-1)
        return window.reshape(-1).astype(np.float32)
