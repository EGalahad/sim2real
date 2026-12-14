"""Observation terms for the EXACT whole-body motion-tracking ONNX policy.

Inputs expected by ``motion.onnx`` (paired with ``motion.json`` mapping the
``clean`` output tensor to ``action``):
    history  ``(1, 50, 93)`` float32 proprioceptive + previous-action history
    valid    ``(1, 50)`` bool mask of populated history slots
    goal     ``(1, 670)`` float32 multi-step reference joints, relative pelvis
             6D rotation, and body-frame free-joint linear velocity
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
from any4hdmi.dataset.interpolation import interpolate_qpos_qvel_packed_torch
from any4hdmi.dataset.loading import (
    resolve_dataset_context,
    resolve_input_paths,
    resolve_source_fps,
)

from sim2real.rl_policy.observations.base import Observation

DEFAULT_MOTION_TARGET_FPS = 50


def _motion_holder(env: Any) -> Any:
    """Return the object owning motion_dataset/motion_length across runtimes."""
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
        "exact.motion_goal requires motion_backend='npz' with a loaded motion_dataset, "
        f"got motion_backend={backend!r}"
    )


def _resolve_target_fps(holder: Any) -> int:
    """Match the 50 Hz target FPS used by MotionDataset.create_from_path."""
    explicit = getattr(holder, "motion_target_fps", None)
    if explicit is not None:
        return int(explicit)
    return DEFAULT_MOTION_TARGET_FPS


def _inverse_rotate(root_quat_wxyz: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    axis = -root_quat_wxyz[1:]
    cross = np.cross(axis, vectors)
    return vectors + 2.0 * (root_quat_wxyz[0] * cross + np.cross(axis, cross))


def _relative_rot6d(root_quat_wxyz: np.ndarray, ref_quats_wxyz: np.ndarray) -> np.ndarray:
    left_scalar, left_axis = root_quat_wxyz[0], -root_quat_wxyz[1:]
    right_scalar, right_axis = ref_quats_wxyz[:, :1], ref_quats_wxyz[:, 1:]
    scalar = (left_scalar * right_scalar - (left_axis * right_axis).sum(-1, keepdims=True))[:, 0]
    axis_x, axis_y, axis_z = (
        left_scalar * right_axis
        + right_scalar * left_axis
        + np.cross(left_axis, right_axis)
    ).T
    return np.stack(
        (
            1.0 - 2.0 * (axis_y**2 + axis_z**2),
            2.0 * (axis_x * axis_y - scalar * axis_z),
            2.0 * (axis_x * axis_y + scalar * axis_z),
            1.0 - 2.0 * (axis_x**2 + axis_z**2),
            2.0 * (axis_x * axis_z - scalar * axis_y),
            2.0 * (axis_y * axis_z + scalar * axis_x),
        ),
        axis=-1,
    )


def _free_root_velocity(holder: Any) -> np.ndarray:
    """Resample free-joint world translation velocity at the motion dataset FPS."""
    import sim2real

    motion_path = holder.motion_config.get("motion_path")
    if not motion_path:
        raise ValueError("exact.motion_goal requires motion.motion_path for npz playback")
    base_dir = Path(sim2real.__file__).parent.parent
    input_paths = resolve_input_paths(base_dir, motion_path)
    context = resolve_dataset_context(input_paths)
    if context.dataset_kind != "any4hdmi" or context.manifest is None or not context.motion_paths:
        raise ValueError(f"Unsupported motion dataset for exact.motion_goal: {motion_path}")
    clip = context.motion_paths[0]
    if context.manifest["qpos_names"][:3] != ["root_tx", "root_ty", "root_tz"]:
        raise ValueError(f"Unexpected free-joint translation order: {clip}")
    source_fps = resolve_source_fps(context.manifest)
    with np.load(clip, allow_pickle=False) as data:
        xyz = np.ascontiguousarray(data["qpos"][:, :3], dtype=np.float32)
    velocity = np.zeros_like(xyz)
    if len(xyz) > 1:
        velocity[:-1] = np.diff(xyz.astype(np.float64), axis=0) * source_fps
        velocity[-1] = velocity[-2]
    _, resampled, lengths = interpolate_qpos_qvel_packed_torch(
        [torch.from_numpy(xyz)],
        [torch.from_numpy(velocity)],
        source_fps=source_fps,
        target_fps=_resolve_target_fps(holder),
    )
    if lengths != [int(holder.motion_length)]:
        raise ValueError(f"Reference lengths differ for free-root velocity: {clip}")
    return resampled.numpy()


class body_history(Observation, namespace="exact"):
    def __init__(self, history_steps: int = 50, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        names = list(self.env.policy_joint_names)
        state_names = list(self.state_processor.joint_names)
        default_names = list(getattr(self.env, "action_joint_names", self.env.joint_names_simulation))
        self.indices = [state_names.index(name) for name in names]
        self.nominal = np.asarray(self.env.default_dof_angles, dtype=np.float32)[
            [default_names.index(name) for name in names]
        ]
        self.down = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        self.history = np.zeros((1, int(history_steps), 3 * len(names) + 6), dtype=np.float32)

    def reset(self) -> None:
        self.history.fill(0.0)

    def update(self, data: Dict[str, Any]) -> None:
        state = self.state_processor
        self.history[:, :-1] = self.history[:, 1:]
        self.history[0, -1] = np.concatenate(
            (
                state.joint_pos[self.indices] - self.nominal,
                state.joint_vel[self.indices],
                state.root_ang_vel_b,
                _inverse_rotate(state.root_quat_w, self.down),
                data["action"],
            )
        )

    def compute(self) -> np.ndarray:
        return self.history


class valid_history(Observation, namespace="exact"):
    def __init__(self, history_steps: int = 50, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.valid = np.zeros((1, int(history_steps)), dtype=np.bool_)

    def reset(self) -> None:
        self.valid.fill(False)

    def update(self, data: Dict[str, Any]) -> None:
        self.valid[:, :-1] = self.valid[:, 1:]
        self.valid[:, -1] = True

    def compute(self) -> np.ndarray:
        return self.valid


class motion_goal(Observation, namespace="exact"):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        holder = _motion_holder(self.env)
        self.holder = holder
        self.indices = [holder.motion_joint_names.index(name) for name in self.env.policy_joint_names]
        self.pelvis = holder.motion_body_names.index("pelvis")
        self.root_velocity = _free_root_velocity(holder)

    def compute(self) -> np.ndarray:
        holder = self.holder
        state = self.state_processor
        preview = holder.motion_data
        paused = bool(getattr(self.env, "state_dict", {}).get("paused", False))
        joints = np.concatenate(
            (preview.joint_pos[0][:, self.indices], preview.joint_vel[0][:, self.indices]),
            axis=-1,
        )
        rotation = _relative_rot6d(
            state.root_quat_w,
            preview.body_quat_w[0, :, self.pelvis].astype(np.float32),
        )
        if paused:
            velocity = np.zeros((len(holder.motion_future_steps), 3), dtype=np.float32)
        else:
            times = np.minimum(
                holder.motion_t[0] + holder.motion_future_steps,
                int(holder.motion_length) - 1,
            )
            velocity = _inverse_rotate(state.root_quat_w, self.root_velocity[times])
        return np.concatenate((joints.ravel(), rotation.ravel(), velocity.ravel())).astype(
            np.float32
        )[None]
