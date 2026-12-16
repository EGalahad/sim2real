from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from sim2real.utils.math import (
    matrix_from_quat,
    projected_yaw_quat,
    quat_conjugate,
    quat_mul,
)

from .base import Observation
from .motion import motion_obs
from .sonic import _SonicHistoryObservation


ANCHOR_SPARSE_BODY_NAMES = (
    "pelvis",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
    "left_ankle_roll_link",
    "right_ankle_roll_link",
)


def _quat_unit(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(norm > 1e-12, q / np.maximum(norm, 1e-12), np.array([1.0, 0.0, 0.0, 0.0], dtype=q.dtype))


def _quat_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("...ij,...j->...i", matrix_from_quat(_quat_unit(q)), v)


def _rot6d_first_two_rows(q: np.ndarray) -> np.ndarray:
    """First two rows of rotation matrix, row-major (matches Anchor 1 AppendRot6dRows)."""
    mat = matrix_from_quat(_quat_unit(q))
    return mat[..., :2, :].reshape(*q.shape[:-1], 6)


def _load_fk_model(fk_xml_path: str) -> mujoco.MjModel:
    path = Path(fk_xml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Anchor FK XML not found: {fk_xml_path}")
    tree = ET.parse(path)
    root = tree.getroot()
    for body in root.iter("body"):
        if body.find("inertial") is None:
            ET.SubElement(body, "inertial", pos="0 0 0", mass="1", diaginertia="1 1 1")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class anchor_sparse_v1(motion_obs, namespace="anchor"):
    """Anchor 1 324D term-major 4-frame 5-point sparse target + FK feedback observation.

    Supports both:
    - ``relocate`` (no global localization): expects 5-frame window ``[-1, 0, 1, 2, 3]``
      where frame ``-1`` anchors the pelvis origin and ``[0, 1, 2, 3]`` are the 4 target frames
      (matching Anchor 1's ``BuildSparseMotionWindow`` + ``BuildSparseObservationV1``).
    - ``global``: expects 4-frame window ``[0, 1, 2, 3]`` (or 5-frame, using the last 4).
    """

    def __init__(
        self,
        future_steps: Sequence[int] = (-1, 0, 1, 2, 3),
        body_names: Sequence[str] = ANCHOR_SPARSE_BODY_NAMES,
        fk_xml_path: str = "checkpoints/anchor1/g1_29dof_validated_v1.xml",
        reference_frame: str = "relocate",
        **kwargs,
    ):
        self._anchor_body_names = tuple(body_names)
        if len(self._anchor_body_names) != 5:
            raise ValueError(f"anchor_sparse_v1 requires 5 body_names, got {len(self._anchor_body_names)}")
        super().__init__(
            future_steps=future_steps,
            body_names=list(self._anchor_body_names),
            **kwargs,
        )
        if len(self.future_steps) not in (4, 5):
            raise ValueError(f"anchor_sparse_v1 requires 4 or 5 future_steps, got {len(self.future_steps)}")
        if reference_frame not in ("global", "relocate"):
            raise ValueError(f"Unsupported reference_frame: {reference_frame}")
        self.reference_frame = reference_frame
        self._anchor_body_order = [self.body_names.index(name) for name in self._anchor_body_names]

        self._fk_model = _load_fk_model(fk_xml_path)
        self._fk_data = mujoco.MjData(self._fk_model)
        self._fk_body_ids = [
            mujoco.mj_name2id(self._fk_model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in self._anchor_body_names
        ]
        if any(bid < 0 for bid in self._fk_body_ids):
            raise ValueError(f"Missing body in FK XML {fk_xml_path}: {self._anchor_body_names}")

        self._fk_joint_names = [
            mujoco.mj_id2name(self._fk_model, mujoco.mjtObj.mjOBJ_JOINT, i)
            for i in range(1, self._fk_model.njnt)
        ]
        self._state_to_fk_joint_idx = [
            self.state_processor.joint_names.index(name) for name in self._fk_joint_names
        ]
        self._obs = np.zeros(324, dtype=np.float32)
        self._session_initialized = False
        self._heading_align = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._human_origin = np.zeros(3, dtype=np.float64)
        self._robot_origin = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        super().reset()
        self._obs[:] = 0.0
        self._session_initialized = False

    def _run_robot_fk(self, root_pos: np.ndarray, root_quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._fk_data.qpos[0:3] = root_pos
        self._fk_data.qpos[3:7] = root_quat
        self._fk_data.qpos[7:] = self.state_processor.joint_pos[self._state_to_fk_joint_idx]
        mujoco.mj_kinematics(self._fk_model, self._fk_data)
        pos = np.asarray(self._fk_data.xpos[self._fk_body_ids], dtype=np.float64)
        quat = _quat_unit(np.asarray(self._fk_data.xquat[self._fk_body_ids], dtype=np.float64))
        return pos, quat

    def update(self, data: Dict[str, Any]) -> None:
        super().update(data)
        # Window is either 4 frames [0,1,2,3] or 5 frames [-1,0,1,2,3] in exact Anchor 5-point order.
        win_pos = np.asarray(self.ref_body_pos_future_w[0][:, self._anchor_body_order, :], dtype=np.float64)
        win_quat = _quat_unit(
            np.asarray(self.ref_body_quat_future_w[0][:, self._anchor_body_order, :], dtype=np.float64)
        )
        frame_begin = win_pos.shape[0] - 4
        anchor_frame = frame_begin - 1 if frame_begin > 0 else 0
        ref_pos = win_pos[frame_begin:]
        ref_quat = win_quat[frame_begin:]

        robot_root_pos_w = np.asarray(self.state_processor.root_pos_w, dtype=np.float64)
        robot_root_quat_w = _quat_unit(np.asarray(self.state_processor.root_quat_w, dtype=np.float64))

        if not self._session_initialized:
            robot_yaw = projected_yaw_quat(robot_root_quat_w.reshape(1, 4))[0]
            ref_yaw = projected_yaw_quat(ref_quat[0, 0].reshape(1, 4))[0]
            self._heading_align = _quat_unit(quat_mul(robot_yaw, quat_conjugate(ref_yaw)))
            # XY-only session origins preserve source and robot heights (per Anchor 1 global mode).
            self._human_origin = np.array([ref_pos[0, 0, 0], ref_pos[0, 0, 1], 0.0], dtype=np.float64)
            self._robot_origin = np.array([robot_root_pos_w[0], robot_root_pos_w[1], 0.0], dtype=np.float64)
            self._session_initialized = True

        if self.reference_frame == "global":
            root_pos = robot_root_pos_w
            origin = self._human_origin
            offset = self._robot_origin
        else:
            root_pos = np.zeros(3, dtype=np.float64)
            origin = win_pos[anchor_frame, 0]
            offset = np.zeros(3, dtype=np.float64)

        robot_pos, robot_quat = self._run_robot_fk(root_pos, robot_root_quat_w)

        align_b = np.broadcast_to(self._heading_align.reshape(1, 1, 4), (4, 5, 4))
        target_pos = _quat_apply(align_b, ref_pos - origin.reshape(1, 1, 3)) + offset.reshape(1, 1, 3)
        target_quat = _quat_unit(quat_mul(align_b, ref_quat))

        inv_root = quat_conjugate(robot_root_quat_w)
        inv_root_5 = np.broadcast_to(inv_root.reshape(1, 1, 4), (4, 5, 4))
        inv_root_4 = np.broadcast_to(inv_root.reshape(1, 1, 4), (4, 4, 4))

        # 1. sparse_target_pos_b_mf_nonflat: (4, 5, 3) -> 60
        pos_b = _quat_apply(inv_root_5, target_pos - root_pos.reshape(1, 1, 3)).reshape(-1)
        # 2. sparse_target_pos_err_b_mf_nonflat: (4, 4, 3) -> 48
        pos_err_b = _quat_apply(inv_root_4, target_pos[:, 1:, :] - robot_pos[None, 1:, :]).reshape(-1)
        # 3. sparse_pelvis_ori_b_mf_nonflat: (4, 6) -> 24
        pelvis_ori_b = _rot6d_first_two_rows(
            quat_mul(np.broadcast_to(inv_root.reshape(1, 4), (4, 4)), target_quat[:, 0, :])
        ).reshape(-1)
        # 4. sparse_target_ori_b_mf_nonflat: (4, 4, 6) -> 96
        ee_ori_b = _rot6d_first_two_rows(quat_mul(inv_root_4, target_quat[:, 1:, :])).reshape(-1)
        # 5. sparse_target_ori_err_mf_nonflat: (4, 4, 6) -> 96
        inv_robot_ee = np.broadcast_to(quat_conjugate(robot_quat[1:]).reshape(1, 4, 4), (4, 4, 4))
        ee_ori_err = _rot6d_first_two_rows(quat_mul(inv_robot_ee, target_quat[:, 1:, :])).reshape(-1)

        self._obs = np.concatenate([pos_b, pos_err_b, pelvis_ori_b, ee_ori_b, ee_ori_err]).astype(np.float32)

    def compute(self) -> np.ndarray:
        return self._obs


class anchor_prev_actions_history(_SonicHistoryObservation, namespace="anchor"):
    """Previous clipped policy actions in oldest-to-newest order."""

    def __init__(self, history_steps: Sequence[int], action_clip: float = 20.0, **kwargs):
        super().__init__(history_steps=history_steps, **kwargs)
        self.action_clip = float(action_clip)
        self.history = np.zeros((self.max_lag + 1, self.env.num_actions), dtype=np.float32)

    def update(self, data: Dict[str, Any]) -> None:
        act = np.clip(np.asarray(data["action"], dtype=np.float32), -self.action_clip, self.action_clip)
        self._append_history(act)

    def compute(self) -> np.ndarray:
        return self._history_flat()


class anchor_error_source(Observation, namespace="anchor"):
    """Scalar feedback source selector: reference=1.0, reconstructed=0.0."""

    def __init__(self, source: str = "reference", **kwargs):
        super().__init__(**kwargs)
        if source not in ("reference", "reconstructed"):
            raise ValueError(f"Unsupported Anchor error_source: {source}")
        self._val = np.array([1.0 if source == "reference" else 0.0], dtype=np.float32)

    def update(self, data: Dict[str, Any]) -> None:
        pass

    def compute(self) -> np.ndarray:
        return self._val
