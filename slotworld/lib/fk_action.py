"""Forward-kinematics action derivation, matching IWS exactly.

This reproduces ``interactive_world_sim`` 's
``utils/action_utils.joint_pos_to_action_primitive`` together with the per-arm gripper re-normalization that
``datasets/latent_dynamics/real_aloha_dataset._convert_real_to_dp_replay``
applies before forward kinematics.

For ``bimanual_push`` the action of every frame is computed as::

    action[rob*2:(rob+1)*2] = (world_t_robot_base[rob] @ FK(joint_pos[rob]))[:2, 3]

i.e. the world-frame XY position of each arm's end-effector.

Dependencies (only for scripts/precompute_fk_actions.py; training reads the
cache): see "Data" in the top-level README.

Note on SAPIEN 3 compatibility: the trossen URDF omits joint damping, which
SAPIEN 3's ``set_drive_property`` rejects (``None``).  We monkeypatch it to
coerce ``None`` -> ``0.0`` at import time, before ``KinHelper`` loads any URDF.
"""

from __future__ import annotations

import numpy as np

# --- SAPIEN 3 compatibility patch: tolerate None stiffness/damping in URDF ---
# Must run before KinHelper loads the trossen URDF (the URDF omits damping).
try:  # pragma: no cover - environment dependent
    import sapien.physx as _physx

    _ORIG_SDP = _physx.PhysxArticulationJoint.set_drive_property

    def _patched_set_drive_property(
        self, stiffness, damping, force_limit=3.4028234663852886e38, mode="force"
    ):
        return _ORIG_SDP(
            self,
            0.0 if stiffness is None else stiffness,
            0.0 if damping is None else damping,
            force_limit,
            mode,
        )

    _physx.PhysxArticulationJoint.set_drive_property = _patched_set_drive_property
except Exception:  # noqa: BLE001 - if sapien layout differs, KinHelper import will surface it
    pass


# --- ALOHA gripper joint constants (from
#     interactive_world_sim/utils/aloha_conts.py).  Only joint index 6 of each
#     arm (the gripper) is affected; negligible for push-XY but kept for exact
#     parity with the IWS loader. ---
MASTER_GRIPPER_JOINT_OPEN = (0.803805947303772 + 0.8651651740074158) / 2.0
MASTER_GRIPPER_JOINT_CLOSE = (-0.09357283264398575 + -0.05675728991627693) / 2.0
PUPPET_GRIPPER_JOINT_OPEN = (1.6751071214675903 + 1.6950488090515137) / 2.0
PUPPET_GRIPPER_JOINT_CLOSE = 0.4


def _puppet_gripper_joint_normalize(x: float) -> float:
    return (x - PUPPET_GRIPPER_JOINT_CLOSE) / (
        PUPPET_GRIPPER_JOINT_OPEN - PUPPET_GRIPPER_JOINT_CLOSE
    )


def _master_gripper_joint_unnormalize(x: float) -> float:
    return (
        x * (MASTER_GRIPPER_JOINT_OPEN - MASTER_GRIPPER_JOINT_CLOSE)
        + MASTER_GRIPPER_JOINT_CLOSE
    )


ACTION_PRIMITIVE_DIMS = {
    "bimanual_push": 4,
    "bimanual_sweep": 4,
    "single_grasp": 4,
    "bimanual_rope": 8,
}


def action_primitive_dim(action_primitive: str) -> int:
    """Return the IWS action dimension for a supported control primitive."""
    try:
        return ACTION_PRIMITIVE_DIMS[action_primitive]
    except KeyError as exc:
        supported = ", ".join(sorted(ACTION_PRIMITIVE_DIMS))
        raise ValueError(
            f"Unsupported IWS action primitive {action_primitive!r}; "
            f"expected one of: {supported}"
        ) from exc


_KIN_HELPER = None


def _get_kin_helper():
    """Lazily build (and cache) a single KinHelper for trossen_vx300s.

    KinHelper instantiates a full SAPIEN engine, so we build it at most once
    per process and reuse it for all forward-kinematics calls.
    """
    global _KIN_HELPER
    if _KIN_HELPER is None:
        from yixuan_utilities.kinematics_helper import KinHelper

        _KIN_HELPER = KinHelper(robot_name="trossen_vx300s")
    return _KIN_HELPER


def joint_pos_to_iws_action(
    joint_pos: np.ndarray,
    base_pose_in_world: np.ndarray,
    *,
    action_primitive: str,
    stored_action: np.ndarray | None = None,
    kin_helper=None,
) -> np.ndarray:
    """Reproduce IWS ``joint_pos_to_action_primitive`` for real ALOHA tasks.

    ``joint_pos`` is the recorded puppet state. IWS first maps each puppet
    gripper joint into the master joint range before FK. Rope actions map that
    value back to the puppet range, which is exactly the original recorded
    gripper. Single-grasp training additionally replaces the derived gripper
    with the final component of the recorded command.
    """
    action_dim = action_primitive_dim(action_primitive)
    if kin_helper is None:
        kin_helper = _get_kin_helper()

    puppet_joint_pos = np.asarray(joint_pos, dtype=np.float64).reshape(-1).copy()
    if puppet_joint_pos.shape[0] % 7 != 0:
        raise ValueError(
            "joint_pos length must be divisible by 7, got "
            f"{puppet_joint_pos.shape}"
        )
    num_robots = puppet_joint_pos.shape[0] // 7
    if action_primitive.startswith("bimanual_") and num_robots < 2:
        raise ValueError(
            f"{action_primitive} requires two 7-joint arms, got {num_robots}"
        )

    master_joint_pos = puppet_joint_pos.copy()
    for robot_index in range(num_robots):
        gripper_index = robot_index * 7 + 6
        master_joint_pos[gripper_index] = _master_gripper_joint_unnormalize(
            _puppet_gripper_joint_normalize(puppet_joint_pos[gripper_index])
        )

    def world_eef(robot_index: int, x_bounds, y_bounds) -> np.ndarray:
        arm = master_joint_pos[robot_index * 7 : (robot_index + 1) * 7]
        arm = np.concatenate([arm, arm[-1:]])
        robot_t_eef = kin_helper.compute_fk_from_link_idx(
            arm, [kin_helper.sapien_eef_idx]
        )[0].copy()
        robot_t_eef[0, 3] = np.clip(robot_t_eef[0, 3], *x_bounds)
        robot_t_eef[1, 3] = np.clip(robot_t_eef[1, 3], *y_bounds)
        return np.asarray(base_pose_in_world[robot_index]) @ robot_t_eef

    action = np.zeros(action_dim, dtype=np.float64)
    if action_primitive == "bimanual_push":
        for robot_index in range(2):
            pose = world_eef(robot_index, (0.25, 1.0), (-0.25, 0.25))
            action[robot_index * 2 : robot_index * 2 + 2] = pose[:2, 3]
    elif action_primitive == "bimanual_sweep":
        x_bounds = ((0.25, 0.75), (0.25, 0.50))
        y_bounds = ((-0.25, 0.25), (-0.25, 0.25))
        for robot_index in range(2):
            pose = world_eef(
                robot_index,
                x_bounds[robot_index],
                y_bounds[robot_index],
            )
            action[robot_index * 2 : robot_index * 2 + 2] = pose[:2, 3]
    elif action_primitive == "single_grasp":
        pose = world_eef(0, (0.25, 0.75), (-0.25, 0.25))
        action[:3] = pose[:3, 3]
        action[2] = np.clip(action[2], 0.0, 0.2)
        if stored_action is None:
            raise ValueError(
                "single_grasp requires the recorded action to reproduce IWS's "
                "gripper override"
            )
        action[3] = np.asarray(stored_action).reshape(-1)[-1]
    elif action_primitive == "bimanual_rope":
        for robot_index in range(2):
            pose = world_eef(robot_index, (0.20, 0.40), (-0.15, 0.15))
            offset = robot_index * 4
            action[offset : offset + 3] = pose[:3, 3]
            action[offset + 2] = np.clip(action[offset + 2], 0.08, 0.16)
            # Equivalent to IWS's puppet -> master -> puppet round trip.
            action[offset + 3] = puppet_joint_pos[robot_index * 7 + 6]
    else:  # guarded by action_primitive_dim
        raise AssertionError(action_primitive)
    return action.astype(np.float32)


def episode_joint_pos_to_iws_action(
    joint_pos_seq: np.ndarray,
    world_t_robot_base_seq: np.ndarray,
    *,
    action_primitive: str,
    stored_action_seq: np.ndarray | None = None,
) -> np.ndarray:
    """Vectorize :func:`joint_pos_to_iws_action` over an episode."""
    action_dim = action_primitive_dim(action_primitive)
    if (
        stored_action_seq is not None
        and len(stored_action_seq) != len(joint_pos_seq)
    ):
        raise ValueError("stored_action_seq and joint_pos_seq lengths differ")
    kin_helper = _get_kin_helper()
    output = np.empty((len(joint_pos_seq), action_dim), dtype=np.float32)
    for timestep in range(len(joint_pos_seq)):
        stored = None if stored_action_seq is None else stored_action_seq[timestep]
        output[timestep] = joint_pos_to_iws_action(
            joint_pos_seq[timestep],
            world_t_robot_base_seq[timestep],
            action_primitive=action_primitive,
            stored_action=stored,
            kin_helper=kin_helper,
        )
    return output
