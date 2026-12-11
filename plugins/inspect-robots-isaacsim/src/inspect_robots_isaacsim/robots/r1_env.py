"""A gym-shaped environment for the r1 block-onto-card task.

The shared :class:`~inspect_robots_isaacsim.IsaacSimEmbodiment` adapter can wrap
any object that offers ``reset``, ``step``, ``close`` and ``unwrapped.scene``;
this module is that object for the r1. It owns the scene from
:mod:`inspect_robots_isaacsim.robots.workspace`, the calibrated wrist and chest
cameras from :mod:`inspect_robots_isaacsim.robots.r1`, and a damped-least-squares
IK loop for the right arm. The left arm and waist are held at the recorded start
pose, exactly as the scripted reference run does.

Two interfaces live here on purpose:

* :class:`R1Env` is the gym-shaped environment the embodiment drives. Its
  ``step`` consumes the 8-D ``[x, y, z, qx, qy, qz, qw, grip]`` vector the
  adapter produces in ``eef_abs`` mode and plays ``control_decimation`` physics
  substeps per call, so one environment step moves about as far as the shared
  per-dimension caps expect.
* :func:`run_scripted_pick_place` is the fixed waypoint sequence from
  ``scripts/pick_place_block_r1.py`` re-expressed against the public
  environment API. It is the M2 acceptance check: with no policy and no model,
  it must reproduce the scripted run's ``on card`` result.

Nothing here imports Isaac at module scope; the simulator is imported inside
:meth:`R1Env._build`. The geometry and predicate helpers are plain NumPy, so the
success criterion is unit-testable on a machine without a GPU.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from . import r1
from .workspace import BLOCK_EDGE, Workspace, spawn_block, spawn_lights, spawn_room

#: Physics timestep. Matches ``scripts/pick_place_block_r1.py`` so the measured
#: per-step convergence and the scripted baseline carry over unchanged.
DT = 1.0 / 120.0
#: Maximum joint change per physics substep, radians. Same as the script.
MAX_JOINT_STEP = 0.08
#: How far the pads may dip below the table before the grasp is lifted clear.
#: 4 mm, not the original 8 mm. The pads are 25 mm long along the tool axis and
#: the block is 20 mm; an 8 mm table clearance leaves only ~12 mm of pad beside
#: the block and the jaws stopped at a 30 mm gap instead of touching it. 4 mm
#: gives ~16 mm of side contact while still clearing the table. Lowering it to
#: 1 mm was tested: it covers more of the block, but the first finger to reach
#: the block shoves it sideways and the grip ends one-sided.
PAD_FLOOR_CLEARANCE = 0.004
#: Cardboard thickness from the workspace definition.
CARD_THICKNESS = 0.003

#: Collision box of one pad in its finger link's frame, metres. Both fingers
#: carry the same part mirrored in x; the caller flips the x bounds for the
#: right finger. This is the shortened fingertip box from base.usda, not the
#: visual mesh: 17.5 mm through the closing axis, 21.6 x 24.8 mm of face.
PAD_MIN = np.array([-0.016985, -0.012633, 0.03268662])
PAD_MAX = np.array([0.0005, 0.009, 0.05768662])


def block_on_card(
    block_pos: np.ndarray,
    *,
    workspace: Workspace = Workspace(),
    edge: float = BLOCK_EDGE,
    tolerance: float = 0.006,
) -> bool:
    """Whether the block's centre is inside the card footprint at card height.

    The criterion is the scripted run's verdict, unchanged: ``x/y`` inside the
    105 x 148 mm footprint and ``z`` one half-edge above the card top, within
    ``tolerance``. It is deliberately geometric and privileged - the policy
    never sees this position, it only decides the moves.
    """
    card = np.array([workspace.paper_xy[0], workspace.paper_xy[1]])
    half = np.array(workspace.paper_size) / 2.0
    off = np.abs(np.asarray(block_pos, dtype=np.float64)[:2] - card)
    inside = bool(off[0] <= half[0] and off[1] <= half[1])
    expected_z = workspace.table_top_z + CARD_THICKNESS + edge / 2.0
    return inside and abs(float(block_pos[2]) - expected_z) < tolerance


#: A grasp counts only when the block rises this far with the jaws closed.
GRASP_LIFT_THRESHOLD = 0.030


def grasp_held(reference_z: float | None, block_z: float, closure: float) -> bool:
    """Whether the block has risen with the closed jaws since they shut.

    The environment records the block height when the jaws first close; a real
    grasp lifts that block with the gripper. A block pushed across the table
    never passes this test, so ``on card`` alone can no longer score a push.
    """
    return (
        reference_z is not None
        and closure >= 0.5
        and (float(block_z) - float(reference_z)) >= GRASP_LIFT_THRESHOLD
    )


def grasp_is_tight(
    left_finger: float,
    right_finger: float,
    block_width: float,
    *,
    slack: float = 0.002,
) -> bool:
    """Whether the pad gap is squeezing the block rather than wider than it.

    The fingers are position-controlled, so a block that sits off-centre makes
    one finger stop earlier than the other; the real gripper does the same and
    the operator still sees a valid grasp. What must not happen is the pads
    closing with air between them: the gap (the two measured strokes minus the
    pad overlap) must be no wider than the block plus a small slack. This is
    the same rule as the pour task's ``gap_is_a_body_grip``.
    """
    left = abs(float(left_finger))
    right = abs(float(right_finger))
    if max(left, right) <= 0.006:  # both against the closed stop: closed on air
        return False
    gap = left + right - r1.PAD_OVERLAP
    return gap <= block_width + slack


#: Minimum overlap between the block and one pad's face along that face,
#: metres. The pad face is 21.6 mm through the pad and 24.8 mm along the tool
#: axis; the block is 20 mm. Less than 8 mm of overlap means the pads are on
#: the block's edge or tip, which is the visible-gap failure.
GRASP_MIN_PAD_OVERLAP = 0.008
#: How far past a pad's inner face the block may sit, metres. The block must
#: be between the pads, not overlapping the pad body; a millimetre of contact
#: penetration is allowed.
GRASP_INNER_TOLERANCE = 0.001


def grasp_box_ok(
    lo: np.ndarray,
    hi: np.ndarray,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    *,
    side: str,
    min_overlap: float = GRASP_MIN_PAD_OVERLAP,
    inner_tolerance: float = GRASP_INNER_TOLERANCE,
) -> bool:
    """Whether a block AABB is between the pads and on one pad's face.

    In a finger link frame x is the closing axis, y runs through the pad and
    z is along the tool axis. The block must sit beyond this pad's inner x
    face (between the jaws, not inside the pad body) and overlap the pad's
    y/z face by ``min_overlap``. A block past the pad's tip fails z; one
    pressed outside the pad's thickness fails y; one beside the pad fails
    the inner-face test.
    """
    if side == "left":
        between = float(lo[0]) >= float(box_hi[0]) - inner_tolerance
    else:
        between = float(hi[0]) <= float(box_lo[0]) + inner_tolerance
    overlap_y = min(float(hi[1]), float(box_hi[1])) - max(float(lo[1]), float(box_lo[1]))
    overlap_z = min(float(hi[2]), float(box_hi[2])) - max(float(lo[2]), float(box_lo[2]))
    return between and overlap_y >= min_overlap and overlap_z >= min_overlap


def block_corners_in_grasp_box(corners_world: Any, robot: Any) -> bool:
    """Whether the block's eight world corners lie between both pads.

    This is the geometric counterpart of what the operator sees in the wrist
    camera: the block must be in the jaw gap and on both pad faces, not
    beyond their tips or riding one side. Each pad's collision box is
    measured in its own finger link frame, with x mirrored for the right
    finger.
    """
    from isaaclab.utils.math import quat_apply_inverse

    torch = _torch_of(robot)
    for link, side in (
        ("r_left_finger_link", "left"),
        ("r_right_finger_link", "right"),
    ):
        idx = list(robot.data.body_names).index(link)
        pos = robot.data.body_pos_w[0, idx]
        quat = robot.data.body_quat_w[0, idx]
        corners = torch.as_tensor(corners_world, device=pos.device, dtype=pos.dtype)
        local = quat_apply_inverse(quat.unsqueeze(0).expand(len(corners), 4), corners - pos)
        lo = local.min(dim=0).values.detach().cpu().numpy()
        hi = local.max(dim=0).values.detach().cpu().numpy()
        box_lo, box_hi = PAD_MIN.copy(), PAD_MAX.copy()
        if side == "right":
            box_lo[0], box_hi[0] = -box_hi[0], -box_lo[0]
        if not grasp_box_ok(lo, hi, box_lo, box_hi, side=side):
            return False
    return True


def _look_at(
    eye: tuple[float, float, float], target: tuple[float, float, float]
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Pose for a USD camera at ``eye`` looking at ``target`` (+Y up)."""
    e = np.asarray(eye, dtype=np.float64)
    back = e - np.asarray(target, dtype=np.float64)
    back /= np.linalg.norm(back)
    right = np.cross(np.array([0.0, 0.0, 1.0]), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    rot = np.stack([right, up, back], axis=1)
    return tuple(float(v) for v in e), tuple(float(v) for v in r1.matrix_to_quat(rot))


def _as_numpy(value: Any) -> np.ndarray:
    """Return ``value`` as a flat float64 NumPy array (CUDA tensors included)."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


class _CalibratedCamera:
    """A camera view whose pose is the one the scene just posed it at.

    Isaac Lab's ``CameraData.pos_w`` / ``quat_w_ros`` stay at the origin for the
    manually posed r1 cameras in this build, even after ``set_world_poses`` and
    ``sim.step``. The rendered image is right because the renderer reads the USD
    stage, but back-projection needs the pose buffer. This wrapper exposes the
    known pose in the same ``.data.pos_w.torch`` / ``.data.quat_w_ros.torch``
    shape the shared calibration reads, while passing the live intrinsic matrix
    through unchanged.
    """

    def __init__(
        self,
        camera: Any,
        pose: tuple[np.ndarray, np.ndarray],
    ) -> None:
        pos, quat_ros = pose
        self._camera = camera
        self.data = SimpleNamespace(
            pos_w=SimpleNamespace(torch=np.asarray(pos, dtype=np.float64).reshape(1, 3)),
            quat_w_ros=SimpleNamespace(torch=np.asarray(quat_ros, dtype=np.float64).reshape(1, 4)),
            intrinsic_matrices=camera.data.intrinsic_matrices,
        )


class R1JawReport:
    """Proprioceptive readout of the physical pad centre.

    This is the gripper's own forward kinematics, not object ground truth: the
    control point (``state[eef]``) is 134.7 mm above the pads, so a policy that
    aligns the EE with a block is aiming 13 cm too high. The line reports where
    the pads actually are, letting the model centre them on the visible block.
    """

    #: Measured offset from the EE control point to the pad centre, EE frame.
    JAW_OFFSET = np.array([-0.0001, 0.0, 0.1347], dtype=np.float64)

    def __init__(self, env: Any) -> None:
        self.env = env

    def contribute_sensing(
        self, depth: np.ndarray, rgb: np.ndarray | None, context: object
    ) -> list[str]:
        """Return the physical pad centre in the base frame, in metres."""
        del depth, rgb, context
        if self.env.driver is None:
            return []
        pos, quat = self.env.driver.ee_pose()
        rot = r1.quat_to_matrix(_as_numpy(quat))
        jaw = _as_numpy(pos) + rot @ self.JAW_OFFSET
        return [
            f"jaw: centre x={jaw[0]:.3f} y={jaw[1]:.3f} z={jaw[2]:.3f} "
            f"| physical pad centre (proprioception)"
        ]


class R1Governor:
    """Pre-flight safety checks for the r1 pose commands.

    The shared ``move_to`` tool accepts any point inside the action box; this
    guard rejects commands that would put the gripper into the table or drive
    the arm outside the workspace before a single physics step is played. It is
    deliberately simple and conservative: the arm's own soft joint limits
    (``soft_joint_pos_limit_factor`` in the articulation config) do the precise
    joint-limit enforcement, while the post-step telemetry in :class:`R1Env`
    records the pad floor and the smallest joint margin so a run can be audited
    for penetration and limit violations.
    """

    #: Robot/gripper geometry, not table height: the jaw centre sits 134.7 mm
    #: below the EE and the pads extend to about 160 mm below it, so the open
    #: floor is 148 mm above whatever surface the cell stands on. The sim table
    #: (0.867) therefore gives the historic 1.015. A different cell passes its
    #: own Workspace; reusing this cell's absolute height would be unsafe.
    OPEN_JAW_CLEARANCE = 0.148
    #: Closed jaws hang the block ~147 mm below the EE; 153 mm above the table
    #: keeps it out of the surface.
    CLOSED_JAW_CLEARANCE = 0.153

    def __init__(
        self,
        workspace: Workspace | None = None,
        *,
        x_range: tuple[float, float] = (0.30, 0.80),
        y_range: tuple[float, float] = (-0.35, 0.25),
    ) -> None:
        self.ws = workspace or Workspace()
        self.x_range = x_range
        self.y_range = y_range
        # Floors are table-relative so the same robot on a different table
        # cannot inherit the sim's absolute heights.
        self.min_ee_z = self.ws.table_top_z + self.OPEN_JAW_CLEARANCE
        self.min_closed_ee_z = self.ws.table_top_z + self.CLOSED_JAW_CLEARANCE

    def pre_check(self, waypoints: np.ndarray) -> str | None:
        """Reject a move whose waypoints are outside the safe workspace.

        ``waypoints`` has shape ``(steps, 6)`` in the action layout
        ``[x, y, z, yaw, pitch, gripper]``. Returning ``None`` allows the move;
        a non-empty string is surfaced to the model as the rejection reason.
        """
        rows = np.asarray(waypoints, dtype=np.float64)
        if rows.size == 0:
            return None
        # Only the target is judged. The first waypoint is the current pose,
        # which can legitimately be below the floor when the arm has sagged;
        # refusing a move that starts there would also refuse the lift that
        # rescues it. A monotone path to a safe target is what matters.
        x, y, z, grip = (float(v) for v in rows[-1, [0, 1, 2, 5]])
        if z < self.min_ee_z:
            return (
                f"EE z {z:.3f} is below the safe floor {self.min_ee_z:.3f}: "
                "the pads would enter the table"
            )
        if grip <= 0.5 and z < self.min_closed_ee_z:
            return (
                f"closed jaws at EE z {z:.3f} would drag the block through the table; "
                f"keep closed-jaw moves at z >= {self.min_closed_ee_z:.3f}"
            )
        if not self.x_range[0] <= x <= self.x_range[1]:
            return f"x {x:.3f} is outside the safe workspace {self.x_range}"
        if not self.y_range[0] <= y <= self.y_range[1]:
            return f"y {y:.3f} is outside the safe workspace {self.y_range}"
        return None


def _pad_local_corners(link: str) -> np.ndarray:
    """Eight corners of one pad's collision box in that finger's own frame."""
    lo, hi = PAD_MIN.copy(), PAD_MAX.copy()
    if "right" in link:
        lo[0], hi[0] = -hi[0], -lo[0]
    return np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    )


def _pad_world(robot: Any, link: str, local: np.ndarray) -> Any:
    """One link's pad corners in world coordinates, as a torch tensor."""
    torch = _torch_of(robot)
    body = list(robot.data.body_names).index(link)
    pos = robot.data.body_pos_w[0, body]
    quat = robot.data.body_quat_w[0, body]
    pts = torch.tensor(local, device=pos.device, dtype=pos.dtype)
    from isaaclab.utils.math import quat_apply

    return pos + quat_apply(quat.unsqueeze(0).expand(len(pts), 4), pts)


def _torch_of(robot: Any) -> Any:
    """The torch module, without importing it at module scope."""
    import torch

    _ = robot
    return torch


def _quat_down_from(quat: Any, yaw: float | None = None) -> Any:
    """The same jaw heading as ``quat``, but with the tool axis straight down.

    ``yaw`` overrides the jaw heading with an explicit world yaw. The grip
    needs this: the 17.5 mm fingertip faces leave only ~0.8 mm around the
    20 mm block, so even a few degrees of yaw catches a corner and shoves the
    block out during the close. The block is spawned axis-aligned, so a zero
    yaw is the aligned grasp.
    """
    torch = _torch_of(quat)
    z = np.array([0.0, 0.0, -1.0])
    if yaw is None:
        rot = r1.quat_to_matrix(_as_numpy(quat))
        x = rot[:, 0].copy()
        x[2] = 0.0
        x /= np.linalg.norm(x)
    else:
        x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    y = np.cross(z, x)
    q_new = r1.matrix_to_quat(np.stack([x, y, z], axis=1))
    return torch.tensor(q_new, device=quat.device, dtype=quat.dtype)


def _slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Shortest-arc interpolation between two xyzw quaternions."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    if float(a @ b) < 0.0:
        b = -b
    ang = float(np.arccos(np.clip(a @ b, -1.0, 1.0)))
    if ang < 1e-6:
        return a.copy()
    return np.asarray((np.sin((1.0 - t) * ang) * a + np.sin(t * ang) * b) / np.sin(ang))


class R1Driver:
    """Pose-target IK on the right arm; every other joint holds its start pose."""

    def __init__(
        self,
        sim: Any,
        robot: Any,
        *,
        device: str = "cuda:0",
        dt: float = DT,
        on_step: Any = None,
        step_interval: int = 1,
    ) -> None:
        torch = _torch_of(robot)
        self.sim = sim
        self.robot = robot
        self.device = device
        self.dt = dt
        self.on_step = on_step
        self.step_interval = max(1, int(step_interval))
        self._step_count = 0
        self.names = list(robot.data.joint_names)
        self.arm_ids = torch.tensor(
            [self.names.index(j) for j in r1.RIGHT_ARM_JOINTS], device=device
        )
        self.ee_idx = list(robot.data.body_names).index(r1.EE_BODY)
        # No DifferentialIKController: fed this Jacobian it walks a pure
        # translation from 33 mm to 84 mm, and its pinv mode ends against j8's
        # stop while the orientation never drifts. Damped least squares keeps
        # the row convention explicit (see the scripted reference for the
        # finite-difference check).
        self.lam = 0.05
        self.start = robot.data.default_joint_pos.clone()
        self.arm_cmd = self.start[0, self.arm_ids].clone()

    def ee_pose(self) -> tuple[Any, Any]:
        """World pose of ``r_gripper_base_link`` (position, xyzw quaternion)."""
        pos = self.robot.data.body_pos_w[0, self.ee_idx]
        return pos, self.robot.data.body_quat_w[0, self.ee_idx]

    def write(self, arm: Any, closure: float) -> None:
        """Command one physics step: the right arm, the jaw, nothing else."""
        self.arm_cmd = arm.clone()
        target = self.start.clone()
        target[0, self.arm_ids] = arm
        left, right = r1.closure_to_fingers(closure)
        target[0, self.names.index(r1.LEFT_FINGER)] = left
        target[0, self.names.index(r1.RIGHT_FINGER)] = right
        self.robot.set_joint_position_target(target)
        self.robot.write_data_to_sim()
        self.sim.step(render=False)
        self.robot.update(self.dt)
        self._step_count += 1
        if self.on_step is not None and self._step_count % self.step_interval == 0:
            self.on_step()

    def hold(self, steps: int, closure: float = r1.CLOSURE_OPEN) -> None:
        """Keep the last commanded arm pose (and jaw) for ``steps`` substeps."""
        arm = self.arm_cmd.clone()
        for _ in range(steps):
            self.write(arm, closure)

    def goto(self, pos_des: Any, quat_des: Any, steps: int, closure: float = 0.0) -> float:
        """Drive the EE to a pose; returns the final position error in metres."""
        torch = _torch_of(pos_des)
        target = torch.tensor(_as_numpy(pos_des), device=self.device, dtype=torch.float32)
        err = float("nan")
        for _ in range(steps):
            self.write(self._ik_step(target, quat_des), closure)
            err = float(torch.linalg.norm(self.ee_pose()[0] - target))
        return err

    def _ik_step(self, pos_des: Any, quat_des: Any) -> Any:
        """One damped-least-squares step towards a pose."""
        torch = _torch_of(pos_des)
        pos, quat = self.ee_pose()
        jac = (
            self.robot.data.body_link_jacobian_w.torch[0, self.ee_idx - 1][:, self.arm_ids]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        rot = r1.quat_to_matrix(_as_numpy(quat))
        rot_des = r1.quat_to_matrix(_as_numpy(quat_des))
        err_p = _as_numpy(pos_des) - _as_numpy(pos)
        err_r = 0.5 * (
            np.cross(rot[:, 0], rot_des[:, 0])
            + np.cross(rot[:, 1], rot_des[:, 1])
            + np.cross(rot[:, 2], rot_des[:, 2])
        )
        e = np.concatenate([err_p, err_r])
        dq = jac.T @ np.linalg.solve(jac @ jac.T + self.lam**2 * np.eye(6), e)
        step = np.clip(dq, -MAX_JOINT_STEP, MAX_JOINT_STEP)
        return self.robot.data.joint_pos[0, self.arm_ids] + torch.tensor(
            step, device=self.device, dtype=torch.float32
        )


class R1Env:
    """Gym-shaped r1 environment: scene, cameras, IK and the on-card oracle.

    ``step`` takes the adapter's expanded 8-D action
    ``[x, y, z, qx, qy, qz, qw, grip]`` where ``grip`` is already mapped to the
    negative-closes / positive-opens convention. It plays ``control_decimation``
    physics substeps with a constant pose target, which is what makes one
    environment step cover the shared adapter's 2-3 mm per-step caps. The
    gripper closure ramps over ``close_ramp_steps`` / ``open_ramp_steps``
    substeps so a 12 g block is not batted out by a snap close.
    """

    def __init__(
        self,
        *,
        device: str = "cuda:0",
        workspace: Workspace | None = None,
        edge: float = BLOCK_EDGE,
        cam_names: tuple[str, ...] = r1.CAMERAS,
        render_cameras: bool = True,
        depth_streams: dict[str, str] | None = None,
        control_decimation: int = 10,
        close_ramp_steps: int = 60,
        open_ramp_steps: int = 31,
        settle_steps: int = 90,
        require_release: bool = True,
        terminate_on_success: bool = True,
        add_overhead: bool = True,
        record_dir: str | Path | None = None,
        record_fps: float = 12.0,
        record_cameras: tuple[str, ...] = (
            "left_rgb",
            "right_rgb",
            "breast_rgb",
            "overhead_rgb",
        ),
    ) -> None:
        self.device = device
        self.ws = workspace or Workspace()
        self.edge = float(edge)
        self.cam_names = tuple(cam_names)
        self.render_cameras = bool(render_cameras)
        # Object perception runs on the right wrist camera: it sees the block
        # close up and its calibration is known. The chest camera is a wide
        # head view for context only; a 120-degree lens would make a 20 mm block
        # too few pixels for the RGB-D detector.
        self.depth_streams = dict(
            {"right_depth": "right_rgb"} if depth_streams is None else depth_streams
        )
        if control_decimation < 1:
            raise ValueError("control_decimation must be >= 1")
        self.control_decimation = int(control_decimation)
        self.close_ramp_steps = max(1, int(close_ramp_steps))
        self.open_ramp_steps = max(1, int(open_ramp_steps))
        self.settle_steps = max(0, int(settle_steps))
        self.require_release = bool(require_release)
        self.terminate_on_success = bool(terminate_on_success)
        self.add_overhead = bool(add_overhead)
        self.record_dir = Path(record_dir) if record_dir is not None else None
        self.record_fps = max(1.0, float(record_fps))
        self.record_cameras = tuple(record_cameras)
        self.overhead: Any = None
        self._recorders: dict[str, Any] = {}
        self._record_frame_index = 0

        # Any rather than Any | None: these are lazily created Isaac handles and
        # mypy cannot narrow them across the _build() call.
        self.sim: Any = None
        self.robot: Any = None
        self.block: Any = None
        self.cameras: dict[str, Any] = {}
        # Camera name -> (world position, ROS-optical quaternion xyzw), written
        # by _sync_cameras. The shared RGB-D calibration reads this instead of
        # the sensor's stale pos_w/quat_w_ros buffers.
        self._camera_poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.driver: R1Driver | None = None
        self._built = False
        self._target_pos: Any | None = None
        self._target_quat: Any | None = None
        self._closure = float(r1.CLOSURE_OPEN)
        self._closure_target = float(r1.CLOSURE_OPEN)
        self._steps = 0
        self.governor = R1Governor(self.ws)
        self._safety: dict[str, float] = {}
        self._violations = 0
        self._min_pad_floor = float("inf")
        self._min_joint_margin = float("inf")
        self._grasp_reference_z: float | None = None
        self._grasped = False
        self._grasp_tight = False
        self._block_in_pads = False

    @property
    def unwrapped(self) -> R1Env:
        """The adapter reaches through gym wrappers with ``env.unwrapped``."""
        return self

    @property
    def scene(self) -> dict[str, Any]:
        """Named entities the adapter calibrates from (cameras and the block)."""
        entities: dict[str, Any] = {}
        for name, camera in self.cameras.items():
            pose = self._camera_poses.get(name)
            entities[name] = _CalibratedCamera(camera, pose) if pose is not None else camera
        if self.block is not None:
            entities["block"] = self.block
        return entities

    @property
    def closure(self) -> float:
        """Current commanded closure: 0 open, 1 closed."""
        return self._closure

    def reset(self, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """Restart the scene, settle at the start pose and return the first observation."""
        del seed  # the scene is deterministic; the seed is accepted for gym shape
        if not self._built:
            self._build()
        else:
            self.sim.reset()
        self.robot.update(DT)
        self.block.update(DT)
        self.driver = R1Driver(self.sim, self.robot, device=self.device, dt=DT)
        self._target_pos, self._target_quat = self.driver.ee_pose()
        self._closure = float(r1.CLOSURE_OPEN)
        self._closure_target = float(r1.CLOSURE_OPEN)
        self._steps = 0
        self._safety = {}
        self._violations = 0
        self._min_pad_floor = float("inf")
        self._min_joint_margin = float("inf")
        self._grasp_reference_z = None
        self._grasped = False
        self._grasp_tight = False
        self._block_in_pads = False
        self.driver.hold(self.settle_steps, closure=r1.CLOSURE_OPEN)
        return self._observation(), self._info()

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Play one control step towards the commanded EE pose and jaw state."""
        if self.driver is None:
            raise RuntimeError("reset() must be called before step()")
        data = _as_numpy(action)
        if data.size != 8:
            raise ValueError(f"action must be an 8-D [pos, quat, grip], got {data.size}")
        torch = _torch_of(self._target_pos)
        pos = data[:3]
        quat = data[3:7]
        norm = float(np.linalg.norm(quat))
        if norm < 1e-9:
            raise ValueError("action quaternion is zero")
        self._target_pos = torch.tensor(pos, device=self.device, dtype=torch.float32)
        self._target_quat = torch.tensor(quat / norm, device=self.device, dtype=torch.float32)
        self._closure_target = 1.0 if float(data[7]) < 0.0 else 0.0

        for _ in range(self.control_decimation):
            arm = self.driver._ik_step(self._target_pos, self._target_quat)
            self._advance_closure()
            self.driver.write(arm, self._closure)
        self._steps += 1
        self._safety = self.safety_report()
        self._min_pad_floor = min(self._min_pad_floor, self._safety["pad_floor"])
        self._min_joint_margin = min(self._min_joint_margin, self._safety["joint_margin"])
        if self._safety["pad_floor"] < self.ws.table_top_z - 0.001:
            self._violations += 1
        if self._safety["joint_margin"] < -0.001:
            self._violations += 1

        block = self.block_position()
        if self._closure >= 0.5:
            if self._grasp_reference_z is None:
                self._grasp_reference_z = float(block[2])
            names = list(self.robot.data.joint_names)
            left = float(self.robot.data.joint_pos[0, names.index(r1.LEFT_FINGER)])
            right = float(self.robot.data.joint_pos[0, names.index(r1.RIGHT_FINGER)])
            self._grasp_tight = grasp_is_tight(left, right, self.edge)
            self._block_in_pads = self.block_in_pads()
        if (
            self._grasp_tight
            and self._block_in_pads
            and grasp_held(self._grasp_reference_z, float(block[2]), self._closure)
        ):
            self._grasped = True

        success = self.on_card() and self._grasped
        if self.require_release:
            success = success and self._closure <= 0.5
        terminated = bool(success and self.terminate_on_success)
        return self._observation(), 0.0, terminated, False, self._info()

    def close(self) -> None:
        """Drop the sim instance; the owning adapter closes the Isaac app."""
        for proc in self._recorders.values():
            if proc.stdin is not None:
                with contextlib.suppress(Exception):
                    proc.stdin.close()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._recorders = {}
        if self.sim is not None:
            self.sim.clear_instance()
        self.sim = None
        self.robot = None
        self.block = None
        self.cameras = {}
        self._camera_poses = {}
        self.overhead = None
        self.driver = None
        self._built = False

    def block_position(self) -> np.ndarray:
        """The block's centre in world coordinates, metres."""
        if self.block is None:
            raise RuntimeError("reset() must be called before reading the block")
        self.block.update(DT)
        return _as_numpy(self.block.data.root_pos_w[0])

    def block_in_pads(self) -> bool:
        """Whether the block sits between both pads at its current pose.

        The operator's check when collecting data is visual: the block has to
        be inside the jaws, not riding on a fingertip or pushed against one
        pad. This method is that check against the pad collision boxes, so the
        scored grasp cannot pass on finger travel alone.
        """
        if self.block is None or self.robot is None:
            return False
        return block_corners_in_grasp_box(self.block_corners_world(), self.robot)

    def block_corners_world(self) -> Any:
        """The block's eight corners in world coordinates."""
        from isaaclab.utils.math import quat_apply

        if self.block is None:
            raise RuntimeError("reset() must be called before reading the block")
        torch = _torch_of(self.block)
        self.block.update(DT)
        pos = self.block.data.root_pos_w[0]
        quat = self.block.data.root_quat_w[0]
        half = self.edge / 2.0
        local = torch.tensor(
            [
                [sx * half, sy * half, sz * half]
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ],
            device=pos.device,
            dtype=pos.dtype,
        )
        return pos + quat_apply(quat.unsqueeze(0).expand(8, 4), local)

    def on_card(self) -> bool:
        """Whether the block currently satisfies the geometric on-card verdict."""
        return block_on_card(self.block_position(), workspace=self.ws, edge=self.edge)

    def _advance_closure(self) -> None:
        """Move the commanded closure one substep towards its target."""
        rate = (
            1.0 / self.close_ramp_steps
            if self._closure_target > self._closure
            else 1.0 / self.open_ramp_steps
        )
        delta = self._closure_target - self._closure
        if abs(delta) <= rate:
            self._closure = self._closure_target
        else:
            self._closure += rate * (1.0 if delta > 0.0 else -1.0)

    def safety_report(self) -> dict[str, float]:
        """Lowest pad point and smallest right-arm joint margin, in metres/radians.

        The pad floor is computed from the live finger link poses, so it catches
        table penetration regardless of which command produced it. The joint
        margin is the distance from the measured right-arm joints to their hard
        limits; a negative value means the soft-limit clamp was not enough.
        """
        if self.robot is None:
            return {}
        left = _pad_world(
            self.robot, "r_left_finger_link", _pad_local_corners("r_left_finger_link")
        )
        right = _pad_world(
            self.robot, "r_right_finger_link", _pad_local_corners("r_right_finger_link")
        )
        left_np = left.detach().cpu().numpy()
        right_np = right.detach().cpu().numpy()
        pad_floor = float(min(left_np[:, 2].min(), right_np[:, 2].min()))
        names = list(self.robot.data.joint_names)
        ids = [names.index(j) for j in r1.RIGHT_ARM_JOINTS]
        pos = _as_numpy(self.robot.data.joint_pos[0])
        limits = self.robot.data.joint_pos_limits[0].detach().cpu().numpy()
        if limits.ndim == 1:  # some Isaac builds flatten (joints, 2) to 2*joints
            limits = limits.reshape(-1, 2)
        margins = [min(float(pos[i] - limits[i, 0]), float(limits[i, 1] - pos[i])) for i in ids]
        return {
            "pad_floor": pad_floor,
            "table_z": float(self.ws.table_top_z),
            "joint_margin": float(min(margins)),
            "min_pad_floor": float(min(self._min_pad_floor, pad_floor)),
            "min_joint_margin": float(min(self._min_joint_margin, min(margins))),
        }

    def _info(self) -> dict[str, Any]:
        """Privileged telemetry for the scorer and for scripted verification."""
        block = self.block_position()
        release = self._closure <= 0.5
        return {
            "success": bool(
                block_on_card(block, workspace=self.ws, edge=self.edge)
                and self._grasped
                and (release or not self.require_release)
            ),
            "on_card": block_on_card(block, workspace=self.ws, edge=self.edge),
            "grasped": self._grasped,
            "grasp_tight": self._grasp_tight,
            "block_in_pads": self._block_in_pads,
            "block_pos": block,
            "closure": self._closure,
            "steps": self._steps,
            "safety": {**self._safety, "violations": self._violations},
        }

    def _observation(self) -> dict[str, Any]:
        """The flat observation dict the adapter's ``_to_observation`` reads."""
        obs: dict[str, Any] = {}
        if self.cameras:
            self._sync_cameras()
            # The stage write from set_world_poses only reaches the sensor's
            # pos_w/quat_w on the next sim step; without this the calibration
            # reports the camera at the origin and RGB-D back-projection is
            # meaningless (the first object readout was NOT DETECTED for that
            # reason). One hold step at 120 Hz is negligible.
            self.sim.step(render=False)
            self.robot.update(DT)
            self.block.update(DT)
            for name, cam in self.cameras.items():
                cam.update(1.0 / 30.0, force_recompute=True)
                rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy()
                obs[name] = rgb.astype(np.uint8)
                for stream, source in self.depth_streams.items():
                    if source != name:
                        continue
                    depth = cam.data.output["distance_to_image_plane"][0]
                    obs[stream] = depth.detach().cpu().numpy().astype(np.float64)
            if self.overhead is not None:
                self.overhead.update(1.0 / 30.0, force_recompute=True)
            self._record_frames()
        if self.driver is not None:
            pos, quat = self.driver.ee_pose()
            obs["eef_pos"] = _as_numpy(pos).astype(np.float32)
            obs["eef_quat"] = _as_numpy(quat).astype(np.float32)
            obs["gripper"] = np.asarray([1.0 - self._closure], dtype=np.float32)
        return obs

    def _build(self) -> None:
        """Create the sim, robot, furniture, block and cameras; then reset."""
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation, RigidObject
        from isaaclab.sensors import Camera, CameraCfg
        from isaaclab.sim import SimulationCfg, SimulationContext

        self.sim = SimulationContext(SimulationCfg(dt=DT, device=self.device))
        self.robot = Articulation(cfg=r1.articulation_cfg(prim_path="/World/R1"))
        spawn_room(sim_utils, self.ws, prim_root="/World")
        spawn_lights(sim_utils, prim_root="/World", dome=260.0, sun=450.0)
        self.block = RigidObject(
            cfg=spawn_block(sim_utils, self.ws, edge=self.edge, prim="/World/block")
        )
        # Cameras must exist before sim.reset(); a camera spawned afterwards
        # never registers its tensor view and the first set_world_poses takes
        # the process down with exit code 0 and no traceback.
        self.cameras = {}
        if self.render_cameras:
            depth_sources = set(self.depth_streams.values())
            for name in self.cam_names:
                types = ("rgb", "distance_to_image_plane") if name in depth_sources else ("rgb",)
                # Every camera is body-mounted, including the chest view: the
                # URDF puts it on ``waist_tilt_link`` and the dataset's breast
                # frame moves with the chest, so a fixed world camera is wrong.
                self.cameras[name] = Camera(
                    cfg=r1.camera_spawn_cfg(
                        f"/World/cam_{name}", update_period=1.0 / 30.0, data_types=types
                    )
                )
        if self.add_overhead:
            # Fixed perspective view of the whole workspace, the "3D" stream:
            # not robot-mounted, so it shows what the wrist/chest views cannot -
            # whether the block is actually between the pads.
            # Close third-person view: the far table view makes a 20 mm block a
            # few pixels, which cannot answer "is it between the pads".
            pos, rot = _look_at((0.42, -0.42, 1.02), (0.59, -0.18, 0.88))
            overhead_cfg = r1.camera_spawn_cfg("/World/cam_overhead", update_period=1.0 / 30.0)
            overhead_cfg.offset = CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="opengl")
            self.overhead = Camera(cfg=overhead_cfg)
        self.sim.reset()
        self._start_recorders()
        self._built = True

    def _start_recorders(self) -> None:
        """Open one H.264 pipe per recorded camera, if recording is enabled."""
        if self.record_dir is None:
            return
        self.record_dir.mkdir(parents=True, exist_ok=True)
        for name in self.record_cameras:
            camera = self.overhead if name == "overhead_rgb" else self.cameras.get(name)
            if camera is None:
                continue
            out = self.record_dir / f"{name}.mp4"
            cmd = [
                "/usr/bin/ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{r1.CAMERA_WIDTH}x{r1.CAMERA_HEIGHT}",
                "-r",
                str(self.record_fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out),
            ]
            env = os.environ.copy()
            # Isaac rewrites LD_LIBRARY_PATH/LD_PRELOAD for its own libs; a
            # system ffmpeg launched with them can resolve the wrong libav.
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("LD_PRELOAD", None)
            self._recorders[name] = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
            )
        self._record_frame_index = 0

    def record_frame(self) -> None:
        """Render the recorded cameras and stream one video frame.

        The policy path calls this once per ``step`` through ``_observation``.
        The scripted path drives the arm directly, so it installs this as the
        driver's per-decimation callback instead.
        """
        if not self._recorders:
            return
        self._sync_cameras()
        for cam in self.cameras.values():
            cam.update(1.0 / self.record_fps, force_recompute=True)
        if self.overhead is not None:
            self.overhead.update(1.0 / self.record_fps, force_recompute=True)
        self._record_frames()

    def _record_frames(self) -> None:
        """Stream one frame per recorded camera into its ffmpeg pipe."""
        if not self._recorders:
            return
        interval = max(1, round(12.0 / self.record_fps))
        if self._record_frame_index % interval == 0:
            for name, proc in self._recorders.items():
                camera = self.overhead if name == "overhead_rgb" else self.cameras[name]
                frame = (
                    camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
                )
                if proc.stdin is not None:
                    proc.stdin.write(frame.tobytes())
        self._record_frame_index += 1

    def _sync_cameras(self) -> None:
        """Pose each body-mounted camera from its calibrated mount."""
        for name, cam in self.cameras.items():
            body, _, _ = r1.CAMERA_MOUNTS[name]
            idx = self.robot.data.body_names.index(body)
            p = _as_numpy(self.robot.data.body_pos_w[0, idx])
            q = _as_numpy(self.robot.data.body_quat_w[0, idx])
            rot_body = r1.quat_to_matrix(q)
            pos_rel, rot_rel = r1.camera_pose(name)
            p_cam = p + rot_body @ np.asarray(pos_rel)
            q_cam = r1.matrix_to_quat(rot_body @ r1.quat_to_matrix(np.asarray(rot_rel)))
            # The calibration wants the camera's ROS-optical orientation, not
            # the USD one (the mount quaternions are ROS frames; camera_pose
            # already applied LINK_TO_USD_CAMERA for rendering).
            _, _, mount_quat = r1.CAMERA_MOUNTS[name]
            q_ros = r1.matrix_to_quat(rot_body @ r1.quat_to_matrix(np.asarray(mount_quat)))
            self._camera_poses[name] = (p_cam, q_ros)
            torch = _torch_of(self.robot)
            cam.set_world_poses(
                torch.tensor(p_cam, dtype=torch.float32, device=self.device).unsqueeze(0),
                torch.tensor(q_cam, dtype=torch.float32, device=self.device).unsqueeze(0),
                convention="opengl",
            )
            self._set_usd_pose(cam.cfg.prim_path, p_cam, q_cam)

    @staticmethod
    def _set_usd_pose(prim_path: str, p: Any, q_xyzw: Any) -> None:
        """Write a world pose onto a prim's existing translate/orient ops."""
        import omni.usd
        from pxr import Gf, UsdGeom

        prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
        xf = UsdGeom.Xformable(prim)
        ops = xf.GetOrderedXformOps()
        by_type = {op.GetOpType(): op for op in ops}
        translate = by_type.get(UsdGeom.XformOp.TypeTranslate)
        orient = by_type.get(UsdGeom.XformOp.TypeOrient)
        if translate is None or orient is None:
            xf.ClearXformOpOrder()
            translate = xf.AddTranslateOp()
            orient = xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
        translate.Set(Gf.Vec3d(float(p[0]), float(p[1]), float(p[2])))
        orient.Set(Gf.Quatd(float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2])))


def run_scripted_pick_place(
    env: R1Env, *, hover: float = 0.060, lift: float = 0.080
) -> dict[str, Any]:
    """Play the reference waypoint sequence and report the verdict.

    This is the fixed script from ``scripts/pick_place_block_r1.py`` expressed
    against the environment API: hover, eight-segment wrist turn to vertical,
    descend, close, lift, carry, lower until the measured block bottom meets
    the card, release, retreat. It returns the same numbers the script prints,
    including ``on_card``, so an M2 run can be compared line by line.
    """
    if env.driver is None:
        raise RuntimeError("call env.reset() before the scripted sequence")
    driver = env.driver
    torch = _torch_of(driver.robot)
    device = env.device
    # The scripted reference takes a rendered "shot" at every phase boundary,
    # which is three extra physics steps with the current target held. Those
    # steps are part of the measured trajectory (they let contacts settle), so
    # the replay has to take them too or the grasp closes on a different
    # contact state.
    driver.hold(3, closure=r1.CLOSURE_OPEN)

    pos0, quat0 = driver.ee_pose()
    rot0 = r1.quat_to_matrix(_as_numpy(quat0))
    left_c = _pad_world(
        driver.robot, "r_left_finger_link", _pad_local_corners("r_left_finger_link")
    )
    right_c = _pad_world(
        driver.robot, "r_right_finger_link", _pad_local_corners("r_right_finger_link")
    )
    mid = (left_c.mean(0) + right_c.mean(0)) / 2.0
    in_ee = rot0.T @ (_as_numpy(mid) - _as_numpy(pos0))
    offset = torch.tensor(in_ee, device=device, dtype=torch.float32)
    corners = torch.cat([left_c, right_c]).detach().cpu().numpy()
    pad_local = torch.tensor(
        (corners - _as_numpy(pos0)) @ rot0,
        device=device,
        dtype=torch.float32,
    )

    def pad_floor(pos: Any, quat: Any) -> float:
        rot = torch.tensor(r1.quat_to_matrix(_as_numpy(quat)), device=device, dtype=torch.float32)
        return float((pad_local @ rot.T + pos)[:, 2].min())

    q_grasp = _quat_down_from(quat0, yaw=0.0)
    rot_g = torch.tensor(r1.quat_to_matrix(_as_numpy(q_grasp)), device=device, dtype=torch.float32)
    offset_w = rot_g @ offset

    cube = env.block_position()
    cube_t = torch.tensor(cube, device=device, dtype=torch.float32)
    grasp = torch.stack(
        [cube_t[0], cube_t[1], cube_t.new_tensor(env.ws.table_top_z + env.edge / 2)]
    )
    base_des = grasp - offset_w
    floor = pad_floor(base_des, q_grasp)
    if floor < env.ws.table_top_z + PAD_FLOOR_CLEARANCE:
        base_des[2] += env.ws.table_top_z + PAD_FLOOR_CLEARANCE - floor

    hover_p = base_des + base_des.new_tensor([0.0, 0.0, hover])
    hfloor = pad_floor(hover_p, quat0)
    hmin = env.ws.table_top_z + PAD_FLOOR_CLEARANCE + 0.020
    if hfloor < hmin:
        hover_p[2] += hmin - hfloor

    tool = rot_g[:, 2]
    card_c = np.array(
        [env.ws.paper_xy[0], env.ws.paper_xy[1], env.ws.table_top_z + CARD_THICKNESS + env.edge / 2]
    )

    hover_err = driver.goto(hover_p, quat0, 420)
    hovered = _as_numpy(driver.ee_pose()[0])
    worst = 0.0
    q_from = _as_numpy(quat0)
    q_to = _as_numpy(q_grasp)
    for i in range(1, 9):
        q_step = torch.tensor(_slerp(q_from, q_to, i / 8), device=device, dtype=torch.float32)
        err = driver.goto(hover_p, q_step, 90)
        worst = max(worst, err)
    driver.hold(3, closure=r1.CLOSURE_OPEN)

    # Centre the jaws on the block while still at hover height. The IK settles
    # ~13 mm short; correcting after the descent pushes the block sideways and
    # the close then ends one-sided. At hover the pads are clear of the block.
    for _ in range(3):
        ee_h = driver.ee_pose()[0]
        jaw_h = ee_h + rot_g @ offset
        err_h = env.block_position()[:2] - _as_numpy(jaw_h)[:2]
        if float(np.linalg.norm(err_h)) <= 0.0015:
            break
        hover_p[0] += float(err_h[0])
        hover_p[1] += float(err_h[1])
        base_des[0] += float(err_h[0])
        base_des[1] += float(err_h[1])
        driver.goto(hover_p, q_grasp, 90)

    # Pre-grasp at 25 mm above the block: the pads clear it there, so a
    # sideways correction cannot push it. The final descent is only 25 mm,
    # which keeps the IK swing inside the 36.3 mm jaw's ~8 mm side clearance.
    pre = base_des + base_des.new_tensor([0.0, 0.0, 0.025])
    driver.goto(pre, q_grasp, 180)
    driver.hold(3, closure=r1.CLOSURE_OPEN)
    for _ in range(3):
        ee_p = driver.ee_pose()[0]
        jaw_p = ee_p + rot_g @ offset
        err_p = env.block_position()[:2] - _as_numpy(jaw_p)[:2]
        if float(np.linalg.norm(err_p)) <= 0.0015:
            break
        pre[0] += float(err_p[0])
        pre[1] += float(err_p[1])
        base_des[0] += float(err_p[0])
        base_des[1] += float(err_p[1])
        driver.goto(pre, q_grasp, 90)
    descend_err = driver.goto(base_des, q_grasp, 150)
    descend = _as_numpy(driver.ee_pose()[0])
    driver.hold(3, closure=r1.CLOSURE_OPEN)

    # Residual IK error at grasp height: lift only to the pre-grasp height,
    # shift and re-descend, so the correction stays clear of the block.
    for _ in range(2):
        ee_now = driver.ee_pose()[0]
        jaw_now = ee_now + rot_g @ offset
        err_d = env.block_position()[:2] - _as_numpy(jaw_now)[:2]
        if float(np.linalg.norm(err_d)) <= 0.002:
            break
        driver.goto(pre, q_grasp, 120)
        pre[0] += float(err_d[0])
        pre[1] += float(err_d[1])
        base_des[0] += float(err_d[0])
        base_des[1] += float(err_d[1])
        descend_err = driver.goto(base_des, q_grasp, 150)
        descend = _as_numpy(driver.ee_pose()[0])
        driver.hold(3, closure=r1.CLOSURE_OPEN)

    # The 17.5 mm fingertip faces leave only ~0.8 mm around the 20 mm block
    # in the through-pad direction, so a 60-step close shoves it out. Ramp
    # over 120 steps (1 s) and hold: the dataset toggle snaps, but the real
    # service also has a 20 force limit that the position-only sim lacks.
    for i in range(121):
        driver.hold(1, closure=i / 120.0)
    driver.hold(60, closure=1.0)
    left = float(driver.robot.data.joint_pos[0, driver.names.index(r1.LEFT_FINGER)])
    right = float(driver.robot.data.joint_pos[0, driver.names.index(r1.RIGHT_FINGER)])
    gap = r1.pad_gap(r1.fingers_to_closure(left, right))
    tight = grasp_is_tight(left, right, env.edge)
    in_pads = env.block_in_pads()

    on_table = env.block_position()
    lift_err = driver.goto(base_des - tool * lift, q_grasp, 180, closure=1.0)
    driver.hold(3, closure=1.0)
    lifted = env.block_position()
    dz = (lifted[2] - on_table[2]) * 1000.0

    ee_l, q_l = driver.ee_pose()
    rot_l = r1.quat_to_matrix(_as_numpy(q_l))
    in_ee_block = rot_l.T @ (lifted - _as_numpy(ee_l))
    in_world = rot_l @ in_ee_block

    carry = base_des - tool * lift
    over = carry.clone()
    over[0] = float(card_c[0]) - float(in_world[0])
    over[1] = float(card_c[1]) - float(in_world[1])
    carry_err = driver.goto(over, q_grasp, 480, closure=1.0)
    driver.hold(3, closure=1.0)

    place = over.clone()
    place[2] = float(card_c[2]) - float(in_world[2])
    lower_err = driver.goto(place, q_grasp, 300, closure=1.0)
    settled = env.block_position()

    for i in range(31):
        driver.hold(1, closure=1.0 - i / 30.0)
    driver.hold(40, closure=r1.CLOSURE_OPEN)
    released = env.block_position()
    retreat_err = driver.goto(place - tool * 0.06, q_grasp, 150, closure=r1.CLOSURE_OPEN)
    driver.hold(3, closure=r1.CLOSURE_OPEN)
    final = env.block_position()

    verdict = block_on_card(final, workspace=env.ws, edge=env.edge)
    safety = env.safety_report()
    half = np.array(env.ws.paper_size) / 2.0
    inside = bool(np.all(np.abs(final[:2] - np.array(env.ws.paper_xy)) <= half))
    height_ok = bool(abs(final[2] - card_c[2]) < 0.006)
    grasped = bool(tight and in_pads and dz >= GRASP_LIFT_THRESHOLD * 1000.0)
    result = {
        "hover_err_mm": hover_err * 1000.0,
        "hovered": hovered,
        "wrist_worst_mm": worst * 1000.0,
        "descend_err_mm": descend_err * 1000.0,
        "descend": descend,
        "gap_mm": gap * 1000.0,
        "lift_dz_mm": dz,
        "lift_err_mm": lift_err * 1000.0,
        "carry_err_mm": carry_err * 1000.0,
        "lower_err_mm": lower_err * 1000.0,
        "retreat_err_mm": retreat_err * 1000.0,
        "settled": settled,
        "bottom": float(settled[2] - env.edge / 2),
        "released": released,
        "final": final,
        "drift_mm": float(np.linalg.norm(final - released) * 1000.0),
        "offset_card_mm": (final[:2] - np.array(env.ws.paper_xy)) * 1000.0,
        "inside": inside,
        "height_ok": height_ok,
        "on_card": verdict,
        "grasp_tight": tight,
        "block_in_pads": in_pads,
        "grasped": grasped,
        "success": bool(grasped and verdict),
        "safety": safety,
    }
    print(f"hover    {np.round(hovered, 4)}")
    axis_text = np.round(_as_numpy(tool), 3)
    print(f"wrist    8 steps, worst err {worst * 1000:.1f} mm  tool axis {axis_text}")
    print(f"descend  {np.round(descend, 4)}  err {result['descend_err_mm']:.1f} mm")
    print(f"closed   gap {result['gap_mm']:+.1f} mm")
    print(f"lift     block {np.round(lifted, 4)}  dz {dz:+.1f} mm")
    card_top = card_c[2] - env.edge / 2
    print(
        f"lower    block {np.round(settled, 4)}  bottom {result['bottom']:.4f}"
        f" (card {card_top:.4f})"
    )
    print(
        f"released final {np.round(final, 4)}  (slid {result['drift_mm']:.1f} mm)"
        f"  offset from card centre {result['offset_card_mm']} mm"
    )
    print(
        f"RESULT: success {result['success']}  (grasped {grasped}: tight {tight},"
        f" in_pads {in_pads}, lift {dz:.1f} mm; on card {verdict})"
    )
    print(f"  on card {verdict}  (inside footprint {inside}, height ok {height_ok})")
    print(
        f"safety   pad floor {safety['pad_floor']:.4f} (table {safety['table_z']:.4f})"
        f"  joint margin {safety['joint_margin']:+.4f} rad"
    )
    return result
