"""An ``Embodiment`` adapter that wraps an Isaac Lab (Isaac Sim) environment.

This is the "body + world" half of a Inspect Robots eval, backed by a real physics
simulation. It conforms to :class:`inspect_robots.Embodiment` (the runtime-checkable
protocol), so once installed it can be paired with any compatible
:class:`inspect_robots.Policy` and run through ``inspect_robots.eval``.

Design mirrors Inspect Robots's own ``RerunSink``: the heavy, GPU-bound, non-PyPI
dependencies (``isaacsim`` / ``isaaclab`` / ``torch``) are imported **lazily,
inside methods**. Constructing the adapter and reading ``.info`` therefore work
on any machine (so ``inspect-robots list embodiments`` and the fail-fast compatibility
check run without Isaac); only :meth:`reset` / :meth:`step` actually launch the
simulator.

Default profile: a 7-DoF **Franka Panda** under **joint-position** control with a
binary gripper (action dim ``= num_arm_joints + 1``). ``action_mode="eef_abs"``
switches to absolute end-effector control (``[x, y, z, yaw, pitch, gripper]``, dim 6)
backed by Isaac Lab's differential IK. The adapter installs an IK action when the
task only provides joint control, or aligns an existing IK action with its reported
end-effector frame. Everything is configurable so any Isaac Lab manipulation task
can be wrapped.

Version note: Isaac Lab's gym wrapper returns a dict observation grouped by
``"policy"`` and batched over ``num_envs``. The obs/action *group keys* and the
``success`` signal differ across tasks; the constructor exposes ``obs_group``,
``image_keys``, ``state_keys`` and ``success_info_key`` so you can map your task
without editing this file.
"""

from __future__ import annotations

import contextlib
import logging
import os
import select
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from inspect_robots import (
    ActionSemantics,
    Box,
    CameraSpec,
    EmbodimentInfo,
    Observation,
    ObservationSpace,
    Scene,
    StateField,
    StateSpec,
    StepResult,
)
from inspect_robots.embodiment import (
    CAMERA_CALIBRATION,
    CARTESIAN_CONTROL,
    EEF_POSE_FEEDBACK,
    GRASP_TOOLS,
    METRIC_DEPTH,
    RGB,
)
from inspect_robots.spaces import CANONICAL_STATE_UNITS

if TYPE_CHECKING:
    from inspect_robots import Action

# Isaac Lab simulators expose a privileged success oracle, are resettable and
# seedable, and can render — and they do NOT declare self_paced: they step as
# fast as the GPU allows, and the rollout adds no wall-clock pacing of its own,
# so evaluation runs at full sim speed rather than being throttled to real time.
_DEFAULT_CAPABILITIES = frozenset({"seedable", "resettable", "privileged_success", "renderable"})

# Franka Panda 7-DoF joint limits (rad), in joint order. These become the action
# box's finite low/high bounds so the agent policy's absolute-target
# interpolation has a correct per-dimension range. The trailing gripper command
# (the 8th action dim) is the open fraction over [0, 1]: below 0.5 closes, at or
# above 0.5 opens. Isaac's own binary action term keys off the sign instead, so
# step() converts the fraction to -1 (close) / +1 (open).
_FRANKA_JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (-2.897, 2.897),  # panda_joint1
    (-1.763, 1.763),  # panda_joint2
    (-2.897, 2.897),  # panda_joint3
    (-3.072, -0.070),  # panda_joint4
    (-2.897, 2.897),  # panda_joint5
    (-0.018, 3.753),  # panda_joint6
    (-2.897, 2.897),  # panda_joint7
)
# Franka Panda finger joints span [0, 0.04] m; the open width normalizes the
# gripper reading to a [0, 1] fraction aligned with the gripper command.
_FRANKA_GRIPPER_OPEN = 0.04
# Open fraction at or below which the binary gripper closes.
_GRIPPER_CLOSE_THRESHOLD = 0.5

# eef_abs mode: workspace bounds for the commanded end-effector point [x, y, z]
# in metres (robot-base frame), the grasp yaw about world +z in radians, the
# grasp pitch about world +y in radians, plus the binary gripper open fraction.
# The yaw dim lets the policy rotate the jaws to match the cube's in-image
# orientation; a frozen world-axis jaw direction grasps a yawed cube across its
# diagonal and slips on lift. The pitch dim tilts the held object: the hand's
# down axis lands on (-sin pitch, 0, -cos pitch), so a positive pitch swings it
# toward world -x and a negative pitch toward world +x. A cup picked UPRIGHT by a
# side grasp keeps its axis fixed in the tool frame, so its mouth direction is
# (cos pitch, 0, -sin pitch): upright at -1.57, level toward +x at 0, and only
# past +1.6 down-and--x. (A top-down grasp instead leaves the mouth on the hand's
# up axis, (sin pitch, 0, cos pitch).) The sign of the pitch therefore decides
# which side the water lands on; getting that backwards put the bowl behind the
# pour in three dead runs.
_EEF_WORKSPACE_LIMITS: tuple[tuple[float, float], ...] = (
    (0.15, 0.75),  # x: reach in front of the arm
    (-0.45, 0.45),  # y: lateral sweep over the table
    (0.0, 0.6),  # z: table top to well above the workspace
    # yaw: jaw rotation about world +z (rad). This is the POUR roll, so its ceiling is
    # 1.75 and not a quarter turn: the loaded pitch walls at -0.45 rad (run11, 2026-12-01)
    # and the roll is the only dim that still lays the cup over, which it has to do to
    # ~68 deg (1.5 rad) and may later want more. The governor's own bound is 1.65
    # (grasp_fsm.YAW_LIMIT) and j7 travels to +-2.897, so this range is None of them
    # binding by accident: it is deliberately looser than the governor, never in front
    # of it, or the pre-check would accept a yaw the action space quietly truncates.
    (-np.pi / 2 - 0.18, np.pi / 2 + 0.18),  # yaw: jaw rotation about world +z (rad)
    # pitch: tilt about world +y (rad); 0 = upright top-down. Both signs are open
    # because the approach direction is chosen with the same number: a side grasp
    # at -pi/2 comes in along world +x, at +pi/2 along -x. The ceilings are past
    # 180 deg on purpose: rigid contents (a cup of balls) only leave once the
    # mouth points BELOW horizontal, and the readback trails the command by ~0.15.
    (-2.2, 2.2),
)
# Per-control-step change caps (m / rad / fraction) for the eef dims. These decide how
# many env steps one move_to interpolation plays, and must be SMALL enough that
# the differential-IK controller actually converges during the move. Measured on
# the 2026-11-12 run: the arm converges ~4 cm/s. x/y keep 0.003 m/step (~6 cm/s)
# for cheap horizontal travel, but z is capped at 0.002 m/step (~4 cm/s @20 Hz):
# commanding a lift faster than the IK converges leaves a transient pose error
# that pries a held cube out of the pads (the 2026-11-12 lift-drop). A 4 cm/step
# cap (the first attempt) made moves play in 1-5 steps and the readback lag the
# setpoint by several cm, which sent the LLM into a "re-command -> re-lag" loop.
# A full gripper open/close sweep needs ~80 steps.
#
# YAW was the last dim still carrying an uncalibrated cap, and at 0.05 rad/step it
# was ~4x too fast. The probe of 2026-12-02 (bare hand, pitch -1.25, x=0.62,
# z=0.225) needed the full 40-step settle before the measured yaw stopped moving,
# which fits a controller that eats ~14% of the remaining yaw error per step. A
# move_to that sizes its chunk from 0.05 therefore plays a 0.25 rad turn in 5 steps
# and lands half way; run17 shows exactly that - every "readback + 0.25" command
# advanced the wrist 0.12, so the model chased its own tail for 40 steps and only
# reached 1.15 of the 1.35 it asked for. At 0.0125 the same turn gets 20 steps,
# which is where the residual falls under 5%. The dim also runs out of joint travel
# before it runs out of torque: at this reach j5 sits on its +2.897 limit, so a yaw
# target is approached, never snapped to - do not read a settled gap as a failure.
_EEF_MAX_STEP = (0.003, 0.003, 0.002, 0.0125, 0.05, 0.0125)
# Stack Franka tasks observe ``eef_pos`` at an ``ee_frame`` offset from the
# ``panda_hand`` body the IK action term commands (stack_env_cfg: hand + a
# [0, 0, 0.1034] offset in the hand frame). ``_install_ik_action`` gives the IK
# term the SAME offset, which makes Isaac interpret the action's xyz directly in
# that observed frame: the command must therefore carry no offset of its own.
_EE_FRAME_HAND_OFFSET = np.array([0.0, 0.0, 0.1034], dtype=np.float64)
# eef_abs grasp orientation: a true vertical top-down pose (hand +z pointing
# straight down at the table), as (x, y, z, w). Freezing the *reset* orientation
# instead left the wrist tilted, so low reaches sat near a singularity / joint
# limit: the DLS-IK stalled 2-3 cm short of the target and could not lift back
# up. A canonical top-down pose keeps low grasps well-conditioned. 180 deg about
# world x maps hand +z -> world -z and puts the jaw axis along world y at
# yaw=0; the policy's yaw dim then rotates the jaws about world +z.
_EEF_TOP_DOWN_QUAT_XYZW = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
# DLS damping for the eef_abs IK. The task default (0.01) is so small that near
# a singularity the weak-direction gain explodes and slams joints into their
# limits, leaving a persistent pose error. A larger lambda regularizes that
# without measurably slowing well-conditioned moves.
_EEF_IK_LAMBDA = 0.05

# The stock ground plane USD lives on NVIDIA's remote asset server
# (ISAAC_NUCLEUS_DIR -> AWS S3). When that host is unreachable, omni.client.stat
# blocks for many minutes inside scene creation (the 2026-11-12 startup hang).
# A local copy of the grid ships with the plugin so env startup stays offline;
# check_file_path() short-circuits on local files and never touches the network.
_LOCAL_GRID_USD = (
    Path(__file__).resolve().parents[2] / "assets" / "grid" / "default_environment.usd"
)

# --------------------------------------------------------------------------- #
# Camera rig for the vision-LLM grasp runs.
#
# ``base_rgb`` is the original table-view camera, kept unchanged so earlier runs
# stay comparable. ``base_depth`` is the SAME sensor's depth output: one
# CameraCfg carrying two data types, wired to two observation terms, so no
# second physical camera is spawned. ``near_rgb`` is a fixed close-range view
# for fine alignment at grasp height.
#
# These poses are calibration constants, not simulator state. The extrinsics
# used for back-projection are read back from the sensor itself (``pos_w`` /
# ``quat_w_ros``), so no hand-rolled convention conversion can flip an axis.
# --------------------------------------------------------------------------- #
_CAMERA_RIG: dict[str, dict[str, Any]] = {
    "base_rgb": {
        "pos": (1.0, 0.0, 0.4),
        "rot": (-0.61237, -0.61237, 0.35355, 0.35355),
        "clipping_range": (0.1, 2.0),
        "focal_length": 24.0,
        "horizontal_aperture": 20.955,
    },
    "near_rgb": {
        # Stage A probe (logs/probe_v2.log): with the shared orientation the
        # optical axis meets the table at x = pos_x - 1.732 * (pos_z - 0.02), so
        # this pose aims at the cube cluster (x ~ 0.51). Swept 0.81/0.86/0.92/0.99
        # over four seeds: 0.81 clips the outer cubes, 0.99 adds no magnification
        # over the wide view; 0.86 keeps all three cubes framed with margin and
        # ~1.6x the wide view's pixel span.
        "pos": (0.86, 0.0, 0.225),
        "rot": (-0.61237, -0.61237, 0.35355, 0.35355),
        "clipping_range": (0.05, 1.0),
        "focal_length": 24.0,
        "horizontal_aperture": 20.955,
    },
}
# Names without an entry fall back to the original table view, so tasks and
# scripts declaring their own stream names keep working unchanged.
_DEFAULT_RIG = _CAMERA_RIG["base_rgb"]
# Depth streams: stream name -> (the RGB sensor it shares, near, far). The range
# is the display normalisation window (near = bright 255, far = dark 0); the raw
# metres are kept separately for RGB-D perception.
_DEPTH_STREAMS: dict[str, tuple[str, float, float]] = {
    "base_depth": ("base_rgb", 0.1, 2.0),
}
_DEPTH_DATA_TYPE = "distance_to_image_plane"

# Isaac Sim allows exactly ONE SimulationApp per process. Track it module-side so a
# second embodiment instance reuses the live app instead of launching a duplicate
# (which crashes) or leaking one. Cleared by close().
_ACTIVE_APP: Any | None = None

logger = logging.getLogger(__name__)


def _missing_isaac(exc: ImportError) -> RuntimeError:
    return RuntimeError(
        "Isaac Sim / Isaac Lab is not importable in this environment "
        f"({exc}). The inspect-robots-isaacsim adapter needs a working Isaac Lab "
        "install (NVIDIA Omniverse + GPU). Constructing the embodiment and "
        "reading .info work without it, but reset()/step() require it. "
        "See: https://isaac-sim.github.io/IsaacLab/"
    )


def _mapping_get(obj: Any, key: str) -> Any:
    """Read a field from a dict-like or attribute-style Isaac config."""
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _mapping_set(obj: Any, key: str, value: Any) -> None:
    """Write a field on a dict-like or attribute-style Isaac config."""
    if isinstance(obj, MutableMapping):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _disable_debug_vis(cfg: Any) -> None:
    """Recursively switch every ``debug_vis`` flag off on an Isaac Lab env cfg.

    Debug-visualization markers exist for a human watching a viewport — a
    headless eval has none. Spawning their prototype prims also drags in the
    shader/material machinery (``Sdr.Registry()`` / MDL discovery), which can
    hang env creation outright on hosts whose render stack is unhealthy
    (observed live: a missing ``libGLU.so.1`` killed ``omni.iray.libs`` and
    the marker's preview-surface material spun forever). Never creating the
    markers is both faster and more robust.
    """
    seen: set[int] = set()
    stack: list[Any] = [cfg]
    while stack:
        obj = stack.pop()
        if id(obj) in seen or isinstance(obj, type):
            continue
        seen.add(id(obj))
        if isinstance(obj, dict):
            stack.extend(obj.values())
            continue
        if isinstance(obj, (list, tuple, set)):
            stack.extend(obj)
            continue
        obj_vars = getattr(obj, "__dict__", None)
        if obj_vars is None:
            continue
        for key, value in obj_vars.items():
            if key == "debug_vis" and value is True:
                obj.debug_vis = False
            elif isinstance(value, (dict, list, tuple, set)) or hasattr(value, "__dict__"):
                stack.append(value)


def _request_named_obs_terms(env_cfg: Any, obs_group: str) -> None:
    """Ask Isaac Lab to keep the observation group as a named dict.

    Manager-based envs concatenate a group's terms into one flat tensor by
    default (``concatenate_terms=True``), which would leave ``_to_observation``
    with nothing to map onto the adapter's *named* state fields — policies
    would see an empty ``Observation.state``. The adapter's contract is named
    proprioception, so request named terms.
    """
    groups = getattr(env_cfg, "observations", None)
    group_cfg = getattr(groups, obs_group, None)
    if group_cfg is not None and hasattr(group_cfg, "concatenate_terms"):
        group_cfg.concatenate_terms = False
    else:
        # Without named terms the group arrives as one flat tensor and
        # _to_observation maps nothing -> policies see an empty state.
        logger.warning(
            "could not request named observation terms for group %r "
            "(missing group or no concatenate_terms attribute); "
            "Observation.state may be empty",
            obs_group,
        )


def _default_state_fields(num_arm_joints: int) -> tuple[StateField, ...]:
    """Canonical proprioception for a Franka-like arm (keys/units from Inspect Robots)."""

    def unit(key: str) -> str:
        return CANONICAL_STATE_UNITS.get(key, "")

    return (
        # The action is num_arm_joints arm joints + 1 gripper command, so the
        # canonical joint_pos reference carries the gripper as its final dim.
        # This is the single (action_dim,) state field the agent policy's
        # absolute-target move tool needs to locate its reference.
        StateField("joint_pos", (num_arm_joints + 1,), unit("joint_pos")),
        StateField("joint_vel", (num_arm_joints,), unit("joint_vel")),
        StateField("eef_pos", (3,), unit("eef_pos")),
        StateField("eef_quat", (4,), unit("eef_quat")),
        StateField("gripper", (1,), unit("gripper")),
    )


def _eef_state_fields() -> tuple[StateField, ...]:
    """Proprioception for eef_abs mode: one combined reference field.

    ``eef`` mirrors the action layout ``[x, y, z, yaw, pitch, gripper_fraction]`` and is
    the single shape-matching field the agent policy's ``move_to`` tool locates.
    The raw finger pair stays available as ``gripper`` for grasp verification.
    There is deliberately no ``eef_quat``: orientation is controller-held (top
    down + the commanded yaw), and a second shape-``(4,)`` field would make the
    move_to reference ambiguous.

    Only proprioception is exposed: a vision policy must estimate object poses
    from the camera, so privileged world-frame cube centroids are deliberately
    NOT part of the observation (feeding them would leak ground truth).
    """

    def unit(key: str) -> str:
        return CANONICAL_STATE_UNITS.get(key, "")

    return (
        StateField("eef", (6,), unit("eef_pos")),
        StateField("gripper", (1,), unit("gripper")),
    )


class IsaacSimEmbodiment:
    """Wrap an Isaac Lab gym task as a Inspect Robots :class:`~inspect_robots.Embodiment`.

    Parameters
    ----------
    task_id:
        The Isaac Lab / gymnasium task id, e.g. ``"Isaac-Lift-Cube-Franka-v0"``.
    num_arm_joints:
        Number of actuated arm joints (Franka Panda = 7). ``joint_pos`` mode
        only: the action is ``num_arm_joints`` joint targets plus one binary
        gripper command, so the action dimension is ``num_arm_joints + 1``.
    action_mode:
        ``"joint_pos"`` (default) commands absolute joint targets; ``"eef_abs"``
        commands absolute Cartesian end-effector targets
        ``[x, y, z, yaw, pitch, gripper]``. Yaw uses the shortest angular path and
        pitch remains linear. The IK commands the ``ee_frame`` point (the
        ``panda_hand`` body plus the ``body_offset`` installed by
        ``_install_ik_action``) with orientation ``Ry(pitch) @ Rz(yaw)`` applied
        to a vertical top-down grasp pose, so the commanded x/y/z is the same
        frame the observations report.
    eef_joint_names:
        Explicit arm joint names or patterns for ``eef_abs`` tasks whose arm
        action uses an ambiguous wildcard. Required only when the task's
        ``arm_action.joint_names`` is missing or ``[".*"]``.
    cameras:
        Camera streams the task renders, as ``(name, height, width[, channels])``
        tuples. Match the names your policy requires (Inspect Robots remaps if needed).
    headless / device:
        Forwarded to Isaac's ``AppLauncher`` / env. ``headless=True`` is required
        on machines without a display (the usual eval box).
    obs_group / image_keys / state_keys / success_info_key:
        How to read the task's observation dict and success flag (see module docs).
    terminated_implies_success:
        If True, falls back to treating 'terminated' as success when the task
        info dictionary does not contain the success key. If False (default), missing
        success keys will log a warning and evaluate to False.
    name / supported_setups / supported_target_kinds:
        Surfaced on ``EmbodimentInfo`` for logging and R7 scene-realizability
        checks. Empty ``supported_*`` means "unconstrained".
    record_video / video_out / video_fps:
        When ``record_video`` is True, the active Kit viewport is captured to a
        PNG sequence during ``step()`` and encoded to ``video_out`` (an MP4) on
        ``close()``. Capturing reads the viewport pixels directly (no window
        chrome), so the video is the rendered 3D scene at the viewport's native
        resolution. Requires a visible viewport (``headless=False``); otherwise
        a warning is logged and recording is skipped.
    record_camera / camera_video_out:
        When ``record_camera`` is True, the task's rendered camera frames (the
        same images a vision policy reads) are saved to a PNG sequence during
        ``step()`` and encoded to ``camera_video_out`` (an MP4) on ``close()``.
        This records the pure camera view at full frame, independent of any GUI
        window, so it works headless too and never captures window chrome.
    camera_rig_overrides:
        Per-camera overrides merged over ``_CAMERA_RIG`` when sensors are injected.
        Keys name physical sensors; values may replace pose or lens fields. An empty
        mapping keeps every task on the shared defaults, while a task can move only
        its close-up camera without changing RGB-D calibration for other streams.
    viewport_view / viewport_zoom:
        Framing for the human-facing Kit viewport (the GUI window and
        ``video_out``; never a policy sensor). Isaac opens that camera ~10 m up
        the world diagonal, so the whole table is a speck and every global view
        has to be zoomed by hand. ``viewport_view`` is the world point to centre
        on and ``viewport_zoom`` the factor by which the eye-to-target distance
        shrinks (0.3 = three times closer); the camera's own direction is
        preserved, so the angle the user left it at survives and only the
        distance and the centre change. ``viewport_view=None`` (default) keeps
        Isaac's framing untouched.
    env_factory:
        Optional callable that builds the environment instead of
        ``gym.make(task_id, cfg=...)``. It runs after the Isaac app boots and is
        called once; the object it returns must provide ``reset``, ``step``,
        ``close`` and ``unwrapped.scene``. This is how a robot that cannot be
        expressed as an Isaac Lab task (the r1: 16 joints, two arms, its own
        link names) plugs in without teaching the shared adapter about it. When
        ``None`` (default) the stock task_id path is taken and every existing
        run is unchanged.
    depth_streams:
        Depth stream name -> ``(source sensor, near, far)``. A stream shares the
        listed RGB sensor's camera (one ``CameraCfg``, two data types) and its
        ``near``/``far`` window only scales the display copy; raw metres are
        kept for RGB-D perception. Defaults to the stock ``base_depth`` entry.
        Pass the robot's own stream names to expose metric depth for a task
        whose cameras are not named ``base_*``.
    eef_workspace_limits:
        Per-dimension ``[x, y, z, yaw, pitch]`` bounds for ``eef_abs`` mode, in
        metres/radians. Defaults to the Franka workspace, whose table is at
        ``z = 0``. A rig whose table is at ``z = 0.867`` (the r1) must widen
        the z range or ``move_to`` clamps every grasp target below the table.
    """

    def __init__(
        self,
        task_id: str = "Isaac-Lift-Cube-Franka-v0",
        *,
        num_arm_joints: int = 7,
        action_mode: str = "joint_pos",
        eef_joint_names: Sequence[str] | None = None,
        cameras: Sequence[tuple[str, int, int] | tuple[str, int, int, int]] = (
            ("base_rgb", 224, 224, 3),
        ),
        control_hz: float = 30.0,
        headless: bool = True,
        device: str = "cuda:0",
        obs_group: str = "policy",
        image_keys: Mapping[str, str] | None = None,
        state_keys: Mapping[str, str] | None = None,
        success_info_key: str = "success",
        terminated_implies_success: bool = False,
        name: str = "isaacsim",
        supported_setups: Sequence[str] = (),
        supported_target_kinds: Sequence[str] = (),
        record_video: bool = False,
        video_out: str = "logs/isaac_run.mp4",
        episode_length_s: float = 40.0,
        video_fps: int = 15,
        record_camera: bool = False,
        camera_video_out: str = "logs/cam_run.mp4",
        camera_record_name: str | None = None,
        camera_rig_overrides: Mapping[str, Mapping[str, Any]] | None = None,
        viewport_view: tuple[float, float, float] | None = None,
        viewport_zoom: float = 0.3,
        servo_skill: bool = False,
        perception_mode: str = "cube",
        servo_roi: tuple[float, float, float, float] | None = None,
        servo_workspace: tuple[float, float, float, float] | None = None,
        servo_table_z: float = 0.0,
        servo_z_max: float | None = None,
        scene_hook: Callable[[Any], None] | None = None,
        env_factory: Callable[[], Any] | None = None,
        depth_streams: Mapping[str, tuple[str, float, float]] | None = None,
        eef_workspace_limits: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        if num_arm_joints < 1:
            raise ValueError("num_arm_joints must be >= 1")
        if action_mode not in ("joint_pos", "eef_abs"):
            raise ValueError(f"action_mode must be 'joint_pos' or 'eef_abs', got {action_mode!r}")
        if perception_mode not in ("cube", "object"):
            raise ValueError(f"perception_mode must be 'cube' or 'object', got {perception_mode!r}")

        self.task_id = task_id
        self.num_arm_joints = num_arm_joints
        self._action_mode = action_mode
        self.eef_joint_names = (
            tuple(str(name) for name in eef_joint_names) if eef_joint_names is not None else None
        )
        self.headless = headless
        self.device = device
        self.obs_group = obs_group
        # Map Inspect Robots obs keys -> the task's raw dict keys. Identity by default.
        self.image_keys = dict(image_keys or {})
        self.state_keys = dict(state_keys or {})
        self.success_info_key = success_info_key
        self.terminated_implies_success = terminated_implies_success

        # Video recording (方案A): capture the Kit viewport pixels directly
        # inside the sim step loop, then encode to MP4 on close(). All capture
        # calls run on the main thread (same as env.step) because Kit's render
        # API is not thread-safe.
        self._record_video = record_video
        self._video_out = video_out
        self._video_fps = max(1, int(video_fps))
        self._episode_length_s = max(5.0, float(episode_length_s))
        self._viewport: Any | None = None
        # Viewport framing, applied once the viewport exists (see _apply_viewport_view).
        self._viewport_view = (
            None if viewport_view is None else tuple(float(v) for v in viewport_view)
        )
        self._viewport_zoom = min(1.0, max(0.02, float(viewport_zoom)))
        self._view_applied = False
        self._view_tries = 0
        self._frames_dir: Path | None = None
        self._frame_index = 0  # counts every env step
        self._capture_count = 0  # counts only captured frames (for sequential filenames)
        self._capture_interval = 1  # set in _ensure_env once control_hz is known

        # Camera recording (相机直录): save the task's rendered camera frames
        # directly to disk, so the video is the pure camera view at full frame —
        # no GUI, no window chrome, and works headless.
        self._record_camera = record_camera
        self._camera_video_out = camera_video_out
        self._cam_frames_dir: Path | None = None
        self._cam_frame_index = 0  # counts every env step
        self._cam_capture_count = 0  # counts only captured frames
        self._cam_capture_interval = 1  # set in _ensure_env once control_hz is known
        # Which declared stream the camera video records; None = the first one.
        self._camera_record_name = camera_record_name
        # Copy both levels: callers may reuse their config, and injection must never
        # mutate the shared rig that later cube/mug runs depend on.
        self._camera_rig_overrides = {
            name: dict(rig) for name, rig in (camera_rig_overrides or {}).items()
        }
        # RGB-D perception: raw metric depth per stream, kept before the display
        # normalisation, plus the lazily-built perception object. The cameras are
        # fixed, so its calibration is read once and reused.
        self._last_depth: dict[str, np.ndarray] = {}
        self._rgbd: Any | None = None
        # Target cube colour for the RGB-D segmentation and readout text. The
        # plain adapter defaults to the stock scene's red block; a subclass
        # (GovernedEmbodiment) sets it from its target_cube before the first
        # observation builds the perception object.
        self.cube_color = "red"
        # Optional visual-servo grasp skill (general-grasp direction). Off by
        # default so the cube runs are unchanged; when on, contribute_tools
        # exposes a ``servo_grasp`` tool the LLM can call. The perception/skill
        # objects are built lazily on the first call, once calibration is up.
        self._servo_skill = servo_skill
        self._servo_perception: Any | None = None
        self._servo_skill_obj: Any | None = None
        # General-grasp perception: "cube" keeps the colour-specialised RGB-D
        # readout (default, cube runs unchanged); "object" swaps in the depth-
        # foreground ObjectPerception. servo_roi / servo_table_z narrow that
        # foreground to the object area and away from the arm. scene_hook is an
        # optional env_cfg customiser (e.g. swap a cube for a mug) applied before
        # the env is built; None leaves the stock task scene untouched.
        self._perception_mode = perception_mode
        self._servo_roi = servo_roi
        # Hard reachability bound for the model-facing ``set_roi`` tool: the
        # search window may move but never outside this rectangle (the arm could
        # not reach a target there anyway). ``None`` leaves ``set_roi`` unbounded
        # within the frame. This keeps the physical guardrail in code while the
        # *where to look* decision is the model's.
        self._servo_workspace = servo_workspace
        self._servo_table_z = servo_table_z
        # Upper height cut for the same foreground: the wrist and arm column are
        # tall, non-object foreground, and in a top-down view they weld every
        # object behind them into one oversized blob. Ignoring anything above
        # ``servo_z_max`` removes the arm from the enumeration without touching
        # the short props on the table. ``None`` keeps the historic behaviour.
        self._servo_z_max = servo_z_max
        self._scene_hook = scene_hook
        # Alternative environment builder (None = the stock gym task path). It
        # is called once, after the app boots, and must return an object with
        # reset/step/close/unwrapped.scene - the whole interface this adapter
        # uses. Keeping the hook here instead of forking the adapter is what
        # lets the r1 share the observation, video and scoring paths.
        self._env_factory = env_factory
        # Depth streams are per-embodiment: the stock Franka rig calls its
        # stream base_depth, while the r1 cameras have their own names. Copy so
        # callers can reuse a mapping without mutation leaking across runs.
        self._depth_streams: dict[str, tuple[str, float, float]] = dict(
            _DEPTH_STREAMS if depth_streams is None else depth_streams
        )
        # The stock bounds assume the Franka table is at z=0. A rig with a
        # table at 0.867 m supplies its own, or every move_to clamps the target
        # below the table (the first r1 LLM run did exactly that and dove the
        # arm 13 cm before giving up).
        limits = tuple(
            _EEF_WORKSPACE_LIMITS if eef_workspace_limits is None else eef_workspace_limits
        )
        if len(limits) != len(_EEF_WORKSPACE_LIMITS):
            raise ValueError(
                f"eef_workspace_limits must have {len(_EEF_WORKSPACE_LIMITS)} "
                f"(x, y, z, yaw, pitch) entries, got {len(limits)}"
            )
        self._eef_workspace_limits = limits
        # Extra sensing producers (grasp networks, VLA experts) registered via
        # :meth:`add_sensing_extension`; each contributes descriptive lines to
        # the object-mode readout without touching this module's perception.
        self._sensing_extensions: list[Any] = []

        camera_specs = tuple(CameraSpec(c[0], c[1], c[2], *(c[3:] or (3,))) for c in cameras)
        # Rendering is off by default in headless Isaac Sim, so tasks that own a
        # camera sensor return black/empty frames unless the app is launched with
        # camera rendering enabled. Ask for it whenever the task renders cameras.
        self._enable_cameras = bool(camera_specs)
        fields: tuple[StateField, ...]
        dim_labels: tuple[str, ...]
        if self._action_mode == "eef_abs":
            # Absolute end-effector control: 3 Cartesian dims + grasp yaw/pitch
            # + binary gripper. The declared max_step caps set how many env steps
            # one move_to interpolation plays (about 4 steps per 15 cm of
            # travel, ~50 for a full gripper sweep), keeping the budget comfortable.
            action_dim = len(self._eef_workspace_limits) + 1
            action_low = np.asarray(
                [lo for lo, _ in self._eef_workspace_limits] + [0.0], dtype=np.float32
            )
            action_high = np.asarray(
                [hi for _, hi in self._eef_workspace_limits] + [1.0], dtype=np.float32
            )
            dim_labels = ("x", "y", "z", "yaw", "pitch", "gripper")
            semantics = ActionSemantics(
                control_mode="eef_abs_pose",
                rotation_repr="yaw_pitch",
                gripper="binary",
                frame="base",
                dim_labels=dim_labels,
                max_step=_EEF_MAX_STEP,
            )
            fields = _eef_state_fields()
        else:
            # Joint-position control: num_arm_joints arm joints + binary gripper.
            action_dim = num_arm_joints + 1

            # Finite action bounds: the agent policy interpolates absolute targets
            # against this range, so it must be finite and cover the arm's motion.
            if num_arm_joints == len(_FRANKA_JOINT_LIMITS):
                arm_low = [lo for lo, _ in _FRANKA_JOINT_LIMITS]
                arm_high = [hi for _, hi in _FRANKA_JOINT_LIMITS]
            else:
                arm_low = [-2.9] * num_arm_joints
                arm_high = [2.9] * num_arm_joints
            action_low = np.asarray([*arm_low, 0.0], dtype=np.float32)
            action_high = np.asarray([*arm_high, 1.0], dtype=np.float32)
            dim_labels = (*(f"j{i}" for i in range(num_arm_joints)), "gripper")
            semantics = ActionSemantics(
                control_mode="joint_pos",
                rotation_repr="none",
                gripper="binary",
                frame="base",
                dim_labels=dim_labels,
            )
            fields = _default_state_fields(num_arm_joints)

        capabilities = set(_DEFAULT_CAPABILITIES)
        if camera_specs:
            capabilities.add(RGB)
        camera_names = {camera.name for camera in camera_specs}
        if camera_names.intersection(self._depth_streams):
            capabilities.update((METRIC_DEPTH, CAMERA_CALIBRATION))
        if self._action_mode == "eef_abs":
            capabilities.update((EEF_POSE_FEEDBACK, CARTESIAN_CONTROL))
            if servo_skill and {METRIC_DEPTH, CAMERA_CALIBRATION} <= capabilities:
                capabilities.add(GRASP_TOOLS)

        self.info = EmbodimentInfo(
            name=name,
            action_space=Box(
                shape=(action_dim,),
                low=action_low,
                high=action_high,
                semantics=semantics,
            ),
            observation_space=ObservationSpace(
                cameras=camera_specs,
                state=StateSpec(fields=fields),
            ),
            control_hz=control_hz,
            is_simulated=True,
            capabilities=frozenset(capabilities),
            supported_setups=frozenset(supported_setups),
            supported_target_kinds=frozenset(supported_target_kinds),
        )

        # Lazily-initialised Isaac handles (None until first reset()).
        self._app: Any | None = None
        self._env: Any | None = None
        self._torch: Any | None = None
        # eef_abs mode: hand orientation (wxyz) frozen at reset so every IK
        # command holds the same fixed orientation.
        self._fixed_quat: np.ndarray | None = None
        # eef_abs mode: the gripper open fraction last COMMANDED (None until the
        # first step). The state slot echoes this rather than the measured finger
        # opening; see ``_eef_state``.
        self._grip_setpoint: float | None = None

    # ------------------------------------------------------------------ #
    # Lazy Isaac bring-up (app launch and env creation are separable so the
    # simulator boot can be validated independently of any task registry)
    # ------------------------------------------------------------------ #
    def _ensure_app(self) -> Any:
        """Launch the Isaac Sim ``SimulationApp`` on first use and return it.

        If another instance already launched the app this process, reuse it —
        Isaac Sim is a hard process singleton, so launching twice would crash.
        """
        global _ACTIVE_APP
        if self._app is not None:
            return self._app
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - exercised only without Isaac
            raise _missing_isaac(exc) from exc
        self._torch = torch

        if _ACTIVE_APP is not None:
            self._app = _ACTIVE_APP
            return self._app

        try:
            from isaaclab.app import AppLauncher
        except ImportError as exc:  # pragma: no cover - exercised only without Isaac
            raise _missing_isaac(exc) from exc
        if self.headless:
            self._app = AppLauncher(
                headless=True, device=self.device, enable_cameras=self._enable_cameras
            ).app
        else:
            # headless=False alone does not open a window: AppLauncher forces
            # headless unless a Kit visualizer is explicitly requested.
            self._app = AppLauncher(
                headless=False,
                device=self.device,
                enable_cameras=self._enable_cameras,
                visualizer="kit",
            ).app
        _ACTIVE_APP = self._app
        return self._app

    def _ensure_env(self) -> Any:
        """Build the gym env on first use (boots the app if needed)."""
        if self._env is not None:
            return self._env
        self._ensure_app()
        # A robot that cannot be expressed as an Isaac Lab task supplies its own
        # environment. The factory runs here, after the app exists and before
        # any task-id resolution, so the stock registry is never consulted.
        if self._env_factory is not None:
            self._env = self._env_factory()
            self._begin_recording()
            return self._env
        try:
            # Importing the tasks registers the gym ids; must happen AFTER the app boots.
            import gymnasium as gym
            import isaaclab_tasks  # noqa: F401  (registers Isaac-* gym ids)
            from isaaclab_tasks.utils import parse_env_cfg
        except ImportError as exc:
            raise _missing_isaac(exc) from exc

        # Isaac Lab envs take a mandatory cfg object (gym.make(task_id) alone
        # raises "missing 1 required positional argument: 'cfg'"); parse_env_cfg
        # is Isaac Lab's own task-id -> config resolution.
        env_cfg = parse_env_cfg(self.task_id, device=self.device, num_envs=1)
        self._localize_ground_plane(env_cfg)
        if self._scene_hook is not None:
            self._scene_hook(env_cfg)
        # The stack task times out at 30 s = 600 control steps, which silently
        # truncates the 800-step budget the agent prompt promises (observed
        # 2026-11-12: episode ended at 600 mid-retry). 40 s = 800 steps @20 Hz
        # by default; longer procedures (a pour run) raise episode_length_s.
        env_cfg.episode_length_s = self._episode_length_s
        if self.headless:
            _disable_debug_vis(env_cfg)
        _request_named_obs_terms(env_cfg, self.obs_group)
        self._inject_camera(env_cfg)
        if self._action_mode == "eef_abs":
            self._configure_eef_action(env_cfg)
        self._env = gym.make(self.task_id, cfg=env_cfg, render_mode="rgb_array")
        self._begin_recording()
        return self._env

    def _begin_recording(self) -> None:
        """Allocate the frame buffers both recording modes write into."""
        if self._record_video:
            # Approx frames-per-second the env renders: each env.step renders
            # one viewport frame, so control_hz steps/sec == control_hz rendered
            # fps. Capture every Nth step to hit the requested video fps.
            render_hz = self.info.control_hz if self.info.control_hz is not None else 30.0
            self._capture_interval = max(1, round(render_hz / self._video_fps))
            self._frames_dir = Path(tempfile.mkdtemp(prefix="isaac_viewport_frames_"))
            self._frame_index = 0
            self._capture_count = 0
        if self._record_camera:
            render_hz = self.info.control_hz if self.info.control_hz is not None else 30.0
            self._cam_capture_interval = max(1, round(render_hz / self._video_fps))
            self._cam_frames_dir = Path(tempfile.mkdtemp(prefix="isaac_camera_frames_"))
            self._cam_frame_index = 0
            self._cam_capture_count = 0

    def _localize_ground_plane(self, env_cfg: Any) -> None:
        """Point the ground plane at the bundled grid USD for offline startup.

        Tasks default to ``{ISAAC_NUCLEUS_DIR}/Environments/Grid/...`` which
        resolves to a remote server; a stalled link there hangs scene creation
        in omni.client.stat. Swapping in the local copy keeps the identical
        grid appearance without any network dependency. The stack task names
        the entity ``plane``; other tasks use ``ground``.
        """
        scene = getattr(env_cfg, "scene", None)
        if scene is None or not _LOCAL_GRID_USD.is_file():
            return
        for name in ("plane", "ground"):
            entity = getattr(scene, name, None)
            spawn = getattr(entity, "spawn", None)
            if spawn is not None and hasattr(spawn, "usd_path"):
                spawn.usd_path = str(_LOCAL_GRID_USD)

    def _configure_eef_action(self, env_cfg: Any) -> None:
        """Install or align the differential-IK action used by Cartesian mode.

        Existing IK actions keep their task-specific settings while their body,
        offset, scale and controller are aligned with this adapter. A joint action
        is replaced only when its arm joints are explicit, so IK never accidentally
        drives the fingers. The gripper action term is left untouched.
        """
        try:
            from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
            from isaaclab.envs.mdp.actions.actions_cfg import (
                DifferentialInverseKinematicsActionCfg,
            )
        except ImportError as exc:  # pragma: no cover - requires an Isaac install
            raise _missing_isaac(exc) from exc

        actions = _mapping_get(env_cfg, "actions")
        if actions is None:
            raise ValueError(
                f"task {self.task_id!r} has no actions config; Cartesian control "
                "needs an arm action term to replace"
            )
        existing = _mapping_get(actions, "arm_action")
        if existing is None:
            raise ValueError(
                f"task {self.task_id!r} has no arm_action; Cartesian control needs "
                "an arm action term to replace"
            )
        # Isaac Lab changed OffsetCfg.rot from wxyz to xyzw across versions.
        # Omitting rot lets each version use its own identity-quaternion default.
        offset = DifferentialInverseKinematicsActionCfg.OffsetCfg(
            pos=(0.0, 0.0, float(_EE_FRAME_HAND_OFFSET[2]))
        )
        if isinstance(existing, DifferentialInverseKinematicsActionCfg):
            _mapping_set(existing, "body_name", "panda_hand")
            _mapping_set(existing, "body_offset", offset)
            _mapping_set(existing, "scale", 1.0)
            controller = _mapping_get(existing, "controller")
            if controller is not None:
                _mapping_set(controller, "command_type", "pose")
                _mapping_set(controller, "use_relative_mode", False)
                _mapping_set(controller, "ik_method", "dls")
                params = dict(_mapping_get(controller, "ik_params") or {})
                params["lambda_val"] = _EEF_IK_LAMBDA
                _mapping_set(controller, "ik_params", params)
            return

        joint_names = list(self.eef_joint_names or _mapping_get(existing, "joint_names") or ())
        if not joint_names or joint_names == [".*"]:
            raise ValueError(
                "cannot infer which joints the Cartesian action term should drive: "
                "the task's arm action has no explicit joint_names. Pass "
                "eef_joint_names=('panda_joint.*',) (or the patterns for your arm)."
            )
        _mapping_set(
            actions,
            "arm_action",
            DifferentialInverseKinematicsActionCfg(
                asset_name=_mapping_get(existing, "asset_name") or "robot",
                joint_names=joint_names,
                body_name="panda_hand",
                body_offset=offset,
                controller=DifferentialIKControllerCfg(
                    command_type="pose",
                    use_relative_mode=False,
                    ik_method="dls",
                    ik_params={"lambda_val": _EEF_IK_LAMBDA},
                ),
                scale=1.0,
            ),
        )

    def _inject_camera(self, env_cfg: Any) -> None:
        """Inject every declared camera stream when the task declares none.

        Joint-position tasks like ``Isaac-Stack-Cube-Franka-v0`` ship without a
        camera sensor, which would leave a vision policy blind. Each declared
        stream becomes one observation term in the policy group. A depth stream
        shares its RGB sensor (one ``CameraCfg``, two data types) instead of
        spawning a second physical camera at the same pose.
        """
        if getattr(env_cfg, "image_obs_list", None):
            return  # task already renders cameras
        cams = self.info.observation_space.cameras
        if not cams:
            return

        import isaaclab.sim as sim_utils
        from isaaclab.envs.mdp.observations import image as image_fn
        from isaaclab.managers import ObservationTermCfg as ObsTerm
        from isaaclab.managers import SceneEntityCfg
        from isaaclab.sensors import CameraCfg

        # First pass: which physical sensors are needed, and which data types
        # each must render. A depth stream pulls its source sensor in even when
        # that sensor's own RGB stream was not declared.
        sensors: dict[str, list[str]] = {}
        resolutions: dict[str, tuple[int, int]] = {}
        for cam in cams:
            resolutions[cam.name] = (cam.height, cam.width)
            depth = self._depth_streams.get(cam.name)
            source, data_type = (depth[0], _DEPTH_DATA_TYPE) if depth else (cam.name, "rgb")
            resolutions.setdefault(source, (cam.height, cam.width))
            types = sensors.setdefault(source, [])
            if data_type not in types:
                types.append(data_type)

        for name, types in sensors.items():
            rig = {
                **_CAMERA_RIG.get(name, _DEFAULT_RIG),
                **self._camera_rig_overrides.get(name, {}),
            }
            height, width = resolutions[name]
            setattr(
                env_cfg.scene,
                name,
                CameraCfg(
                    prim_path="{ENV_REGEX_NS}/" + name,
                    update_period=0.0,
                    height=height,
                    width=width,
                    # rgb first so the render order stays deterministic.
                    data_types=sorted(types, key=lambda t: t != "rgb"),
                    spawn=sim_utils.PinholeCameraCfg(
                        focal_length=rig["focal_length"],
                        focus_distance=400.0,
                        horizontal_aperture=rig["horizontal_aperture"],
                        clipping_range=rig["clipping_range"],
                    ),
                    offset=CameraCfg.OffsetCfg(
                        pos=rig["pos"],
                        rot=rig["rot"],
                        convention="ros",
                    ),
                ),
            )

        # Second pass: one observation term per declared stream, named after the
        # stream so _to_observation reads it without an image_keys remap.
        group = getattr(env_cfg.observations, self.obs_group)
        for cam in cams:
            depth = self._depth_streams.get(cam.name)
            source, data_type = (depth[0], _DEPTH_DATA_TYPE) if depth else (cam.name, "rgb")
            setattr(
                group,
                cam.name,
                ObsTerm(
                    func=image_fn,
                    params={
                        "sensor_cfg": SceneEntityCfg(source),
                        "data_type": data_type,
                        "normalize": False,
                    },
                ),
            )
        # Re-render after reset so the first frame reflects the reset pose.
        env_cfg.num_rerenders_on_reset = 3

    # ------------------------------------------------------------------ #
    # Viewport video recording (方案A): capture the rendered 3D scene from
    # the active Kit viewport, not the OS window, so the MP4 has no chrome.
    # ------------------------------------------------------------------ #
    def _ensure_viewport(self, warn: bool = True) -> None:
        """Grab the active Kit viewport once recording starts.

        The viewport may not exist the instant the env is created (the Kit UI
        finishes initializing after the first few app updates), so this is
        called lazily from ``_capture_frame`` rather than from ``_ensure_env``.
        If no viewport is ever found, recording is skipped with a warning.
        ``warn=False`` is for the framing path, which is a nicety and must not
        announce itself as a recording failure on a headless run.
        """
        if self._viewport is not None:
            return
        try:
            from omni.kit.viewport.utility import get_active_viewport

            self._viewport = get_active_viewport()
        except Exception as exc:  # pragma: no cover - Isaac-only path
            logger.warning("could not access the viewport utility (%s); skipping recording", exc)
            self._viewport = None
        if self._viewport is None and not getattr(self, "_warned_no_viewport", False):
            if warn:
                self._warned_no_viewport = True
                logger.warning(
                    "no active viewport found; video recording is disabled. "
                    "Run with headless=False (and visualizer='kit') for a viewport."
                )
            return
        self._apply_viewport_view()

    def _apply_viewport_view(self) -> None:
        """Dolly the Kit viewport camera in toward the action, keeping its angle.

        Isaac's startup viewport sits ~10 m out along the world diagonal, which
        puts the whole table and arm inside a tenth of the frame - so the global
        view (the GUI, and therefore ``video_out`` too) needs a manual zoom on
        every single run. This reads where that camera already is, and puts it
        back on the same sight line at ``viewport_zoom`` of the distance, looking
        at ``viewport_view`` instead of the world origin. Nothing about the
        direction is invented, so a view the user nudged by hand survives.

        Only the GUI camera is touched; the task's USD sensors are separate
        prims, so no observation, and no policy input, can change here. Failure
        is a shrug: the run keeps Isaac's own framing.
        """
        if self._view_applied or self._viewport_view is None or self._viewport is None:
            return
        if self._view_tries >= 3:
            self._viewport_view = None
            return
        self._view_tries += 1
        try:
            from omni.kit.viewport.utility.camera_state import ViewportCameraState
            from pxr import Gf
        except Exception as exc:  # pragma: no cover - Isaac-only path
            logger.warning("viewport camera state is unreachable (%s); keeping Isaac's view", exc)
            self._viewport_view = None
            return
        try:
            state = ViewportCameraState(viewport=self._viewport)
            centre = Gf.Vec3d(*self._viewport_view)
            eye = Gf.Vec3d(state.position_world)
            target = Gf.Vec3d(state.target_world)
            offset = (eye - target) * self._viewport_zoom
            if offset.GetLength() < 1e-6:  # an orthographic / parked camera
                raise ValueError(f"degenerate viewport sight line: eye={eye}, target={target}")
            state.set_position_world(centre + offset, rotate=True)
            state.set_target_world(centre, rotate=True)
        except Exception as exc:  # pragma: no cover - Isaac-only path
            logger.warning("could not reframe the viewport (%s); keeping Isaac's view", exc)
            return
        self._view_applied = True
        logger.info(
            "viewport framed on %s at %.2f m (was %.2f m)",
            tuple(self._viewport_view),
            offset.GetLength(),
            (eye - target).GetLength(),
        )

    def _capture_frame(self) -> None:
        """Schedule one viewport capture every ``_capture_interval`` steps.

        ``capture_viewport_to_file`` is async: it schedules the capture for the
        next rendered frame and returns immediately. Because each ``env.step``
        renders a frame, scheduled captures are flushed as the rollout
        continues; ``_finalize_video`` pumps the app a few extra times at the
        end so the last scheduled frames land on disk before ffmpeg runs.
        """
        if self._frames_dir is None:
            return
        should_capture = self._frame_index % self._capture_interval == 0
        self._frame_index += 1
        if not should_capture:
            return
        self._ensure_viewport()
        if self._viewport is None:
            return
        try:
            from omni.kit.viewport.utility import capture_viewport_to_file

            frame_path = self._frames_dir / f"frame_{self._capture_count:06d}.png"
            capture_viewport_to_file(self._viewport, str(frame_path))
            self._capture_count += 1
        except Exception as exc:  # pragma: no cover - Isaac-only path
            logger.warning("viewport capture failed: %s", exc)

    def _capture_camera_frame(self, obs: Any) -> None:
        """Save one camera frame every ``_cam_capture_interval`` steps.

        ``camera_record_name`` picks which declared stream to record; ``None``
        keeps the original behaviour of recording the first one. Reads the
        rendered camera image straight from the gym observation dict (the same
        array ``_to_observation`` maps), so no viewport or GUI is involved.
        Frames land in ``_cam_frames_dir`` as ``frame_%06d.png`` and are encoded
        to ``camera_video_out`` by ``_finalize_camera_video``.
        """
        if self._cam_frames_dir is None:
            return
        should_capture = self._cam_frame_index % self._cam_capture_interval == 0
        self._cam_frame_index += 1
        if not should_capture:
            return
        group = obs[self.obs_group] if isinstance(obs, Mapping) and self.obs_group in obs else obs
        if not isinstance(group, Mapping):
            return
        for cam in self.info.observation_space.cameras:
            if self._camera_record_name is not None and cam.name != self._camera_record_name:
                continue
            key = self.image_keys.get(cam.name, cam.name)
            if key not in group:
                continue
            depth = self._depth_streams.get(cam.name)
            frame = (
                _to_depth_image(group[key], depth[1], depth[2])
                if depth is not None
                else _to_image(group[key])
            )
            if frame.ndim != 3 or frame.shape[-1] not in (1, 3, 4):
                continue
            # PIL wants (H, W) for grayscale, not (H, W, 1): fromarray raises on
            # the trailing singleton, which would silently record no frames.
            if frame.shape[-1] == 1:
                frame = frame[:, :, 0]
            try:
                from PIL import Image

                Image.fromarray(frame).save(
                    self._cam_frames_dir / f"frame_{self._cam_capture_count:06d}.png"
                )
            except Exception as exc:  # pragma: no cover - Isaac-only path
                logger.warning("camera frame save failed: %s", exc)
                return
            self._cam_capture_count += 1
            break

    def _finalize_video(self) -> None:
        """Flush pending captures and encode the PNG sequence to an MP4."""
        frames_dir = self._frames_dir
        if frames_dir is None:
            return
        # Flush the last couple of async viewport captures. Keep this small:
        # app.update() drives the Kit render loop, which can stall on an
        # unhealthy GUI, and a long pump here blocks video encoding entirely.
        if self._app is not None:
            try:
                for _ in range(2):
                    self._app.update()
            except Exception:  # pragma: no cover - Isaac-only path
                pass
        # Encode via the same robust helper as the camera video: it runs the
        # system ffmpeg by absolute path with a clean dynamic-linker environment
        # (Isaac rewrites LD_LIBRARY_PATH/PATH in-process, which otherwise makes
        # `shutil.which("ffmpeg")` resolve to a build lacking libx264/crf).
        ok, count = _encode_frames(frames_dir, self._video_out, self._video_fps)
        print(
            f"[video] finalize viewport: ok={ok} count={count} out={self._video_out}",
            flush=True,
        )
        if ok:
            logger.info("viewport video written to %s", self._video_out)
        elif count == 0:
            logger.warning("no viewport frames were captured; skipping video encoding")
        else:
            logger.warning("failed to encode %d viewport frames to %s", count, self._video_out)
        self._frames_dir = None

    def _finalize_camera_video(self) -> None:
        """Encode the captured camera PNG sequence into an MP4."""
        frames_dir = self._cam_frames_dir
        if frames_dir is None:
            return
        ok, count = _encode_frames(frames_dir, self._camera_video_out, self._video_fps)
        print(
            f"[video] finalize camera: ok={ok} count={count} out={self._camera_video_out}",
            flush=True,
        )
        if ok:
            logger.info("camera video written to %s", self._camera_video_out)
        elif count == 0:
            logger.warning("no camera frames were captured; skipping video encoding")
        else:
            logger.warning("failed to encode %d camera frames to %s", count, self._camera_video_out)
        self._cam_frames_dir = None

    # ------------------------------------------------------------------ #
    # Embodiment protocol
    # ------------------------------------------------------------------ #
    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        """Start Isaac Lab lazily, apply the seed, and preserve the scene instruction."""
        env = self._ensure_env()
        obs, _info = env.reset(seed=seed)
        self._capture_fixed_orientation(obs)
        self._grip_setpoint = None  # no command yet: fall back to the measured pads
        return self._to_observation(obs, scene.instruction)

    def step(self, action: Action) -> StepResult:
        """Translate one action and its resulting Isaac Lab transition."""
        env = self._ensure_env()
        torch = self._torch
        assert torch is not None  # set alongside _env
        data = np.array(action.data, dtype=np.float32, copy=True)
        if self._action_mode == "eef_abs":
            # [x, y, z, yaw, pitch, grip] -> the 8-D Isaac vector: hand pose (with the
            # ee_frame offset compensated under the frozen orientation) + the
            # binary gripper command.
            data = self._expand_eef_action(data)
        # The action space carries the gripper as an open fraction in [0, 1]
        # (the same scale as the state readback). The env's gripper action is
        # binary in both modes: it closes on a negative command and opens on
        # anything >= 0, so a fraction <= the close threshold closes and
        # anything above opens. A grasp therefore always commands the full
        # finger travel; the pads rest wherever the cube's contact geometry
        # stops them (probes: the ~44 N full close is NOT the drop cause).
        data[-1:] = np.where(data[-1:] <= _GRIPPER_CLOSE_THRESHOLD, -1.0, 1.0)
        tensor = torch.as_tensor(data, device=self.device).reshape(1, -1)
        obs, reward, terminated, truncated, info = env.step(tensor)

        # Viewport capture runs on the main thread right after the sim step so
        # Kit's render API is touched from the same thread that steps physics.
        if self._record_video:
            self._capture_frame()
        elif self._viewport_view is not None and not self._view_applied:
            # Framing without recording: someone is watching the window itself.
            # The viewport only appears once the Kit UI is up, so this retries
            # from the step loop instead of failing at construction.
            self._ensure_viewport(warn=False)
        # Camera capture reads the task's rendered camera image straight out of
        # the observation dict, so it works headless (no viewport to grab).
        if self._record_camera:
            self._capture_camera_frame(obs)

        success = self._read_success(info, terminated)
        term = bool(_scalar(terminated))
        return StepResult(
            observation=self._to_observation(obs, None),
            reward=float(_scalar(reward)),
            terminated=term,
            termination_reason="success" if (term and success) else None,
            truncated=bool(_scalar(truncated)),
            info={"success": success},
        )

    def close(self) -> None:
        """Release the gym env and Isaac Sim app (and the GPU memory they hold).

        Idempotent: safe to call before launch or twice. ``eval()`` closes what
        it resolves — an embodiment looked up by registry name is closed when
        the run finishes, but an embodiment object you construct is yours to
        close. Use it as a context manager (or call ``close()`` in a
        ``finally``) to guarantee the simulator is torn down and GPU memory is
        freed when a run ends.
        """
        global _ACTIVE_APP
        # Finalize videos BEFORE closing the app. The camera video is encoded
        # first because its frames are already on disk and need no GUI render
        # flush, so it is reliable even when the Kit viewport's update() stalls.
        print(
            f"[video] close: record_camera={self._record_camera} "
            f"cam_frames_dir={self._cam_frames_dir} "
            f"record_video={self._record_video} frames_dir={self._frames_dir}",
            flush=True,
        )
        if self._record_camera and self._cam_frames_dir is not None:
            self._finalize_camera_video()
        if self._record_video and self._frames_dir is not None:
            self._finalize_video()
        if self._env is not None:
            self._env.close()
            self._env = None
        if self._app is not None:
            self._app.close()
            if _ACTIVE_APP is self._app:
                _ACTIVE_APP = None
            self._app = None
        self._torch = None
        self._viewport = None

    def __enter__(self) -> IsaacSimEmbodiment:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def spin_until_enter(
        self, prompt: str = "Press Enter to close the Isaac Sim window..."
    ) -> None:
        """Keep the Kit window responsive while waiting for the user to press Enter.

        A plain ``input()`` call blocks the main thread, which freezes the Kit
        event loop and grays out the Isaac Sim window ("Kit appears to be
        hanging"). This method pumps ``app.update()`` on a short cadence while
        polling stdin for a newline, so the viewport stays interactive until
        the user dismisses it. No-op when the app was never launched.
        """
        if self._app is None:
            with contextlib.suppress(EOFError):
                input(prompt)
            return
        print(prompt, flush=True)
        while True:
            # Pump the Kit event loop so the window keeps rendering.
            with contextlib.suppress(Exception):  # pragma: no cover - Isaac-only path
                self._app.update()
            # Poll stdin with a short timeout; a ready line means the user hit Enter.
            ready, _, _ = select.select([sys.stdin], [], [], 0.05)
            if ready:
                sys.stdin.readline()
                return

    # ------------------------------------------------------------------ #
    # Translation: Isaac Lab dict/tensors <-> Inspect Robots types
    # ------------------------------------------------------------------ #
    def _to_observation(self, raw: Any, instruction: str | None) -> Observation:
        group = raw[self.obs_group] if isinstance(raw, Mapping) and self.obs_group in raw else raw
        images: dict[str, np.ndarray] = {}
        state: dict[str, np.ndarray] = {}

        for cam in self.info.observation_space.cameras:
            key = self.image_keys.get(cam.name, cam.name)
            if isinstance(group, Mapping) and key in group:
                depth = self._depth_streams.get(cam.name)
                if depth is not None:
                    # Keep the raw metres for RGB-D perception, then normalise for
                    # display: _to_image clips floats to [0, 1], which would turn
                    # metric depth into an all-white frame.
                    self._last_depth[cam.name] = _metric_depth(group[key])
                    images[cam.name] = _to_depth_image(group[key], depth[1], depth[2])
                else:
                    images[cam.name] = _to_image(group[key])

        if self.info.observation_space.state is not None:
            for field in self.info.observation_space.state.fields:
                key = self.state_keys.get(field.key, field.key)
                if field.key == "joint_pos" and field.shape == (self.num_arm_joints + 1,):
                    # joint_pos carries the gripper as its final dim; assemble it
                    # from the arm joints plus a normalized gripper reading.
                    state[field.key] = self._joint_state(group, key)
                elif field.key == "eef" and field.shape == (6,):
                    # eef mirrors the eef_abs action layout: true Cartesian
                    # x/y/z, the grasp yaw, plus the normalized gripper fraction.
                    state[field.key] = self._eef_state(group)
                elif isinstance(group, Mapping) and key in group:
                    state[field.key] = _to_float_array(group[key])

        # The metric cube readout rides the same motion_report channel the grasp
        # governor uses; core's observation_lines renders it for the policy.
        extra: dict[str, Any] = {}
        lines = self._rgbd_lines(images)
        if lines:
            extra["motion_report"] = {"lines": lines}
        return Observation(images=images, state=state, instruction=instruction, extra=extra)

    def metric_depth(self, camera_name: str) -> np.ndarray | None:
        """Return the latest raw metric depth for a declared depth stream."""
        return self._last_depth.get(camera_name)

    def camera_calibration(self, sensor_name: str, width: int, height: int) -> Any | None:
        """Return the fixed sensor's pinhole and camera-to-base calibration."""
        return self._camera_calibration(sensor_name, width, height)

    def _camera_calibration(self, sensor_name: str, width: int, height: int) -> Any | None:
        """Read a camera's own pose and build its calibration, or ``None``.

        ``pos_w`` / ``quat_w_ros`` are the sensor's extrinsics - the same hand-eye
        calibration a real RGB-D camera publishes. Reading them from the sensor
        avoids hand-converting the ROS/USD offset conventions, which is exactly
        the kind of sign error that would silently skew every reported metre.
        """
        env = getattr(self, "_env", None)
        if env is None:
            return None
        try:
            from inspect_robots_grasping.rgbd_perception import CameraCalibration

            # A declared depth stream is a second output of its RGB sensor, not a
            # scene entity of its own, and the servo tool asks by stream name.
            source = self._depth_streams.get(sensor_name, (sensor_name,))[0]
            camera = env.unwrapped.scene[source]
            data = camera.data
            rig = _CAMERA_RIG.get(source, _DEFAULT_RIG)
            # These are warp ProxyArrays backed by GPU memory: .torch is the
            # zero-copy tensor view and _np moves it to the host. Indexing the
            # proxy directly would hand numpy a CUDA tensor and raise.
            calibration = CameraCalibration.from_pose(
                _np(data.pos_w.torch[0]).astype(np.float64),
                _np(data.quat_w_ros.torch[0]).astype(np.float64),
                focal_length=rig["focal_length"],
                horizontal_aperture=rig["horizontal_aperture"],
                width=width,
                height=height,
            )
            # The renderer's own K reads the live USD prim, so adopt it over the
            # analytic pinhole values: a task-side aperture override then cannot
            # silently skew every reported metre.
            matrix = _np(data.intrinsic_matrices.torch[0]).astype(np.float64)
            if matrix.shape == (3, 3) and matrix[0, 0] > 0.0 and matrix[1, 1] > 0.0:
                calibration = replace(
                    calibration,
                    fx=float(matrix[0, 0]),
                    fy=float(matrix[1, 1]),
                    cx=float(matrix[0, 2]),
                    cy=float(matrix[1, 2]),
                )
            return calibration
        except Exception as exc:  # a missing sensor must never kill a run
            if not getattr(self, "_warned_calibration", False):
                self._warned_calibration = True
                logger.warning("camera calibration unavailable (%r); RGB-D readout off", exc)
            return None

    def _rgbd_lines(self, images: Mapping[str, np.ndarray]) -> list[str]:
        """Metric cube readout from the first usable RGB-D pair, or no lines.

        The cameras are fixed, so the calibration is read once and cached. When
        the sensor is not up yet (or the pair is incomplete) this returns nothing
        and retries on the next observation.
        """
        for name, (source, _near, _far) in self._depth_streams.items():
            depth = self._last_depth.get(name)
            rgb = images.get(source)
            if depth is None or rgb is None:
                continue
            if self._rgbd is None:
                spec = next(
                    (c for c in self.info.observation_space.cameras if c.name == source), None
                )
                if spec is None:
                    return []
                calibration = self._camera_calibration(source, spec.width, spec.height)
                if calibration is None:
                    return []
                if self._perception_mode == "object":
                    from inspect_robots_grasping.object_perception import ObjectPerception

                    self._rgbd = ObjectPerception(
                        calibration,
                        table_z=self._servo_table_z,
                        roi=self._servo_roi,
                        z_max=self._servo_z_max,
                    )
                else:
                    from inspect_robots_grasping.rgbd_perception import RgbdPerception

                    self._rgbd = RgbdPerception(calibration, color=self.cube_color)
            if self._perception_mode == "object":
                lines = cast(list[str], self._rgbd.lines(depth, rgb))
                return [*lines, *self._extension_lines(depth, rgb)]
            return cast(list[str], self._rgbd.lines(rgb, depth))
        return []

    def _extension_lines(self, depth: np.ndarray, rgb: np.ndarray | None) -> list[str]:
        """Append registered plugins' sensing lines to the object readout.

        Each extension follows the :class:`SensingExtension` contract (purely
        descriptive ``name: field=value | provenance`` lines). A misbehaving
        plugin is isolated: its failure drops only its own channel, never the
        built-in object/handle readout or the run.
        """
        extra: list[str] = []
        for ext in self._sensing_extensions:
            try:
                extra.extend(ext.contribute_sensing(depth, rgb, self._rgbd))
            except Exception as exc:  # a plugin must never kill a run
                if not getattr(self, "_warned_sensing", False):
                    self._warned_sensing = True
                    logger.warning("sensing extension failed (%r); dropped", exc)
        return extra

    @property
    def last_cube_estimate(self) -> Any | None:
        """The latest RGB-D cube fix (``CubeEstimate``), or ``None``.

        Refreshed whenever an observation renders the depth readout. The grasp
        governor reads its measured height instead of guessing the cube width
        from the spawn pose.
        """
        return self._rgbd.last_estimate if self._rgbd is not None else None

    @property
    def last_handle_estimate(self) -> Any | None:
        """The latest perceived handle (``HandleEstimate``), or ``None``.

        Only object perception populates it; the colour-segmentation path has no
        affordance extraction, so this reads ``None`` there. The mug run feeds
        the perceived pinch thickness to the grasp governor instead of trusting
        an offline-measured constant.
        """
        return getattr(self._rgbd, "last_handle", None) if self._rgbd is not None else None

    @property
    def last_blobs(self) -> list[Any]:
        """Every foreground blob of the latest fix (largest first), or ``[]``.

        The enumerated scene the multi-blob readout is built from; empty for the
        colour-segmentation path, which reports a single target.
        """
        return list(getattr(self._rgbd, "last_blobs", ())) if self._rgbd is not None else []

    def add_sensing_extension(self, extension: Any) -> None:
        """Register a plugin that appends descriptive sensing lines each frame.

        The sensing-side twin of :meth:`contribute_tools`: a grasp network or VLA
        expert hands over an object implementing ``contribute_sensing(depth, rgb,
        context) -> list[str]`` (the :class:`SensingExtension` contract) and the
        LLM starts reading its channel with no change to this module or the
        decision flow. Object-mode only (the readout that enumerates the scene).
        """
        self._sensing_extensions.append(extension)

    def set_search_roi(
        self, window: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float] | None:
        """Clamp a requested search window into the workspace and apply it live.

        The physical half of the ``set_roi`` contract: the model decides *where to
        look*, this bounds that decision by what the arm can reach and pushes the
        window onto whichever perception objects exist (and ``_servo_roi`` so a
        later lazy build inherits it). Returns the applied ``(x_min, x_max, y_min,
        y_max)``, or ``None`` when clamping collapses the window to nothing.
        """
        x_min, x_max, y_min, y_max = (float(v) for v in window)
        if x_min > x_max:
            x_min, x_max = x_max, x_min
        if y_min > y_max:
            y_min, y_max = y_max, y_min
        workspace = self._servo_workspace
        if workspace is not None:
            wx0, wx1, wy0, wy1 = workspace
            x_min, x_max = max(x_min, wx0), min(x_max, wx1)
            y_min, y_max = max(y_min, wy0), min(y_max, wy1)
        if x_min >= x_max or y_min >= y_max:
            return None
        applied = (x_min, x_max, y_min, y_max)
        self._servo_roi = applied
        for perception in (self._rgbd, self._servo_perception):
            if perception is not None and hasattr(perception, "roi"):
                perception.roi = applied
        return applied

    def contribute_tools(self, action_space: Any) -> Any:
        """Expose the visual-servo grasp skill as a contributed tool (opt-in).

        Duck-typed hook consumed by ``eval._bind_contributed_tools``. Returns an
        empty library unless ``servo_skill=True`` and the action mode is absolute
        eef (the servo commands absolute poses), so the default cube runs see no
        new tools. The tool's ``run`` is a closure over this embodiment's metric
        depth buffer and calibration, which the display-normalised observation
        image does not carry.
        """
        from inspect_robots.tools import ToolLibrary

        if not self._servo_skill or self._action_mode != "eef_abs":
            return ToolLibrary()

        from inspect_robots_grasping import build_grasp_tools

        declared = {camera.name for camera in self.info.observation_space.cameras}
        for name, (source, _near, _far) in self._depth_streams.items():
            if name not in declared or source not in declared:
                continue
            spec = next(c for c in self.info.observation_space.cameras if c.name == source)
            return build_grasp_tools(
                self,
                camera_name=name,
                width=spec.width,
                height=spec.height,
                table_z=self._servo_table_z,
                roi=self._servo_roi,
                z_max=self._servo_z_max,
            )
        return ToolLibrary()

    def _joint_state(self, group: Any, key: str) -> np.ndarray:
        """Concatenate the arm joint positions with a normalized gripper fraction.

        Isaac exposes the arm + fingers together as one joint vector (7 arm + 2
        fingers for Franka) and the gripper separately as ``[finger1, -finger2]``.
        Return ``[arm_joints..., gripper_fraction]`` in the action's own layout so
        the agent policy can read the current absolute target in one vector.
        """
        arm = _np(group[key])
        if arm.ndim >= 1 and arm.shape[0] == 1:  # drop num_envs axis
            arm = arm[0]
        arm_part = np.asarray(arm, dtype=np.float64).reshape(-1)[: self.num_arm_joints]

        grip_key = self.state_keys.get("gripper", "gripper")
        if isinstance(group, Mapping) and grip_key in group:
            grip_fraction = _gripper_fraction(group[grip_key])
        else:
            grip_fraction = np.zeros(1, dtype=np.float64)

        return np.concatenate([arm_part, grip_fraction.reshape(-1)])

    def _eef_state(self, group: Any) -> np.ndarray:
        """Assemble the ``[x, y, z, yaw, pitch, gripper_fraction]`` readback for eef_abs.

        ``eef_pos`` is a true Cartesian point (no offset applied), yaw and pitch
        are recovered from ``eef_quat`` in the same world-axis conventions as the
        command (pitch tilts first, yaw is then de-tilted by it), and the gripper
        fraction is normalized exactly like the command's final dim, so the agent
        policy's move_to tool reads the current absolute target in one vector with
        the same units as the command. The extractor returns the angles already in
        the action's ``[yaw, pitch]`` slot order - the two are easy to transpose
        and a swap silently makes every tilt look like a wrist spin.
        """
        eef_key = self.state_keys.get("eef_pos", "eef_pos")
        pos = _np(group[eef_key])
        if pos.ndim >= 1 and pos.shape[0] == 1:  # drop num_envs axis
            pos = pos[0]
        pos_part = np.asarray(pos, dtype=np.float64).reshape(-1)[:3]

        quat_key = self.state_keys.get("eef_quat", "eef_quat")
        if isinstance(group, Mapping) and quat_key in group:
            quat = _np(group[quat_key])
            if quat.ndim >= 1 and quat.shape[0] == 1:  # drop num_envs axis
                quat = quat[0]
            quat = np.asarray(quat, dtype=np.float64).reshape(-1)[:4]
            angles = _quat_yaw_pitch_xyzw(quat)
        else:
            angles = np.zeros(2, dtype=np.float64)

        grip_key = self.state_keys.get("gripper", "gripper")
        if self._action_mode == "eef_abs" and self._grip_setpoint is not None:
            # The gripper slot is a SETPOINT, not a measurement. Isaac's gripper
            # action is binary, so a held object narrower than the jaw span leaves
            # the pads stopped at its width forever: reporting the measured gap
            # (0.70 for the 56 mm demo cup while commanding a full close) made
            # move_to interpolate DOWN from it, so every step of an ordinary
            # translation read as an open attempt and the governor's latch refused
            # the lift. The real finger travel stays visible in the ``gripper``
            # field and in the grasp-sensor line.
            grip_fraction = np.array([self._grip_setpoint], dtype=np.float64)
        elif isinstance(group, Mapping) and grip_key in group:
            grip_fraction = _gripper_fraction(group[grip_key])
        else:
            grip_fraction = np.zeros(1, dtype=np.float64)
        return np.concatenate([pos_part, angles, grip_fraction.reshape(-1)])

    def _capture_fixed_orientation(self, raw: Any) -> None:
        """Fix the eef_abs grasp orientation to a true vertical top-down pose.

        Earlier this froze the post-reset orientation, but the reset pose is
        tilted; holding it made low reaches near-singular so the IK stalled
        short of the target and could not lift. A canonical top-down pose
        (hand +z straight down) keeps low grasps well-conditioned. ``raw`` is
        accepted for call compatibility but no longer read.
        """
        if self._action_mode != "eef_abs":
            return
        self._fixed_quat = _EEF_TOP_DOWN_QUAT_XYZW.copy()

    def _expand_eef_action(self, data: np.ndarray) -> np.ndarray:
        """Expand the 6-D ``[x, y, z, yaw, pitch, grip]`` command into Isaac's 8-D action.

        Isaac's IK action term is installed with ``body_offset`` equal to the
        task's ``ee_frame`` offset, so its action xyz is already expressed in the
        frame the observations report and is passed through unchanged. (An earlier
        revision also subtracted that offset here; the IK term then applied it a
        second time, and every move landed one hand-length -- 103.4 mm -- short
        along the grasp axis.) The orientation is the top-down grasp pose rotated
        about world +z by the policy's ``yaw``, then about world +y by its
        ``pitch``: the yaw lets the jaws align to the cube's faces, the pitch
        tilts a held object (pouring). The trailing gripper fraction is mapped to
        Isaac's binary close/open in step(). A legacy 5-D ``[x, y, z, yaw, grip]``
        command is still accepted and plays with pitch held at zero.
        """
        pos = np.asarray(data[:3], dtype=np.float64)
        if len(data) >= 6:
            yaw, pitch, grip = (
                float(data[3]),
                float(data[4]),
                np.asarray(data[5:6], dtype=np.float64),
            )
        else:  # 5-D [x, y, z, yaw, grip]: no tilt dim (pre-pitch callers)
            yaw, pitch, grip = float(data[3]), 0.0, np.asarray(data[4:5], dtype=np.float64)
        # Remember the commanded opening: it, not the measured finger gap, is what
        # the readback reports in the gripper slot (see ``_eef_state``).
        self._grip_setpoint = float(grip[0])
        base = self._fixed_quat
        if base is None:  # step before reset cannot happen; stay safe anyway
            base = _EEF_TOP_DOWN_QUAT_XYZW
        quat = _quat_mul_xyzw(_pitch_quat_xyzw(pitch), _quat_mul_xyzw(_yaw_quat_xyzw(yaw), base))
        return np.concatenate([pos, quat, grip]).astype(np.float32)

    def _read_success(self, info: Any, terminated: Any) -> bool:
        value = _info_value(info, self.success_info_key)
        if value is not None:
            return bool(_scalar(value))

        if not hasattr(self, "_warned_missing_success"):
            self._warned_missing_success = True
            if self.terminated_implies_success:
                logger.warning(
                    "Isaac Lab task info dictionary is missing the success key '%s'. "
                    "Falling back to treating 'terminated' as success because "
                    "'terminated_implies_success' is enabled.",
                    self.success_info_key,
                )
            else:
                logger.warning(
                    "Isaac Lab task info dictionary is missing the success key '%s'. "
                    "Scoring as not successful. To treat 'terminated' as success, set "
                    "'terminated_implies_success=True' in the embodiment constructor.",
                    self.success_info_key,
                )

        if self.terminated_implies_success:
            # Fall back to "terminated implies success" when requested.
            return bool(_scalar(terminated))
        return False


# --------------------------------------------------------------------------- #
# Tensor/array helpers (kept torch-free at import time; operate duck-typed)
# --------------------------------------------------------------------------- #
def _np(value: Any) -> np.ndarray:
    """Best-effort conversion of a (possibly GPU torch) value to a NumPy array."""
    if hasattr(value, "detach"):  # torch.Tensor
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _gripper_fraction(value: Any) -> np.ndarray:
    """Normalize an Isaac gripper reading to a single [0, 1] open fraction.

    Isaac's Franka ``gripper_pos`` is two finger readings ``[finger1, -finger2]``
    over [0, open_width] m; the open fraction is their mean magnitude scaled by
    the open width. A single-value reading is treated as already normalized and
    returned as-is (the fake/mock path).
    """
    arr = _np(value)
    if arr.ndim >= 1 and arr.shape[0] == 1:  # drop num_envs axis
        arr = arr[0]
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if flat.size == 1:
        return flat
    fraction = float(np.clip(np.mean(np.abs(flat)) / _FRANKA_GRIPPER_OPEN, 0.0, 1.0))
    return np.asarray([fraction], dtype=np.float64)


def _quat_rotate_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a 3-vector by a unit quaternion in Isaac Lab's (x, y, z, w) order.

    Isaac Lab's ``FrameTransformerData.target_quat_w`` documents the (x, y, z, w)
    order despite the ``_w`` suffix (the ``w`` marks *world* frame, not the
    scalar-first layout). Getting this wrong flips the hand-offset compensation
    direction by ``2 * offset`` and drove the arm straight down to the table.
    """
    x, y, z, w = (float(component) for component in q)
    return np.array(
        [
            (1 - 2 * (y * y + z * z)) * v[0]
            + 2 * (x * y - w * z) * v[1]
            + 2 * (x * z + w * y) * v[2],
            2 * (x * y + w * z) * v[0]
            + (1 - 2 * (x * x + z * z)) * v[1]
            + 2 * (y * z - w * x) * v[2],
            2 * (x * z - w * y) * v[0]
            + 2 * (y * z + w * x) * v[1]
            + (1 - 2 * (x * x + y * y)) * v[2],
        ],
        dtype=np.float64,
    )


def _quat_mul_xyzw(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product a ⊗ b in (x, y, z, w) order (apply b first, then a)."""
    ax, ay, az, aw = (float(c) for c in a)
    bx, by, bz, bw = (float(c) for c in b)
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        dtype=np.float64,
    )


def _yaw_quat_xyzw(yaw: float) -> np.ndarray:
    """Pure rotation about world +z by ``yaw`` radians, as (x, y, z, w)."""
    half = float(yaw) / 2.0
    return np.array([0.0, 0.0, np.sin(half), np.cos(half)], dtype=np.float64)


def _pitch_quat_xyzw(pitch: float) -> np.ndarray:
    """Pure rotation about world +y by ``pitch`` radians, as (x, y, z, w).

    The hand's down axis ends up at (-sin pitch, 0, -cos pitch) and a cup held in
    the jaws opens the other way, along (sin pitch, 0, cos pitch). So a positive
    pitch empties the cup toward world +x (the receiving bowl belongs at larger
    x) and a negative pitch empties it toward -x, arm-side (the bowl belongs at
    smaller x). The same sign also sets a horizontal grasp's approach direction:
    +pi/2 comes in along -x, -pi/2 along +x.
    """
    half = float(pitch) / 2.0
    return np.array([0.0, np.sin(half), 0.0, np.cos(half)], dtype=np.float64)


def _quat_yaw_pitch_xyzw(q: np.ndarray) -> np.ndarray:
    """Recover ``(yaw, pitch)`` from a measured quat of the Ry(p) @ Rz(y) form.

    The output order matches the ``eef_abs`` action/state layout ``[.., yaw,
    pitch, grip]`` so callers can concatenate it straight in. ``pitch`` is read
    off the hand +z axis' tilt toward world -x; ``yaw`` then comes from the hand
    +y axis de-rotated by that pitch. At pitch == 0 this reduces exactly to
    :func:`_quat_yaw_xyzw`.
    """
    z_axis = _quat_rotate_xyzw(q, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    pitch = float(np.arctan2(-z_axis[0], -z_axis[2]))
    y_axis = _quat_rotate_xyzw(q, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    cp, sp = np.cos(pitch), np.sin(pitch)
    vx = cp * float(y_axis[0]) - sp * float(y_axis[2])
    return np.array([float(np.arctan2(vx, -float(y_axis[1]))), pitch], dtype=np.float64)


def _quat_yaw_xyzw(q: np.ndarray) -> float:
    """Yaw about world +z of a top-down grasp quat, from the hand y-axis.

    For R = Rz(yaw) @ R_topdown the hand +y axis maps to world
    (sin yaw, -cos yaw, 0); atan2(vx, -vy) recovers the commanded yaw in
    [-pi, pi] so the readback shares the command's convention.
    """
    v = _quat_rotate_xyzw(q, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    return float(np.arctan2(v[0], -v[1]))


def _info_value(info: Any, key: str) -> Any:
    """Best-effort lookup of ``key`` in a gym ``info`` dict, top-level then ``info["log"]``.

    Isaac Lab nests per-manager episode stats under ``info["log"]`` (for example
    ``info["log"]["Episode_Termination/success"]``) while other wrappers surface
    them top-level. Support both so the adapter maps success without per-task edits.
    """
    if not isinstance(info, Mapping):
        return None
    if key in info:
        return info[key]
    log = info.get("log")
    if isinstance(log, Mapping) and key in log:
        return log[key]
    return None


def _scalar(value: Any) -> float:
    arr = _np(value).reshape(-1)
    return float(arr[0]) if arr.size else 0.0


def _to_float_array(value: Any) -> np.ndarray:
    arr = _np(value).astype(np.float64)
    # Drop the leading num_envs axis (we run num_envs=1).
    return arr[0] if arr.ndim >= 1 and arr.shape[0] == 1 else arr


def _to_image(value: Any) -> np.ndarray:
    """Convert input value to a uint8 HWC image array.

    Empty arrays are returned as-is. Floats are treated as normalized [0, 1] and
    scaled to [0, 255]; values outside that range are clipped.
    """
    arr = _np(value)
    if arr.size == 0:
        return arr.astype(np.uint8)
    if arr.ndim >= 1 and arr.shape[0] == 1:  # drop num_envs axis
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.clip(arr, 0.0, 1.0) * 255.0
    return arr.astype(np.uint8)


def _metric_depth(value: Any) -> np.ndarray:
    """Raw metric depth as a float64 ``(H, W)`` array, with no normalisation.

    Mirrors ``_to_image``'s axis handling (drop ``num_envs``, CHW -> HWC) but
    keeps metres, so RGB-D perception can back-project real distances.
    """
    arr = _np(value)
    if arr.size == 0:
        return arr.astype(np.float64)
    if arr.ndim >= 1 and arr.shape[0] == 1:  # drop num_envs axis
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))  # CHW -> HWC
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr


def _to_depth_image(value: Any, near: float, far: float) -> np.ndarray:
    """Metric depth -> uint8 ``(H, W, 1)`` grayscale: near bright, far dark.

    Isaac returns inf/nan for rays that hit nothing; those map to ``far``. The
    display window is ``[near, far]``, so the policy can read relative depth off
    the image while the raw metres stay available for perception.
    """
    arr = _metric_depth(value)
    if arr.size == 0:
        return arr.astype(np.uint8)
    span = max(float(far) - float(near), 1e-9)
    # Sanitise before the cast: casting inf/nan straight to uint8 is undefined
    # and would sprinkle bright "very near" pixels over empty sky.
    metres = np.clip(np.where(np.isfinite(arr), arr, float(far)), float(near), float(far))
    scaled = np.empty(metres.shape, dtype=np.uint8)
    scaled[...] = np.rint((float(far) - metres) / span * 255.0)
    if scaled.ndim == 2:
        return scaled[:, :, np.newaxis]
    return scaled


def _encode_frames(frames_dir: Path, out: str, fps: int) -> tuple[bool, int]:
    """Encode a ``frame_%06d.png`` sequence in ``frames_dir`` to an H.264 MP4.

    Creates the parent directory of ``out`` as needed. On success the sequence
    directory is removed and ``(True, count)`` returned; on failure (no frames,
    no ffmpeg, or a non-zero ffmpeg exit) the directory is kept and
    ``(False, count)`` returned so the caller can log the reason.
    """
    frames = sorted(frames_dir.glob("frame_*.png"))
    if not frames:
        shutil.rmtree(frames_dir, ignore_errors=True)
        return False, 0
    if shutil.which("ffmpeg") is None:
        return False, len(frames)
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Isaac Sim rewrites LD_LIBRARY_PATH/LD_PRELOAD in-process and may adjust
    # PATH, which can make the system ffmpeg load incompatible libs and fail to
    # parse the `%06d` image-sequence pattern. Run the system ffmpeg by absolute
    # path with a clean dynamic-linker environment, and use a glob pattern
    # (which does not depend on image2's `%d` parsing).
    env = os.environ.copy()
    for var in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
        env.pop(var, None)
    system_ffmpeg = "/usr/bin/ffmpeg"
    ffmpeg = system_ffmpeg if Path(system_ffmpeg).exists() else shutil.which("ffmpeg")
    if not ffmpeg:
        return False, len(frames)
    result = subprocess.run(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(fps),
            "-pattern_type",
            "glob",
            "-i",
            str(frames_dir / "frame_*.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "23",
            str(out_path),
        ],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.warning("ffmpeg failed: %s", result.stderr.strip()[:500])
        return False, len(frames)
    shutil.rmtree(frames_dir, ignore_errors=True)
    return True, len(frames)
