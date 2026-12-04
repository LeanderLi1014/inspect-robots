"""The r1 upper body, described once, for everything that drives it.

Two arms and a waist exist in the asset; this project uses **the right arm only**.
The left arm holds its start pose (its wrist camera is still used, as a second
fixed viewpoint), the waist is bolted at the pose the dataset was recorded at,
and all seven right-arm joints move - including j12, which the demonstration
data happens to leave at 1.491 rad. Freezing j12 would throw away one of the
seven degrees of freedom for no reason; the data being constant is a property of
that recording, not of the robot.

Nothing here imports Isaac at module scope: every number and mapping below is
plain Python so it can be unit-tested and reasoned about without booting a
simulator. The only Isaac-touching piece, :func:`articulation_cfg`, imports
inside the function.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# --------------------------------------------------------------------------- #
# The asset
# --------------------------------------------------------------------------- #

#: Vendored copy of the lerobot r1 tree; see ``assets/robots/r1/PROVENANCE.md``.
USD_PATH = Path(__file__).resolve().parents[3] / "assets/robots/r1/usd/r1_sim/r1_sim.usda"

# --------------------------------------------------------------------------- #
# Joint groups
# --------------------------------------------------------------------------- #

#: The arm this project drives. Order matters: it is the dataset's action order.
RIGHT_ARM_JOINTS = ("j8", "j9", "j10", "j11", "j12", "j13", "j14")

#: The arm that must not move; held at its start pose by position control.
LEFT_ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6", "j7")

WAIST_JOINTS = ("waist_gyration_joint", "waist_tilt_joint")

#: One prismatic joint per finger, travelling in opposite directions.
LEFT_FINGER = "r_left_finger_joint"
RIGHT_FINGER = "r_right_finger_joint"
FINGER_JOINTS = (LEFT_FINGER, RIGHT_FINGER)

#: The body the Cartesian action term commands (the palm, not a fingertip).
EE_BODY = "r_gripper_base_link"

#: Left-arm wrist camera, right-arm wrist camera, chest camera. The names are
#: this project's; the mounts are the real robot's calibration (below).
CAMERAS = ("left_rgb", "right_rgb", "breast_rgb")

#: Intrinsics of the stream the three cameras share. ``focal_length`` and
#: ``horizontal_aperture`` only ever matter as a ratio, so they travel as a pair:
#: 2.02 / 3.84 at 640 px is the 87 degree horizontal figure the URDF carries
#: (``horizontal_fov = 1.518 rad``), i.e. f = 337 px.
#:
#: The recordings argue for a narrower stream. Measured two independent ways
#: inside one left-wrist frame: the 20 mm block spans 28 px across its 28 mm
#: diagonal, and the A6 card (105 x 148 mm) covers 31 680 px, which give
#: d = f * 1.00e-3 and d = f * 7.00e-4 - a ratio of 0.70 against the 0.73 the
#: geometry demands. That closes the scale at f = 505 px (63 degrees), and puts
#: the block 0.51 m away, which is where the recorded joints put it. At f = 337
#: the block would have to sit 0.34 m away, i.e. inside the jaws.
#:
#: The scene keeps 337 because every mount in :data:`CAMERA_MOUNTS` was fitted
#: against it - an image only ever sees f/d, so switching the pair would mean
#: rescaling all three mounts by 1.5. Recorded as an open question in
#: handoff.md sections 53 and 56; do not change one without the other.
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FOCAL_LENGTH = 2.02  # mm
CAMERA_HORIZONTAL_APERTURE = 3.84  # mm
CAMERA_CLIPPING_RANGE = (0.01, 100.0)

# --------------------------------------------------------------------------- #
# Start pose
# --------------------------------------------------------------------------- #

#: Frame 0 of ``data_square_white_action_from_state`` - the pose every episode
#: starts from, and the pose the cameras were calibrated at. Not to be confused
#: with the vendor's ``initial_positions.yaml`` (the ros2_control default).
START_POSE: dict[str, float] = {
    "j1": -1.9917,
    "j2": 0.5654,
    "j3": -0.2694,
    "j4": 1.6054,
    "j5": -1.75,
    "j6": -0.2298,
    "j7": 0.1224,
    "j8": 1.9039,
    "j9": 0.8391,
    "j10": 0.2725,
    "j11": 1.6539,
    "j12": 1.491,
    "j13": -0.2213,
    "j14": -0.8815,
    "waist_gyration_joint": -1.5714,
    "waist_tilt_joint": 0.2444,
    LEFT_FINGER: 0.0,
    RIGHT_FINGER: 0.0,
}

# --------------------------------------------------------------------------- #
# Gripper
# --------------------------------------------------------------------------- #

#: Travel of one finger from closed to fully open, in metres. The vendor asset
#: shipped 0.02, at which the pads still overlapped by 11.7 mm when open; the
#: patch documented in the asset's PROVENANCE.md doubles-and-a-bit it.
FINGER_TRAVEL = 0.05

#: Commanded closure where the pads are apart by ``2 * FINGER_TRAVEL`` (open).
CLOSURE_OPEN = 0.0
#: Commanded closure where the pads meet (closed). Matches the dataset's
#: ``gripper_right.pos`` convention: 0 open, 1 closed, and it is a toggle there.
CLOSURE_CLOSED = 1.0


def closure_to_fingers(closure: float) -> tuple[float, float]:
    """Gripper closure (0 open, 1 closed) to the two finger joint targets.

    The fingers are mirror images about the jaw centreline, so equal and
    opposite targets keep the grasp point fixed while the jaw closes.
    """
    c = float(np.clip(closure, CLOSURE_OPEN, CLOSURE_CLOSED))
    open_fraction = 1.0 - c
    return -FINGER_TRAVEL * open_fraction, FINGER_TRAVEL * open_fraction


def fingers_to_closure(left: float, right: float) -> float:
    """Inverse of :func:`closure_to_fingers`; the mean covers a jammed finger."""
    span = abs(right - left) / 2.0
    return float(np.clip(1.0 - span / FINGER_TRAVEL, CLOSURE_OPEN, CLOSURE_CLOSED))


#: What the pads' own bodies eat out of the stroke, in metres. Measured, not
#: derived: at zero stroke the two pad bodies overlap by 39.6 mm and the gap
#: only becomes positive once the stroke passes ~51.7 mm, after which it grows
#: 1:1 (``scripts/probe_r1.py`` sweeps the stroke and prints the curve).
PAD_OVERLAP = 0.0517


def pad_gap(closure: float) -> float:
    """Distance between the two pad faces at a commanded closure, in metres.

    Valid while the pads are apart, i.e. from about 0.75 closure down to open.
    Below that the relation is no longer 1:1 - the closed stop is -39.6 mm, not
    the 0 this returns at closure 1 - because the pad bodies are 45.6 mm deep
    and slide past each other. Do not use this to command "just touching".
    """
    stroke = 2.0 * FINGER_TRAVEL * (1.0 - float(np.clip(closure, 0.0, 1.0)))
    return stroke - PAD_OVERLAP


# --------------------------------------------------------------------------- #
# End-effector frame
# --------------------------------------------------------------------------- #

#: Where the grasp point sits in ``r_gripper_base_link``. The finger joint frame
#: is authored at z = +0.0895 (pads start there and run out along +z), and the
#: pads measured 2.8 mm off the base origin along the closing axis.
EE_OFFSET = np.array([0.0028, 0.0, 0.0895], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Cameras
# --------------------------------------------------------------------------- #

#: ``parent body -> (translation, rotation xyzw)`` of each camera.
#:
#: These are ROS *optical* frames: +z is the view axis, +x right, +y down.
#:
#: The wrist mount is **measured from the recordings**, not copied from a TF
#: publisher. The TF values put the right camera 35 mm below the palm looking
#: straight down the tool axis, and the resulting image has no pads in it -
#: whereas every recorded frame has both pads in the bottom corners. So the
#: pose here is the one that reproduces those frames: 57 episodes' worth of
#: "gripper closed on the 20 mm block" silhouettes were fitted against a
#: 7-parameter model (mount pose + block yaw), with the focal length pinned to
#: the D405's own FOV (1.518 rad). Median residual 8.5 px.
#:
#: Two honest caveats, both measured: the fit is a *family*, not a point (the
#: mirrored solution one block-width away scores the same, and focal length is
#: unobservable against distance at 90 mm), and the residual floor is how much
#: the block shifts inside the jaws between episodes, not mount error. Within
#: that family this member is the one that renders pads on either side of the
#: block and the table at mid-height, i.e. the recorded composition.
#:
#: All three are now fitted or placed, and none of them is the raw TF value:
#: the right wrist and the chest were fitted to the recordings, and the left
#: wrist is placed outside a palm that cannot house it (see its own comment).
#: The chest one is worth recording because it fixes an earlier note: the TF
#: numbers put it 270 mm under the table, but the value below resolves to
#: ``(0.175, -0.005, 1.199)`` at the start pose looking along
#: ``(0.89, -0.06, -0.45)``, which is the real camera link and a 27 degree
#: downward tilt - i.e. the same pose ``scene_r1_cube.py`` used to solve by hand
#: as ``chest_ref``. That duplicate is gone; the scene now poses the chest
#: camera from this dict like the other two.
CAMERA_MOUNTS: dict[
    str, tuple[str, tuple[float, float, float], tuple[float, float, float, float]]
] = {
    "left_rgb": (
        # Not a fit to the recordings: the demos' left view has two blade-like pads
        # filling the lower third and no white body at all, and this gripper's palm
        # (z 0..89.5 mm) sits directly behind the pads (z 81..147 mm), so no mount on
        # this mesh reproduces it.  This is the best cell *outside* the palm: it sees
        # the cardboard, the block and the table, at the cost of the frame being
        # roughly upside-down relative to the demos.  Left arm never moves in the
        # dataset, so a fixed mount is sound here.  See handoff.md section 56.
        "l_gripper_base_link",
        (-0.010000, -0.038000, 0.100000),
        (0.179941, 0.398581, 0.819651, 0.370036),
    ),
    "right_rgb": (
        "r_gripper_base_link",
        (-0.053003, -0.072353, 0.098280),
        (-0.518408, 0.126153, -0.227682, 0.814555),
    ),
    "breast_rgb": (
        "waist_tilt_link",
        (-0.239503, -0.120782, -0.000633),
        (0.463008, 0.561126, -0.420494, 0.542168),
    ),
}


# --------------------------------------------------------------------------- #
# Frame conversions
# --------------------------------------------------------------------------- #


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of two xyzw quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ]
    )


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix from an xyzw quaternion."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """xyzw quaternion from a 3x3 rotation matrix (Shepperd's method)."""
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        return np.array(
            [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
        )
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    q[3] = (m[k, j] - m[j, k]) / s
    return q


#: A ROS camera *optical* frame (x right, y down, z forward) expressed as a USD
#: camera (view along -Z, +Y up). Columns are the USD camera's axes in the
#: optical frame: X_cam = +x_opt (right), Y_cam = -y_opt (up), Z_cam = -z_opt.
#:
#: The mount quaternions below are optical, not body. That is what the real
#: robot publishes - and it is the difference between a wrist camera looking
#: down at the table and one looking sideways at the other arm.
LINK_TO_USD_CAMERA = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)


def camera_pose(name: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """Isaac camera pose (pos, xyzw) in the parent body frame for one camera.

    Composes the calibrated mount with :data:`LINK_TO_USD_CAMERA`, so a stream
    spawned at this pose looks along the calibrated view axis with +Y up - which
    is the opposite of the ROS convention the calibration is expressed in.
    """
    _, pos, quat = CAMERA_MOUNTS[name]
    rot = matrix_to_quat(quat_to_matrix(np.asarray(quat)) @ LINK_TO_USD_CAMERA)
    return tuple(float(v) for v in pos), tuple(float(v) for v in rot)


def camera_spawn_cfg(prim_path: str, update_period: float = 0.0) -> Any:
    """A 640x480 RGB camera with the shared D405 intrinsics.

    Scripts should build their cameras through this rather than repeating the
    focal length: three copies of ``2.02 / 3.84`` in three scripts is how a
    scene ends up rendering at a different scale than the one it was fitted at.
    ``update_period=0`` means the renderer only refreshes on an explicit
    ``Camera.update``, which is what a script that moves the camera by hand
    wants; a live scene passes ``1 / 30``.
    """
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    return CameraCfg(
        prim_path=prim_path,
        update_period=update_period,
        height=CAMERA_HEIGHT,
        width=CAMERA_WIDTH,
        data_types=["rgb"],
        offset=CameraCfg.OffsetCfg(
            pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), convention="opengl"
        ),
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=CAMERA_FOCAL_LENGTH,
            horizontal_aperture=CAMERA_HORIZONTAL_APERTURE,
            clipping_range=CAMERA_CLIPPING_RANGE,
        ),
    )


# --------------------------------------------------------------------------- #
# The Isaac asset config
# --------------------------------------------------------------------------- #


def articulation_cfg(prim_path: str = "{ENV_REGEX_NS}/R1", usd_path: Path | None = None) -> Any:
    """Articulation config for the r1, ready to drop into ``env_cfg.scene``.

    Joint gains are grouped by what the joint is for rather than by arm: the
    right arm tracks Cartesian setpoints through IK, the left arm is only ever
    told to stay where it is, and the fingers are position-driven with a force
    cap (the dataset's gripper is a toggle, so its closing has to be stopped by
    the object, not by a position command).
    """
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg

    return ArticulationCfg(
        prim_path=prim_path,
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(usd_path or USD_PATH),
            activate_contact_sensors=False,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                # Self-collisions off: with them on, the two pads fight each
                # other whenever the jaw closes on nothing (they overlap at the
                # closed stop by construction).
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
            ),
        ),
        articulation_root_prim_path="/Geometry/world",
        init_state=ArticulationCfg.InitialStateCfg(joint_pos=dict(START_POSE)),
        actuators={
            "right_arm": ImplicitActuatorCfg(
                joint_names_expr=RIGHT_ARM_JOINTS,
                effort_limit_sim=150.0,
                velocity_limit_sim=10.0,
                stiffness=1000.0,
                damping=50.0,
            ),
            "left_arm": ImplicitActuatorCfg(
                joint_names_expr=LEFT_ARM_JOINTS,
                effort_limit_sim=150.0,
                velocity_limit_sim=10.0,
                stiffness=1000.0,
                damping=50.0,
            ),
            "waist": ImplicitActuatorCfg(
                joint_names_expr=WAIST_JOINTS,
                effort_limit_sim=800.0,
                velocity_limit_sim=5.0,
                stiffness=8000.0,
                damping=300.0,
            ),
            "fingers": ImplicitActuatorCfg(
                joint_names_expr=FINGER_JOINTS,
                effort_limit_sim=15.0,
                velocity_limit_sim=0.2,
                stiffness=200.0,
                damping=20.0,
            ),
        },
        soft_joint_pos_limit_factor=0.98,
    )
