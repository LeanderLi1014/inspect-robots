"""Isaac-specific scene, assets, camera rig, prompt details, and pour telemetry.

This module deliberately has no task-registry imports. The neutral task lives in
``inspect_robots_tasks``; this backend supplies only the physical realization.
Keep pxr imports inside the scene hook/asset subprocess so Isaac can boot safely.
"""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EntitySpec:
    """One scene object: which stock entity slot it borrows and where it lands."""

    slot: str
    kind: str
    pos: tuple[float, float, float]
    semantic: str


@dataclass(frozen=True)
class WaterSpec:
    """Fake water: rigid blue parcels hex-stacked inside the cup's tapered bore.

    ``radius`` mirrors ``general_assets.make_ball``; ``bore_*`` mirror the cone the
    cup is built around, so the spawn grid can hold each layer inside the wall
    instead of quoting one fill radius for a bore that no longer has one. Regression
    tests bind these authored dimensions.
    """

    radius: float = 0.0025
    spacing: float = 0.0052
    layers: int = 3
    #: Centre height of the first layer, relative to the cup's own origin. The bore
    #: floor is 2.5 mm below it, so the bottom layer rests on the floor circle
    #: rather than hovering. It went 0.109 -> 0.1085 on 2026-12-02 with the third
    #: layer: the crown of a 3-layer stack has to stay one whole parcel radius under
    #: the rim, and 19 mm of bore depth leaves 0.5 mm of slack to buy it with.
    z0: float = 0.1085
    #: The cup's bore, in WORLD z (the cup stands on its 2 mm foot). These four
    #: numbers are the mouth the pour is bought with: ``general_assets.make_cup``
    #: authors the same cone, and a test binds the two files together.
    bore_floor_z: float = 0.106  # 0.002 foot + 0.104 bore floor
    bore_r_floor: float = 0.005
    bore_r_rim: float = 0.019


@dataclass(frozen=True)
class TaskSpec:
    """Isaac realization details for one scene, not a neutral benchmark task."""

    name: str
    instruction: str
    entities: tuple[EntitySpec, ...]
    water: WaterSpec | None
    target_slot: str
    workspace: tuple[float, float, float, float]
    max_steps: int
    episode_len_s: float
    lift_z: float
    notes_extra: str
    object_z_max: float | None = None
    #: Where this scene EXPECTS the body grip to land - documentation and the
    #: consistency test in ``test_rgbd_perception`` only. It is never passed to the
    #: tool: ``servo_grasp`` derives the grip height from the perceived body
    #: (``side_grasp_height``), which is why the run transcript reports 0.076 rather
    #: than this 0.077. Keeping a constant on the wire is how a real cell ends up
    #: grabbing a different vessel at a height that suited this one.
    grasp_height: float = 0.02
    grasp_pitch: float | None = None
    grasp_offset: tuple[float, float] = (0.0, 0.0)
    governor: dict[str, float] = field(default_factory=dict)
    distractor_pos: tuple[float, float, float] = (0.5, 0.30, 0.0203)
    video_prefix: str = "logs/pour"
    view_zoom: float = 0.3


# Measured Panda gripper geometry; these values drive both governor and notes.
EE_FRAME_TO_HAND = 0.1034
PAD_BELOW_TIP = 0.1122 - EE_FRAME_TO_HAND
PAD_ABOVE_TIP = EE_FRAME_TO_HAND - 0.0585
PALM_ABOVE_TIP = EE_FRAME_TO_HAND - 0.0660
PALM_ALONG_PAD = 2 * 0.0316
PALM_ACROSS_JAW = 0.0104 + 0.0100
JAW_SPAN_OPEN = 0.080

CUP_R_OUT = 0.025
CUP_WALL = 0.005
CUP_FOOT_Z = 0.002
CUP_HEIGHT = 0.125
CUP_RIM_Z = CUP_FOOT_Z + CUP_HEIGHT
GRIP_SEAT_Z = round(CUP_RIM_Z - PALM_ABOVE_TIP, 4)
HELD_ROOT_DROP = round(GRIP_SEAT_Z - CUP_FOOT_Z, 4)
# Matches what the grasp skill derives for this cup (two thirds up a 0.114 m body,
# kept a pad clear of the rim), so the pour geometry below describes the grip that
# actually happens rather than a number the model was told to aim at.
SIDE_GRIP_Z = 0.077
# Side-grasp pitch. Exactly -pi/2 puts the commanded wrist on the edge of the
# Panda's joint range: the only solution that reaches it parks j5 on its +2.897
# stop, and the DLS IK lands in a second branch (j2 at -1.763, j6 at +3.753)
# whenever the hand arrives already folded. In that branch the achieved roll is
# 0.3-0.5 rad off, the pads hit the cup rim on the way down and lever it over -
# the 2026-11-26 run (logs/pour_yaw_pitch_run3.mp4). scripts/probe_reach.py
# replays the exact servo waypoints from that run's start pose with no cup in the
# scene: at -1.571 it stalls 3 times out of 3 (yaw +0.38..+0.59, z +2..4 cm,
# j2/j6 on their stops).
#
# -1.40 was measured to converge, but only from the SECOND attempt. At that pitch
# j6 reads back ON its 3.753 stop, so the first burst still lands in the branch:
# run4 and run5 both read back (0.433, +0.0695, 0.1422, yaw +0.2766,
# pitch -1.5432) - byte-identical - with the aside stage having moved the hand
# +8.6 cm in the WRONG y direction instead of the commanded -28 cm. A limitation
# that close to a stop cannot be steered around by staging.
#
# A sweep of 5 pitches x 2 passes at the old cup (x 0.44, aim 0.445, z 0.077)
# settled the choice: -1.35, -1.30, -1.25 and -1.20 all reached the aim on both
# passes (|dxyz| <= 3.3 mm), while -1.40 missed the FIRST pass by 13 mm and
# 0.27 rad of roll, with j2 and j6 both read back on their stops. The solution
# that works is not the top-down branch continued: it parks j5 on +2.897 and drops
# j6 to ~1.94, and that clamp leaks into roll - dyaw grew 0.014 / 0.023 / 0.037 /
# 0.057 rad as the pitch walked -1.35 / -1.30 / -1.25 / -1.20. 18 deg off
# horizontal still separates the pads along world y (a rotation about world y never
# moves that axis), still grips the body, and leaves the mouth leaning 0.32 rad
# toward the bowl (+x).
#
# RE-MEASURED at the current cup (x 0.54, aim 0.545) on 2026-11-27, and the reach
# does cost: -1.30 now FLIPS on its first pass (dx +24.5 mm, dy +53.2 mm, pitch
# 0.16 short, j6 on its 3.753 stop, cup tipped to 1.571 rad), so the branch
# boundary has moved up from -1.40 to -1.30 and -1.25 is the new "one step inside"
# setting - 2 of 2 passes within 12 mm and 0.097 rad. The clamp is also stronger:
# dyaw is 0.080 / 0.097 at -1.25 and 0.100 / 0.111 at -1.20, i.e. 6 deg of pad skew
# in the horizontal plane that this posture structurally cannot remove. That is why
# the alignment gate the notes quote is 0.12 rad and not 0.10: a genuinely bad
# align does not read 0.11, it reads 2.4 cm of x error and 5 cm of y.
SIDE_GRIP_PITCH = -1.25
# The commanded point is the pad-tip plane itself, so the aim is the cup centre;
# this small negative only cancels the measured RGB-D centroid bias.
SIDE_GRIP_OFFSET_X = -0.010
SIDE_HELD_ROOT_DROP = 0.072
# Held upright by its body, the mouth rides this far above the pad plane, and the
# roll sweeps it through that radius: with the grasp pitch held, a yaw of t lays the
# cup over by about t and puts the mouth ``this radius * sin(t)`` toward +y of the
# wrist. Over the pour window that is a 3 mm band, so ONE wrist spot covers the whole
# pour. The brief no longer turns that into "park the wrist 50 mm to -y of the bowl's
# centre": 50 mm is this cup at this grip height, and a number like that is right up
# until the vessel changes. It now says to put the MOUTH over the bowl and lets the
# image answer where the wrist goes.
MOUTH_REACH = round(CUP_RIM_Z - SIDE_GRIP_Z, 4)
POUR_Z = 0.22
# The bowl's authored cavity, mirrored from ``general_assets.make_bowl`` (the same
# "one fact in two files" the cup's bore already has). A bowl is a FUNNEL, so its
# inner radius is a function of height - the census cannot describe it with one
# disc: a parcel resting on the wall sits at a smaller radius the lower it is, and
# a single disc would call a wall-resting parcel spilled while calling a parcel
# under the rim poured. Its base is the asset's own origin (it rests on the table),
# so these numbers are already in the table frame - no foot term.
#
# Widened 2026-12-02 (150 -> 180 mm across): run13's parcels landed 87-109 mm off
# the bowl's centre and the old 75 mm rim was never in that distribution. The rim
# now starts at 0.630, 65 mm clear of the cup's outer wall at 0.565, and the
# derived search window's far edge is 0.845, still inside the 0.85 workspace.
BOWL_R_OUT = 0.090
BOWL_DEPTH = 0.066
BOWL_WALL = 0.004
BOWL_R_BASE = 0.034
BOWL_FLOOR_Z = 0.009
BOWL_RIM_DROP = 0.0025
BOWL_RIM_Z = BOWL_DEPTH
BOWL_R_FLOOR = round(BOWL_R_BASE - BOWL_WALL, 6)
BOWL_R_RIM = round(BOWL_R_OUT - BOWL_WALL, 6)
#: The pour is a ROLL, not a pitch. In a loaded side grasp this arm's pitch axis
#: saturates near -0.5 rad (j5 pinned at its +2.897 limit) after only ~0.7 rad of
#: travel, which lays the cup over POUR_PITCH_MAX_TILT - short of the angle at which
#: the cone's rim becomes the lowest point, so a pitch sweep dribbles at best and
#: usually nothing: run11 (2026-12-01) pressed pitch five times at two heights and
#: two reaches, gained zero, and left 9 of 13 parcels in the cup. With the grasp
#: pitch held, the ROLL lays the cup over about one-for-one, and a positive yaw
#: lays it toward +y, so that is the axis the notes send the model down.
# The pour window: what a roll sweep has to reach to empty THIS cup (64..68 deg of
# tilt), and what the governor will allow (1.65 rad). It is a reference for the
# tests and a bound for the pre-check - NOT a target, and deliberately not quoted
# to the model any more. "Sweep to 1.35 rad" hands a policy the answer; the brief
# now says to watch the parcels leave the mouth and to take one more step when a
# settle produces nothing, which is a question about what it can see. The numbers
# stay here so the tests can still prove the window is reachable, has slack at both
# ends, and never asks for a yaw the pre-check refuses.
POUR_YAW_START = 1.35  # cup tilt ~64 deg: the first step clears what the cone needs
POUR_YAW_END = 1.5  # cup tilt ~68 deg: a full pour, still inside the yaw bound
POUR_ROLL_STEP = 0.25  # == grasp_fsm.HELD_YAW_STEP, the governor's held-turn cap
POUR_PITCH_MAX_TILT = 40  # deg: all the pitch dim actually delivers under load
POUR_MIN_TILT = 60  # deg: past this the rim is the lowest point (probe_tilt)
POUR_START_TILT = 64  # deg: what the first roll step buys, 4 deg past the emptying angle
_ROI_MARGIN = 0.035

POUR_NOTES = (
    'SIDE GRASP: call servo_grasp with approach="side" and the cup\'s blob. The hand '
    "approach axis points along world +x, so the wrist leads in from the arm side and "
    "the pads separate along world y. The tool derives the tilt and grip height from "
    "the cup's extent - do not aim either yourself. It stages the approach: hover "
    "aside, rotate, lower to a checkpoint, then finish beside the body and close. "
    "Never descend upright onto the rim.\n"
    "THE GRASP RUNS ITSELF: a side grasp plays hover, lower, descend, insert, close "
    "- each from a measurement of the wrist, not from your numbers. Every phase "
    "reports itself. CLOSE means the jaws were TOLD to shut, not that the cup is in "
    "them: the command is held a beat so the pads can travel the last few mm. Send no "
    "close of your own, and do NOT lift on that report - lift only once the sensor "
    "reads HELD. A phase that refuses says why; re-read before retrying, and do not "
    "repeat the same descent from the same posture.\n"
    "CONTACT: judge a grip by MOTION, not by a number. The gap has to STOP changing "
    "while the hand holds still, and the cup has to come up WHEN the hand does - if it "
    "does not move with you, it is not in the jaws. A gap still travelling is the pads "
    "closing; one that settles and stays is the body. SEATING (wider than the cup) "
    "means they are still closing or perched on its rim: hold still, re-read; a raise "
    "is refused. A gap far NARROWER than the cup is one wall or air.\n"
    "LIFT: keep the grasp tilt (its report names it; state[eef] reads it back) and "
    "raise in small stages until the cup clears the table, reading the sensor between "
    "and checking near_rgb that it is still between the pads - the gap cannot see a "
    "cup sliding out sideways. A stable gap means the water is sloshing, not that the "
    "cup is safe.\n"
    "POUR GEOMETRY (ROLL, NOT PITCH): loaded, PITCH has almost no travel - a joint "
    f"limit stops it near -0.5 rad, about {POUR_PITCH_MAX_TILT} deg, short of the "
    "angle that makes the mouth the lowest point. The ROLL does: leave pitch at the "
    "grasp tilt and sweep the YAW, which lays the cup over by about the radians you "
    "ask, toward +y. So the mouth ends +y of the pads: park the wrist so the mouth "
    "arrives OVER the bowl, x level with its centre and a little -y of it, and pour "
    "LOW - z 0.15 is the footprint floor - so parcels drop in rather than bounce out. "
    f"Sweep yaw POSITIVE in <= {POUR_ROLL_STEP:.2f} rad steps, settling between, and "
    "stop on what you SEE: parcels leaving the mouth into the bowl. A pour that never "
    "started looks like one that finished, so when a settle sheds nothing, roll on "
    "another 0.15 rad and look again. Do NOT unroll WHILE POURING: the tilt you have "
    "is the tilt you asked for, not drift.\n"
    "SET DOWN: roll the yaw back to the grasp value AT HEIGHT in <= 0.25 steps - an "
    "OPEN is refused over 0.25 rad off (run13's rim landing) - travel "
    "BESIDE the bowl (the wrist is refused below z=0.15 there), descend to the grasp "
    "height, re-read the yaw against the grasp value, then open. Do not "
    "pre-compensate: send the pose you want and let the readback settle.\n"
    "WATER: ~34 loose 5 mm blue balls in the cup's cone, never grasp one.\n"
)

TASKS: dict[str, TaskSpec] = {
    "pour": TaskSpec(
        name="llm-pour",
        instruction=(
            "Grasp the small white cup by its BODY from the arm side and pour its "
            "water into the blue bowl, which sits far-side (+x) of the cup. Pour by "
            "ROLLING the wrist (the yaw dim), not by pitching it: the cup lays over "
            "toward +y. Approach along world +x "
            f"with pitch {SIDE_GRIP_PITCH:.2f} and yaw 0; the pads separate along world "
            "y. Do NOT descend upright onto the rim. Do NOT pour on the first "
            "lift. Right the cup, set it down, open the jaws and finish. The "
            "gripper command is BINARY: 0.0 closes, 1.0 opens."
        ),
        entities=(
            # Mirrored on 2026-11-26: the receiver now sits on the +x side, where an
            # upright cup pours between level and vertical, so the pour no longer needs
            # a sweep up at the tilt cap.
            # Both props moved 100 mm farther from the base on 2026-11-27
            # (0.44/0.62 -> 0.54/0.72) at the operator's request; the pair's 0.18 m
            # separation is unchanged, so the pour geometry is untouched. The derived
            # window's far edge becomes 0.830, and the workspace +x bound had to grow
            # with it: left at 0.75 the ``set_roi`` clamp would cut ~45 mm off the
            # bowl's far side, sliding the reported centroid ~23 mm arm-ward - exactly
            # where the model parks the wrist to pour.
            EntitySpec(slot="cube_2", kind="cup", pos=(0.54, 0.0, CUP_FOOT_Z), semantic="cup"),
            EntitySpec(slot="cube_3", kind="bowl", pos=(0.72, 0.0, 0.002), semantic="bowl"),
        ),
        water=WaterSpec(),
        target_slot="cube_2",
        workspace=(0.28, 0.85, -0.35, 0.35),
        # 1700 steps is 85 s of the 90 s clock, and the four phase allowances the
        # brief quotes (align+close 460, lift 130, pour 300, right+down 150) add up
        # to 1040. At the old 500 the plan did not fit its own cap: run6 spent 351
        # steps failing the align, then ran out mid-descent at z~0.2 with the jaws
        # still open, never touching the cup.
        #
        # The cap went 1500 -> 1700 on 2026-12-02 with the yaw step calibration
        # (_EEF_MAX_STEP 0.05 -> 0.0125 rad/step): a roll that used to be sized at 5
        # steps per 0.25 rad now gets 20, and run17's ~1.9 rad of total yaw travel
        # (pour out, pour back, right the cup) costs ~110 steps more than it did.
        max_steps=1700,
        episode_len_s=90.0,
        lift_z=0.10,
        object_z_max=0.15,
        grasp_height=SIDE_GRIP_Z,
        grasp_pitch=SIDE_GRIP_PITCH,
        grasp_offset=(SIDE_GRIP_OFFSET_X, 0.0),
        governor={
            "jaw_window": 0.075,
            "grip_window": round(SIDE_HELD_ROOT_DROP + 0.03, 3),
            "slip_sag": 0.03,
            "slip_drift": 0.035,
            "close_max_z": round(SIDE_GRIP_Z + 0.015, 3),
            "close_in_place_max_z": round(SIDE_GRIP_Z + 0.02, 3),
            "release_max_z": round(SIDE_GRIP_Z + 0.03, 3),
            # Off, deliberately. The simulator can read this cup's pose straight out
            # of the physics scene, and a latch that uses it catches a cup sliding
            # out of the jaws that the finger gap still describes as a grip - which
            # sounds like a feature until the same policy meets a cell that has a
            # gap sensor and a camera and nothing else. The pour is the demo that
            # has to survive that move, so it gives up the privileged signal here
            # and finds out now whether the fingers and the image are enough.
            "object_pose": False,
        },
        notes_extra=POUR_NOTES,
    ),
}


def _footprint(kind: str, water: WaterSpec | None) -> float:
    """Outer table-plane half-extent, including any water inside the cup."""
    if kind == "cup":
        reach = CUP_R_OUT
        if water is not None:
            reach = max(reach, water.bore_r_rim + water.radius)
        return reach
    if kind == "bowl":
        return BOWL_R_OUT
    return 0.028


def _layout(
    spec: TaskSpec,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float]]:
    """Derive a whole-prop search window and viewport centre from entity positions."""
    items = [(e, _footprint(e.kind, spec.water)) for e in spec.entities if e.slot]
    x0 = min(e.pos[0] - f for e, f in items)
    x1 = max(e.pos[0] + f for e, f in items)
    y0 = min(e.pos[1] - f for e, f in items)
    y1 = max(e.pos[1] + f for e, f in items)
    roi = (
        round(x0 - _ROI_MARGIN, 3),
        round(x1 + _ROI_MARGIN, 3),
        round(y0 - _ROI_MARGIN, 3),
        round(y1 + _ROI_MARGIN, 3),
    )
    view = (round((x0 + x1) / 2.0, 3), round((y0 + y1) / 2.0, 3), round(POUR_Z - 0.10, 3))
    return roi, view


def _look_at_ros(
    position: tuple[float, float, float], target: tuple[float, float, float]
) -> tuple[float, float, float, float]:
    """ROS camera quaternion whose optical axis points from ``position`` to ``target``."""
    forward = tuple(target[i] - position[i] for i in range(3))
    length = math.sqrt(sum(v * v for v in forward))
    if length == 0.0:
        raise ValueError("camera position and target must differ")
    fx, fy, fz = (v / length for v in forward)
    right_length = math.hypot(fx, fy)
    if right_length == 0.0:
        raise ValueError("camera look direction must not be vertical")
    rx, ry, rz = fy / right_length, -fx / right_length, 0.0
    dx, dy, dz = (fy * rz - fz * ry, fz * rx - fx * rz, fx * ry - fy * rx)
    trace = rx + dy + fz
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * scale
        qx = (dz - fy) / scale
        qy = (fx - rz) / scale
        qz = (ry - dx) / scale
    elif rx >= dy and rx >= fz:
        scale = math.sqrt(1.0 + rx - dy - fz) * 2.0
        qw = (dz - fy) / scale
        qx = 0.25 * scale
        qy = (ry + dx) / scale
        qz = (dy + fx) / scale
    elif dy >= fz:
        scale = math.sqrt(1.0 + dy - rx - fz) * 2.0
        qw = (fx - rz) / scale
        qx = (ry + dx) / scale
        qy = 0.25 * scale
        qz = (dz + fy) / scale
    else:
        scale = math.sqrt(1.0 + fz - rx - dy) * 2.0
        qw = (ry - dx) / scale
        qx = (rz + fx) / scale
        qy = (dz - fy) / scale
        qz = 0.25 * scale
    q_length = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    return tuple(q / q_length for q in (qx, qy, qz, qw))


def _near_camera_rig(centre: tuple[float, float, float]) -> dict[str, Any]:
    """Low oblique close-up that sees the cup body between both jaws."""
    target = (centre[0], centre[1], centre[2] + 0.035)
    position = (centre[0] + 0.220, centre[1] + 0.420, centre[2] + 0.160)
    return {
        "pos": position,
        "rot": _look_at_ros(position, target),
        "clipping_range": (0.05, 1.0),
        "focal_length": 24.0,
        "horizontal_aperture": 20.955,
    }


def _blob_clashes(spec: TaskSpec) -> list[str]:
    """Pairs of props whose table footprints overlap and may merge into one blob."""
    items = [(e, _footprint(e.kind, spec.water)) for e in spec.entities]
    out: list[str] = []
    for i, (a, fa) in enumerate(items):
        for b, fb in items[i + 1 :]:
            if abs(a.pos[0] - b.pos[0]) < fa + fb and abs(a.pos[1] - b.pos[1]) < fa + fb:
                gap = math.hypot(*(a.pos[k] - b.pos[k] for k in (0, 1))) - (fa + fb)
                out.append(
                    f"the {a.semantic} and the {b.semantic} overlap by "
                    f"{-gap * 1000:.0f} mm in the table plane"
                )
    return out


_ASSET_DIR = Path(__file__).resolve().parent / "generated_assets"
_ASSET_FILES = {"cup": "cup_small.usd", "bowl": "bowl.usd", "ball": "water_ball.usd"}


def _asset_kinds(spec: TaskSpec) -> set[str]:
    """Which generated assets a scene needs (the water ball rides along)."""
    kinds = {e.kind for e in spec.entities}
    if spec.water is not None:
        kinds.add("ball")
    return kinds


def _ensure_assets_offline(kinds: set[str]) -> dict[str, Path]:
    """Return asset paths, generating missing USDs in a pxr-safe subprocess."""
    paths = {k: _ASSET_DIR / _ASSET_FILES[k] for k in kinds}
    if any(not p.is_file() for p in paths.values()):
        script = _ASSET_DIR.parent / "general_assets.py"
        print(f"generating the demo USDs in a subprocess: {script}", flush=True)
        proc = subprocess.run(
            [sys.executable, str(script)], capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"general_assets.py failed (exit {proc.returncode}):\n{proc.stderr[-2000:]}"
            )
        print(proc.stdout.strip(), flush=True)
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise RuntimeError(f"asset generation produced no {missing}")
    return paths


def _bore_radius(water: WaterSpec, z: float) -> float:
    """Radius of the cup's tapered bore at height ``z`` (world z, cup on its foot)."""
    span = CUP_RIM_Z - water.bore_floor_z
    t = min(max((z - water.bore_floor_z) / span, 0.0), 1.0)
    return water.bore_r_floor + t * (water.bore_r_rim - water.bore_r_floor)


def _bowl_inner_radius(z: float) -> float:
    """Radius of the bowl's cavity at table height ``z``.

    The same curve ``general_assets.make_bowl`` lathes and collides: flat at
    ``BOWL_R_FLOOR`` below the cavity floor, the funnel's sine above it, and
    ``BOWL_R_RIM`` from the lip up. A parcel's CENTRE inside this radius is inside
    the bowl - a resting parcel never has its centre past the wall it rests on.
    """
    span = BOWL_RIM_Z - BOWL_RIM_DROP - BOWL_FLOOR_Z
    t = (z - BOWL_FLOOR_Z) / span
    if t <= 0.0:
        return BOWL_R_FLOOR
    if t >= 1.0:
        return BOWL_R_RIM
    return BOWL_R_FLOOR + (BOWL_R_RIM - BOWL_R_FLOOR) * math.sin(0.5 * math.pi * t)


def _water_positions(
    cup_pos: tuple[float, float, float], water: WaterSpec
) -> list[tuple[float, float, float]]:
    """Stagger a ball stack inside the cup's cone (world-frame spawn positions).

    Each layer's grid is bounded by the bore AT THAT LAYER'S HEIGHT, not by one
    fill radius: the bore narrows going down, so a single radius either floats the
    bottom parcels in the wall or crowds them out of the top.
    """
    pts: list[tuple[float, float, float]] = []
    step = water.spacing
    for layer in range(water.layers):
        z = cup_pos[2] + water.z0 + layer * step * 0.87 + 0.002
        fill = _bore_radius(water, z) - water.radius - 0.0005
        if fill <= 0.0:
            continue
        offset = 0.0 if layer % 2 == 0 else step / 2.0
        n = math.floor(fill / step)
        for gx in range(-n, n + 1):
            for gy in range(-n, n + 1):
                x = gx * step + offset * 0.577
                y = gy * step + offset
                if math.hypot(x, y) <= fill:
                    pts.append((cup_pos[0] + x, cup_pos[1] + y, z))
    return pts


def _water_entities(spec: TaskSpec) -> list[tuple[str, str, tuple[float, float, float]]]:
    """Fake-water parcels as ``(scene attribute, prim_path, initial position)``."""
    if spec.water is None:
        return []
    cup = next(e for e in spec.entities if e.slot == spec.target_slot)
    entities: list[tuple[str, str, tuple[float, float, float]]] = []
    for i, pos in enumerate(_water_positions(cup.pos, spec.water)):
        name = f"water_{i:02d}"
        entities.append((name, f"{{ENV_REGEX_NS}}/{name}", pos))
    return entities


def _make_scene_hook(spec: TaskSpec, assets: dict[str, Path]) -> Any:
    """Build the scene hook: swap entity slots for generated props, add water."""

    def hook(env_cfg: Any) -> None:
        from isaaclab.assets import RigidObjectCfg
        from isaaclab.sim.schemas.schemas_cfg import RigidBodyPropertiesCfg
        from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg

        props = RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        )
        # A parcel must stop where it lands. IsaacLab writes these damping values
        # onto the rigid body it builds, so they have to be here too and not only
        # in the USD: ``RigidBodyPropertiesCfg`` defaults are 0.0 and an explicit
        # 0 overwrites the authored attribute. Run13's 223 x 583 mm spread is what
        # 0/0 looks like - rolling is the ball's dominant motion and friction does
        # not touch it.
        parcel_props = RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=15.0,
            max_linear_velocity=3.0,
            max_depenetration_velocity=0.5,
            disable_gravity=False,
            linear_damping=0.3,
            angular_damping=1.2,
        )
        scene = env_cfg.scene
        for ent in spec.entities:
            cfg_obj = getattr(scene, ent.slot)
            cfg_obj.spawn = UsdFileCfg(
                usd_path=str(assets[ent.kind]),
                scale=(1.0, 1.0, 1.0),
                rigid_props=props,
                semantic_tags=[("class", ent.semantic)],
            )
            cfg_obj.init_state = RigidObjectCfg.InitialStateCfg(pos=list(ent.pos), rot=[0, 0, 0, 1])
        if spec.water is not None:
            for name, prim_path, pos in _water_entities(spec):
                setattr(
                    scene,
                    name,
                    RigidObjectCfg(
                        prim_path=prim_path,
                        spawn=UsdFileCfg(
                            usd_path=str(assets["ball"]),
                            scale=(1.0, 1.0, 1.0),
                            rigid_props=parcel_props,
                            semantic_tags=[("class", "water")],
                        ),
                        init_state=RigidObjectCfg.InitialStateCfg(pos=list(pos), rot=[0, 0, 0, 1]),
                    ),
                )
        remaining = {e.slot for e in spec.entities}
        for slot in ("cube_1", "cube_2", "cube_3"):
            if slot not in remaining:
                getattr(scene, slot).init_state = RigidObjectCfg.InitialStateCfg(
                    pos=list(spec.distractor_pos), rot=[0, 0, 0, 1]
                )
        if getattr(env_cfg, "events", None) is not None:
            env_cfg.events.randomize_cube_positions = None

    return hook


def _base_notes(spec: TaskSpec) -> str:
    """Shared readout/binding/tool rules plus backend-specific task notes."""
    slots = ", ".join(f"the {e.semantic}" for e in spec.entities)
    close_z = spec.governor.get("close_max_z", 0.03)
    open_z = spec.governor.get("release_max_z", 0.035)
    return (
        "EEF CONTROL: move_to takes absolute [x, y, z] in metres (robot base "
        "frame), a grasp yaw in radians about +z, a tilt pitch in radians about "
        "+y, and a gripper switch; state[eef] reads back "
        "[x, y, z, yaw, pitch, grip].\n"
        f"TASK: {spec.instruction} Objects in the workspace: {slots}. Decide "
        "from the numbers the sensing lines report and the images - nothing "
        "else tells you where anything is.\n"
        "OBJECT READOUT: every observation enumerates the foreground blobs - one "
        "`object[i]:` line per blob (largest first), each with a `handle[i]:` "
        "sub-line: centroid x/y/z and bbox size in the base frame (RGB-D derived), "
        "within the current search window (see SET_ROI).\n"
        "BINDING (the target is YOUR choice, not the perception's): match the "
        "instruction's words to the blobs - shape/colour to what base_rgb shows, "
        "spatial words to centroid x/y (down in the image = larger x, right = larger "
        "y). Do every comparison and tool call against ONE blob's lines.\n"
        "SERVO_GRASP TOOL (your aligner): servo_grasp(note=..., blob=<i>, "
        'approach="side" or "top") perceives blob i from RGB-D and returns absolute '
        "waypoints onto its body. 'side' grips a tall object by the body from the arm "
        "side, keeping it upright, and picks the tilt and grip height from the "
        "object's extent - compute neither. 'top' descends from above. Call it while "
        "the arm is clear of the objects. After it plays, compare state[eef] with the "
        "point its report names.\n"
        "SET_ROI TOOL (your view framer): set_roi(x_min, x_max, y_min, y_max, note) "
        "moves the depth search window (base-frame metres, clamped to the reachable "
        "workspace); re-read the object lines after. A window that CUTS an object "
        "deletes part of its surface, sliding its centroid inward, and the line gains "
        "a `cut:` sub-line: never aim at a cut centroid - leave each graspable blob "
        "half a width of margin on all four sides.\n"
        "DEGRADE: `no protrusion detected` or absent handle lines are fine - this task "
        "grips bodies. NOT DETECTED means the foreground is polluted (usually the "
        "arm): re-check with an image.\n"
        "GRIPPER: state[eef]'s grip number is "
        "your LAST COMMAND, not the measured opening (pads on an object never "
        "reach 0.0); read the real gap from the grasp sensor line.\n"
        "GRASP SENSOR: every observation carries a `grasp sensor:` line - HELD "
        "/ SLIPPING / NOTHING HELD with the finger gap in mm. Trust the gap over the "
        "flag flicker, and do not re-open/re-close to re-check (~80 steps each).\n"
        "GOVERNOR (enforced in code; a refusal costs nothing and states why): "
        f"close only at z <= {close_z} - or in place, a gripper-only move with no "
        "x/y/z target at the grasp height the notes give; "
        "raises while held are capped per move against the READBACK, so ask for the "
        "cap and let the next move start from where the last one landed "
        f"(a single ask is not a promise); OPEN refused above "
        f"z {open_z} while HELD - set it down first; yaw turns <= 0.25 rad per held "
        "move (the wrist rolls) and at hover only when empty; PITCH "
        "changes only at a MEASURED z >= "
        "0.20 while holding - give z in the same move so a stage never sags the "
        "next one under it; an empty wrist may right itself in free space.\n"
        "MOTION: a move is not finished when the command returns - sleep, then judge "
        "the readback where it settled, and never repeat a target already sent. A "
        "readback lagging the setpoint is normal; it closes in.\n"
        "CAMERAS: base_rgb/base_depth: wide view, BRIGHT = NEAR, right = +y, "
        "down = +x. near_rgb: oblique close-up for jaw/cup visibility, not "
        "base-frame directions.\n"
        f"BUDGET: {spec.max_steps} steps: align+close ~460, lift ~130, pour "
        "~300, right+down ~150. One stalled align can be retried from clear air, "
        "not from a nudge in place.\n"
        "PROCEDURE (one phase per move; re-read state, sensors and an image after "
        "each):\n"
        "1. LOOK: read base_rgb, apply BINDING, remember which object[i] is "
        "the cup and which is the bowl.\n"
        "2. ALIGN: with the arm at rest, servo_grasp(blob=<cup i>, "
        'approach="side"). The tool owns the tilt and grip height and plays through '
        "to the close; send no close after it. A phase that stops short may have "
        "brushed the cup - re-read before retrying.\n"
        "3. CLOSE (top grasp only): gripper 0.0, sleep, read the sensor. A gap well "
        f"under the object's own width is air or one wall - get back to z <= {close_z}, "
        "open there, re-align, and never lift on it.\n"
        "4. LIFT: staged raises to z ~0.22, capped per move, sensor after each; a "
        "swing or slosh with a stable gap is normal.\n"
        "5-7. POSITION, POUR, RIGHT: follow the task notes for the stand-off, the "
        "roll angle and the stage size; sleep and re-read state[eef] "
        "between stages, watching near_rgb for the held cup.\n"
        "8. SET DOWN: move to a clear spot, return to the grasp orientation, command "
        "the grasp height the notes give (the base lands on the table there), open, "
        "raise the empty hand away. Done.\n" + spec.notes_extra
    )


def _pour_report(emb: Any, spec: TaskSpec) -> None:
    """Print privileged simulator water telemetry; never determine task success."""
    if spec.water is None:
        return
    env = getattr(emb, "_env", None)
    if env is None:
        return
    try:
        scene = env.unwrapped.scene
        water = spec.water
        if water is None:
            return
        cup = next(e for e in spec.entities if e.slot == spec.target_slot)
        bowl = next((e for e in spec.entities if e.kind == "bowl"), None)
        if bowl is None:
            return
        cx, cy, cz = (float(v) for v in scene[cup.slot].data.root_pos_w[0])
        bx, by, bz = (float(v) for v in scene[bowl.slot].data.root_pos_w[0])
        parcels = _water_entities(spec)
        # Within 20 deg of horizontal counts as a side grasp: the pads still
        # separate along y and the body is gripped from the arm side, which is
        # what decides where the cup's root rides below the wrist.
        side_grasp = (
            spec.grasp_pitch is not None and abs(abs(spec.grasp_pitch) - math.pi / 2) <= 0.35
        )
        held_root_drop = SIDE_HELD_ROOT_DROP if side_grasp else HELD_ROOT_DROP
        in_bowl = in_cup = stray = above = 0
        zs: list[float] = []
        for name, _, _ in parcels:
            x, y, z = (float(v) for v in scene[name].data.root_pos_w[0])
            zs.append(z)
            reach = math.hypot(x - bx, y - by)
            # Heights are measured from the BOWL'S OWN ROOT, not from world 0. The
            # bowl settles onto the bench with its root at z~-0.004 (the collision
            # surface of the bench sits below the world origin), so a parcel resting
            # on its floor reads z=0.007 in world z - and a world-z test called all
            # seven of run13's parcels "under the bowl" while they sat in it. The
            # cavity is authored about the asset's own origin, so that is the frame
            # to score in. One parcel RADIUS of slack absorbs how deep a 5 mm sphere
            # settles into the floor slab; a parcel pushed UNDER the bowl is a whole
            # floor thickness (8 mm) below the threshold, so it still reads as lost.
            lift = z - bz
            if reach <= _bowl_inner_radius(lift) and lift <= BOWL_RIM_Z:
                # Inside the bowl means inside its CAVITY, not inside a disc around
                # it: the wall slopes, so the radius a parcel can sit at depends on
                # how high it is. Under the cavity floor is the table in the bowl's
                # shadow (only reachable if the bowl is lifted), never a pour.
                if lift >= BOWL_FLOOR_Z - water.radius:
                    in_bowl += 1
                else:
                    stray += 1
                    print(
                        f"[pour] ball under the bowl {name}: z={z:.3f} "
                        f"({lift:+.3f} above its base, floor at {BOWL_FLOOR_Z:.3f})",
                        flush=True,
                    )
            elif reach <= BOWL_R_RIM and lift > BOWL_RIM_Z:
                # Over the mouth but up at jaw height: still in the cup. The
                # 2026-11-27 probe read 14/14 "poured" that way.
                above += 1
            elif math.hypot(x - cx, y - cy) <= 0.035:
                in_cup += 1
            else:
                stray += 1
                print(f"[pour] stray ball {name}: x={x:.3f} y={y:.3f} z={z:.3f}", flush=True)
        print(
            f"[pour] CENSUS of {len(parcels)} balls: {in_bowl} in the bowl ("
            f"x={bx:.3f}, base z={bz:+.3f} - heights are read from that base), "
            f"{in_cup} still in the cup (x={cx:.3f}), {stray} on the "
            f"table; cup z={cz:.3f} (on the table ~0.00, in the jaws "
            f"~{POUR_Z - held_root_drop:.2f}, below 0.00 = off it), ball z "
            f"{min(zs):.3f}..{max(zs):.3f}",
            flush=True,
        )
        if above:
            print(
                f"[pour] {above} ball(s) inside the bowl's mouth but still above its rim "
                f"(z > {BOWL_RIM_Z:.3f}): held over the mouth, not poured",
                flush=True,
            )
    except Exception as exc:  # a census must never be the reason a run dies
        print(f"[pour] ball census unavailable ({exc!r})", flush=True)
