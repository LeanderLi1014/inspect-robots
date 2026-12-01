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
    spacing: float = 0.0056
    layers: int = 2
    #: Centre height of the first layer. The bore floor is 3 mm below it, so the
    #: bottom layer rests on the cone's floor circle rather than hovering.
    z0: float = 0.109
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
# wrist. Over the pour window that is a 3 mm band, so one wrist spot covers it - and
# the wrist belongs that far -y of the bowl's centre.
MOUTH_REACH = round(CUP_RIM_Z - SIDE_GRIP_Z, 4)
POUR_Z = 0.22
BOWL_R_OUT = 0.075
# The census scores a parcel as poured when it lands this close to the bowl
# centre - tighter than the bowl's own inner wall, so a spill down the outside
# of it never counts. The pour geometry is sized against this disc, not the wall.
CENSUS_BOWL_R = 0.055
# A parcel within that disc but ABOVE this height is not in the bowl at all: it is
# still inside a cup held over the mouth. The 2026-11-27 probe read 14/14 "poured"
# that way while every parcel sat at z~0.16 in the jaws, so the census needs z too.
CENSUS_BOWL_Z = 0.045
#: The pour is a ROLL, not a pitch. In a loaded side grasp this arm's pitch axis
#: saturates near -0.5 rad (j5 pinned at its +2.897 limit) after only ~0.7 rad of
#: travel, which lays the cup over POUR_PITCH_MAX_TILT - short of the angle at which
#: the cone's rim becomes the lowest point, so a pitch sweep dribbles at best and
#: usually nothing: run11 (2026-12-01) pressed pitch five times at two heights and
#: two reaches, gained zero, and left 9 of 13 parcels in the cup. With the grasp
#: pitch held, the ROLL lays the cup over about one-for-one, and a positive yaw
#: lays it toward +y, so that is the axis the notes send the model down.
POUR_YAW_START = 1.2  # cup tilt ~60 deg: the first step of the roll that empties
POUR_YAW_END = 1.5  # cup tilt ~68 deg: a full pour, still inside the yaw bound
POUR_ROLL_STEP = 0.25  # == grasp_fsm.HELD_YAW_STEP, the governor's held-turn cap
POUR_PITCH_MAX_TILT = 40  # deg: all the pitch dim actually delivers under load
POUR_MIN_TILT = 60  # deg: past this the rim is the lowest point (probe_tilt)
_ROI_MARGIN = 0.035

POUR_NOTES = (
    'SIDE GRASP: call servo_grasp with approach="side" and the cup\'s blob. The hand '
    "approach axis points along world +x, so the wrist leads in from the arm side and "
    "the pads separate along world y. The tool derives the tilt and the grip height "
    "from the cup's own extent and names both in its report - do not aim a height or "
    "an angle yourself. It stages the approach: hover aside, rotate, lower to a "
    "checkpoint, then finish beside the body and close. Never descend upright onto "
    "the rim.\n"
    "THE GRASP RUNS ITSELF: a side grasp plays in phases - hover, lower, descend, "
    "insert, close - each starting from a measurement of the wrist, not from your "
    "numbers. Every phase reports itself. When the report says the jaws are closing "
    "the cup is held: lift it, and do NOT send your own close. A phase that refuses "
    "says why, and the hand may have brushed the cup on the way - re-read it before "
    "retrying, and do not repeat the same descent from the same posture.\n"
    "CONTACT: the measured side grasp settles at a 43-49 mm gap. A 40-52 mm gap "
    "with HELD is a body grip; a gap under 40 mm is one wall or air. The cup root "
    f"sits about {1000 * SIDE_HELD_ROOT_DROP:.0f} mm below the wrist in this pose. Do "
    "not re-open/re-close to test it.\n"
    "LIFT: keep the tilt the grasp used (its report says what it was, and state[eef] "
    "reads it back) and raise in small stages until the cup is well clear of the "
    "table, reading the sensor after each stage. A stable gap means the water is "
    "sloshing, not that the cup is lost.\n"
    "POUR GEOMETRY (ROLL, NOT PITCH): loaded, PITCH has almost no travel - it sits "
    f"near -0.5 rad (j5 at its limit) and lays the cup over only ~{POUR_PITCH_MAX_TILT} "
    f"deg, short of the ~{POUR_MIN_TILT} deg the mouth needs. The ROLL does: leave "
    "pitch at the grasp tilt and sweep the YAW, which lays the cup over by about the "
    f"radians you ask ({POUR_YAW_START:.1f} ~ {POUR_MIN_TILT} deg, {POUR_YAW_END:.1f} ~ "
    "68 deg), and a POSITIVE yaw lays it toward +y. So the mouth ends +y of the pads: "
    f"park the wrist {1000 * MOUTH_REACH:.0f} mm to -y of the bowl's CENTRE, x level "
    "with it, and pour LOW - z 0.15 is the footprint floor - so parcels drop in rather "
    f"than bounce out. Sweep yaw POSITIVE in <= {POUR_ROLL_STEP:.2f} rad steps with a "
    "settle between, stopping as soon as parcels leave; they keep the swing, so aim a "
    "few cm further -y. Do NOT unroll the roll toward zero: 0.3-0.8 rad IS the tilt "
    "you came for, not drift.\n"
    "SET DOWN: after the pour roll the yaw back toward the grasp posture AT HEIGHT, "
    "travel to a clear spot BESIDE the bowl (the wrist is refused below z=0.15 inside "
    "its footprint), descend to the side-grasp height, then open. Opening is refused "
    "above the release gate.\n"
    "WATER: ~13 loose 5 mm blue balls in the cup's shallow cone, never grasp one.\n"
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
        max_steps=1500,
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
        parcel_props = RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=30.0,
            max_linear_velocity=3.0,
            max_depenetration_velocity=0.5,
            disable_gravity=False,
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
        "`object[i]:` line per blob (largest first), each with its `handle[i]:` "
        "sub-line: centroid x/y/z and bbox size in the base frame (RGB-D derived), "
        "all within the current search window (see SET_ROI).\n"
        "BINDING (the target is YOUR choice, never the perception's): bind the "
        "instruction's words to the blobs - shape/colour words to what "
        "base_rgb shows, spatial words to centroid x/y (down in the image = "
        "larger x, right = larger y). Do every comparison, subtraction and tool "
        "call against ONE blob's own lines - never mix blobs.\n"
        "SERVO_GRASP TOOL (your aligner): servo_grasp(note=..., blob=<i>, "
        'approach="side" or "top") perceives blob i from RGB-D and returns '
        "absolute waypoints onto its body. 'side' grips a tall object by its body from "
        "the arm side and keeps it upright: the tool chooses the tilt and the grip "
        "height from the object's own extent and this arm's reach, and its report "
        "names both, so compute neither. 'top' descends onto the object from "
        "above. Call it while the arm is still clear of the objects - once the hand "
        "looms over them the depth foreground sees the arm. After it plays, compare "
        "state[eef] with the point its report names.\n"
        "SET_ROI TOOL (your view framer): set_roi(x_min, x_max, y_min, y_max, "
        "note) moves the depth search window (base-frame metres, clamped by "
        "code to the reachable workspace); re-read the object lines after. A "
        "window that CUTS through an object deletes part of its surface, so its "
        "centroid slides toward the window's interior and the line gains a `cut:` "
        "sub-line saying so: never aim at a cut centroid - leave every graspable "
        "blob its own half width of margin on all four sides.\n"
        "DEGRADE: `no protrusion detected` or absent handle lines are fine - this "
        "task grips bodies. An object line saying NOT DETECTED means the "
        "foreground is polluted (usually the arm): re-check with an image.\n"
        "GRIPPER: state[eef]'s grip number is "
        "your LAST COMMAND, not the measured opening (pads on an object never "
        "reach 0.0); read the real gap from the grasp sensor line.\n"
        "GRASP SENSOR: every observation carries a `grasp sensor:` line - HELD "
        "/ SLIPPING / NOTHING HELD with the finger gap in mm. Trust the gap "
        "over the flag flicker. Do NOT re-open/re-close the gripper to "
        "'re-check' (each cycle costs ~80 steps).\n"
        "GOVERNOR (enforced in code; a refusal costs nothing and states why): "
        f"close only at z <= {close_z} - or in place, a gripper-only move with no "
        "x/y/z target at the grasp height the notes give; "
        "raises while held cap ~4.5 cm per move "
        f"vs the READBACK (lags ~1 cm - ask ~4.2); OPEN refused above "
        f"z {open_z} while HELD - set it down first; yaw turns <= 0.25 rad per held "
        "move (the wrist rolls) and at hover only when empty; PITCH "
        "changes only at a MEASURED z >= "
        "0.20 while holding - give z in the same move so a stage never sags the "
        "next one under it; an empty wrist may right itself in free space.\n"
        "MOTION & LAG: IK converges ~4 cm/s: after a move > ~2 cm, sleep(1.0), "
        "judge the settled readback, and never repeat the target.\n"
        "CAMERAS: base_rgb/base_depth: wide view, BRIGHT = NEAR, right = +y, "
        "down = +x. near_rgb: oblique close-up for jaw/cup visibility, not "
        "base-frame directions.\n"
        f"BUDGET: {spec.max_steps} steps: align+close ~460, lift ~130, pour "
        "~300, right+down ~150. One stalled align can be retried from clear air, "
        "not from a nudge in place.\n"
        "PROCEDURE (one phase per move; re-read state[eef], sensing lines, "
        "grasp sensor and an image after every move):\n"
        "1. LOOK: read base_rgb, apply BINDING, remember which object[i] is "
        "the cup and which is the bowl.\n"
        "2. ALIGN: with the arm at rest, servo_grasp(blob=<cup i>, "
        'approach="side"). The tool owns the tilt and the grip height and its '
        "report names them; the side grasp then plays its own phases through to the "
        "close, so do not send a close of your own after it. A phase that stops short "
        "may have brushed the cup - re-read it before trying again.\n"
        "3. CLOSE (top grasp only): gripper 0.0, sleep, read the sensor (expect HELD at the "
        "gap the task notes call good). A gap well under the object's own width "
        "means air or a single wall: the latch "
        f"still calls that HELD, so get back to z <= {close_z}, open there, then "
        "re-align - never lift on it. NOTHING HELD: re-align once more, then "
        "accept and report.\n"
        "4. LIFT: staged raises to z ~0.22, capped ~4.2 cm each, sensor after "
        "each. Swing/slosh with a stable gap is normal.\n"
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
        cup = next(e for e in spec.entities if e.slot == spec.target_slot)
        bowl = next((e for e in spec.entities if e.kind == "bowl"), None)
        if bowl is None:
            return
        cx, cy, cz = (float(v) for v in scene[cup.slot].data.root_pos_w[0])
        bx, by = (float(v) for v in scene[bowl.slot].data.root_pos_w[0][:2])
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
            if math.hypot(x - bx, y - by) <= CENSUS_BOWL_R:
                # Inside the disc is not inside the bowl: a cup held over the mouth
                # has its parcels there while they are still in the jaws.
                if z <= CENSUS_BOWL_Z:
                    in_bowl += 1
                else:
                    above += 1
            elif math.hypot(x - cx, y - cy) <= 0.035:
                in_cup += 1
            else:
                stray += 1
                print(f"[pour] stray ball {name}: x={x:.3f} y={y:.3f} z={z:.3f}", flush=True)
        print(
            f"[pour] CENSUS of {len(parcels)} balls: {in_bowl} in the bowl ("
            f"x={bx:.3f}), {in_cup} still in the cup (x={cx:.3f}), {stray} on the "
            f"table; cup z={cz:.3f} (on the table ~0.00, in the jaws "
            f"~{POUR_Z - held_root_drop:.2f}, below 0.00 = off it), ball z "
            f"{min(zs):.3f}..{max(zs):.3f}",
            flush=True,
        )
        if above:
            print(
                f"[pour] {above} ball(s) inside the bowl's disc but still above its rim "
                f"(z > {CENSUS_BOWL_Z:.3f}): held over the mouth, not poured",
                flush=True,
            )
        print(
            f"[pour] CENSUS of {len(parcels)} balls: {in_bowl} in the bowl ("
            f"x={bx:.3f}), {in_cup} still in the cup (x={cx:.3f}), {stray} on the "
            f"table; cup z={cz:.3f} (on the table ~0.00, in the jaws "
            f"~{POUR_Z - held_root_drop:.2f}, below 0.00 = off it), ball z "
            f"{min(zs):.3f}..{max(zs):.3f}",
            flush=True,
        )
    except Exception as exc:  # a census must never be the reason a run dies
        print(f"[pour] ball census unavailable ({exc!r})", flush=True)
