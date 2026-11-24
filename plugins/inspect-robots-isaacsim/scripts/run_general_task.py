"""General task runner: one configurable LLM-manipulation demo, video first.

This is the reusable shell the follow-up tasks all live in. Changing WHAT the
agent does should be a CONFIG edit (the TASKS registry + instruction below),
not an architecture edit: the perception sensing lines, the ``servo_grasp`` /
``set_roi`` tools, the grasp governor and the 6-D ``[x, y, z, yaw, pitch,
gripper]`` action space are shared, and the LLM binds the instruction to the
enumerated ``object[i]`` lines at run time.

Shipped task: ``pour`` - grasp the (procedural, graspable-bodied) cup by its
body, lift it, tilt with the pitch dim to pour its water balls into the bowl,
set the cup back down. No scorer gate: the deliverable is the MP4 and the
grade is human eyes on the video.

Run on the host terminal (GPU + display):

    source .env   # DEEPSEEK_API_KEY at the repo root
    /media/li/1/isaac6_env/bin/python scripts/run_general_task.py --task pour

Ad-hoc instruction experiments (same scene, different goal text):

    /media/li/1/isaac6_env/bin/python scripts/run_general_task.py --instruction "..."
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from grasp_fsm import GovernedEmbodiment, cube_lifted
from inspect_robots_agent import LLMAgentPolicy

from inspect_robots import eval
from inspect_robots.scene import Scene
from inspect_robots.scorer import episode_length, success_at_end
from inspect_robots.task import Epochs, Task

RECORD_VIDEO = True


# --------------------------------------------------------------------------- #
# TASK CONFIG - edit here to change the demo, nowhere else.
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EntitySpec:
    """One scene object: which stock entity slot it borrows and where it lands."""

    slot: str  # stock stack-scene entity reused (governor/scorer track it)
    kind: str  # generated asset name: "cup" | "bowl"
    pos: tuple[float, float, float]
    semantic: str


@dataclass(frozen=True)
class WaterSpec:
    """Fake water: rigid blue balls hex-stacked inside the cup at spawn.

    ``radius`` is a MIRROR of ``general_assets.make_ball``'s authored radius -
    the two files cannot import each other (pxr), so a regression test keeps
    them together. Getting it wrong silently mis-tunes the grid and lies to the
    prompt about what the camera is supposed to see.

    ``fill_radius`` is a mirror too, of the cup's INNER LINER: ``make_cup`` puts
    a near-frictionless ring of colliders just inside the wall with its face at
    19 mm, so a parcel whose surface reaches past ``fill_radius + radius`` spawns
    inside a collider and PhysX flings it out of the cup at the depenetration
    cap before the episode has even begun.
    """

    radius: float = 0.005
    spacing: float = 0.011  # ball pitch in-plane and between layers
    layers: int = 3
    fill_radius: float = 0.013  # keep parcels clear of the inner liner (19 mm)
    #: Stack in the UPPER half of the 135 mm beaker. The pour cost is the climb from
    #: the parcels to the lip, so starting them 25 mm under the rim keeps the run
    #: inside the 1.7 rad band the pinch survives; from the floor of a tall cup the
    #: climb would push the threshold past anything the grasp holds.
    z0: float = 0.090  # first layer height (above the inner floor)


@dataclass(frozen=True)
class TaskSpec:
    """Everything a demo needs: scene, perception windows, tolerances, prompt."""

    name: str
    instruction: str
    entities: tuple[EntitySpec, ...]
    water: WaterSpec | None
    target_slot: str  # governor + scorer entity (the thing to grasp)
    workspace: tuple[float, float, float, float]  # set_roi hard clamp
    max_steps: int
    episode_len_s: float
    lift_z: float  # telemetry goal for the reference cup_lifted score
    notes_extra: str  # task-specific prompt sections appended after the base
    #: Foreground ceiling (metres) for the depth enumeration: anything taller is
    #: the wrist/arm column, not a prop. Keeps the arm from welding the scene
    #: into one blob; costs the held object from the readout once it is lifted.
    object_z_max: float | None = None
    #: The z the prompt tells ``servo_grasp`` to aim at. It is NOT "as low as
    #: possible": a commanded z under the arm's floor buys nothing (the pads are
    #: already alongside the body) and the solver pays for it by dragging the
    #: readback laterally, which shoves the object. Set it at the measured floor.
    grasp_height: float = 0.02
    governor: dict[str, float] = field(default_factory=dict)
    distractor_pos: tuple[float, float, float] = (0.5, 0.30, 0.0203)
    video_prefix: str = "logs/pour"
    #: The point the human-facing Kit viewport centres on: the middle of the props,
    #: at the height the hand works. Like the search window it is DERIVED from
    #: ``entities`` (see ``_layout``), because every hand-written layout value is a
    #: silent promise that the props will stay where they were first placed.
    #: ``view_zoom`` is how far to dolly in; ``view_zoom >= 1`` leaves the framing
    #: to Isaac. The desktop viewport opens ~10 m up the world diagonal by default,
    #: which puts the table and arm inside a tenth of the frame.
    view_zoom: float = 0.3


# --------------------------------------------------------------------------- #
# THE GRIPPER'S OWN GEOMETRY, measured out of the stock Panda USD (pxr, reading
# the collider prims in the hand frame) - not inferred from a run. Every height
# gate and every number the notes quote about "where the pads are" is derived
# from these, because 17 live runs could not settle it from readings alone.
# --------------------------------------------------------------------------- #
#: The task observes ``ee_frame`` = ``panda_hand`` + this along the hand's own +z,
#: which points at the fingertips, so the reported z IS the fingertip plane.
EE_FRAME_TO_HAND = 0.1034
#: Finger collider: hand-frame z 58.5..112.2 mm, and the hand's +z points at the
#: fingertips - i.e. DOWN. Relative to the reported z the pads therefore reach
#: 8.8 mm BELOW the readback (their tips) and 44.9 mm ABOVE it (their roots).
PAD_BELOW_TIP = 0.1122 - EE_FRAME_TO_HAND  # 0.0088
PAD_ABOVE_TIP = EE_FRAME_TO_HAND - 0.0585  # 0.0449
#: THE JAW LINE IS THE HAND'S OWN y, NOT ITS x. Two independent reads of the USD
#: agree: the finger colliders grow OUTWARD from an inner face at the joint
#: (left finger y 0..26.4 mm, right mirrored) and are only 21 mm across in x, and
#: pxr resolves the declared prismatic axes - both written ``axis=X`` under a
#: localRot0 of +/-90 deg about x - to hand +y and hand -y. The base quat
#: (1,0,0,0) maps hand y onto world y, which is the axis pitch rotates about, so an
#: UPRIGHT wrist (yaw=0) already presses the two sides the tilt swings between;
#: turning a quarter circle puts the jaw line IN the tilt plane instead.
#: The hand body's own collider spans x +/-31.6 mm, y -10.4..+10.0 mm and runs to
#: hand-frame z +66 mm (toward the fingers), so its underside is a 63 x 20 mm pad
#: 37.4 mm ABOVE the reported z. 31.6 mm of that reaches past this cup's 20 mm
#: bore, which is what stops a descent onto an upright cup: the rim jams the palm
#: (and being a cylinder, the barrel does it at any yaw). The fingertips undercut
#: that seat by 46 mm, and that collar is the grip.
PALM_ABOVE_TIP = EE_FRAME_TO_HAND - 0.0660  # 0.0374
PALM_ALONG_PAD = 2 * 0.0316  # 0.0632 mm, along the pad faces (hand x)
PALM_ACROSS_JAW = 0.0104 + 0.0100  # 0.0204 m, between the fingers (hand y)
#: Full finger travel reads 0.04 + 0.04, and the collider's inner face sits at
#: the joint, so the reported gap IS the pad-to-pad opening: a 44.8 mm cube held
#: face-to-face reads 42.7 mm, and closing on air reads 0.2 mm.
JAW_SPAN_OPEN = 0.080

#: The cup this task ships (mirrors ``general_assets.make_cup``; a test binds them).
CUP_R_OUT = 0.025  # 50 mm barrel: (JAW_SPAN_OPEN - 2*CUP_R_OUT)/2 leaves 15 mm a side
CUP_WALL = 0.005  # the bore the palm's underside has to overhang: CUP_R_OUT - CUP_WALL
CUP_FOOT_Z = 0.002  # the entity spawns its base here
CUP_HEIGHT = 0.135
CUP_RIM_Z = CUP_FOOT_Z + CUP_HEIGHT  # 0.137
#: The lowest readback an upright grip can reach: the palm lands on the rim.
GRIP_SEAT_Z = round(CUP_RIM_Z - PALM_ABOVE_TIP, 4)  # ~0.0996
#: How far the physics root (the cup's base) sits below the reported z when the
#: cup is seated in the jaws: the base is at CUP_FOOT_Z while the readback has
#: stopped at the seat. The tactile "is it between the pads" window has to cover
#: this, or a legitimate grip never latches (run 17 gripped a 47 mm barrel and the
#: governor still called it NOTHING HELD, so every raise above the close gate was
#: refused as if the jaws were merely shut in mid-air).
HELD_ROOT_DROP = round(GRIP_SEAT_Z - CUP_FOOT_Z, 4)  # == CUP_HEIGHT - PALM_ABOVE_TIP
#: The height the notes tell the agent to pour from: above the governor's tilt
#: gate (0.20) so a loaded stage can sag 15 cm and stay legal, and high enough
#: that the seated cup's mouth clears the bowl's rim.
POUR_Z = 0.22
#: The receiver's outer radius (mirrors ``general_assets.make_bowl``'s ``r_out``;
#: a test binds the two). It is a reachability fact, not scenery: it says where the
#: bowl's near rim comes to under the wrist and how far apart the two blobs are.
BOWL_R_OUT = 0.075
#: Extra room the derived search window leaves OUTSIDE each prop's own radius. A
#: centroid only survives an edge grazing its blob if the edge is clear of the
#: surface by more than the aim noise, so this is slack, not reach: the window this
#: task shipped with left 45 mm around a 25 mm cup and 25 mm outside a 75 mm bowl, so
#: 35 mm keeps every prop at least as whole as the layout the runs were tuned against
#: - and still clears the water grid, which reaches 23 mm from the cup's axis.
_ROI_MARGIN = 0.035


# ``LLMAgentPolicy`` rejects a combined ``eval_notes`` over 8 KiB, and the base
# brief is already long, so these sections carry measured numbers and nothing
# else - no prose that repeats the shared procedure. A test enforces the limit.
POUR_NOTES = (
    'PITCH: move_to {"pitch": p} tilts about world +y and the cup mouth ends up '
    "along (sin p, 0, cos p): under 1.57 it still points UP (nothing pours at any "
    "small angle!), 1.57-2.0 pours toward +x away from the arm, past 2.0 back over "
    "the arm.\n"
    "JAW LINE - KEEP YAW AT 0: the pads separate along the WRIST's own y, and the "
    "upright wrist lays that on WORLD y - the very axis pitch turns about. So the "
    "contacts sit ON the tilt axis and the cup rides the rotation; a quarter turn "
    "puts the jaw line INTO the tilt plane, levering one pad up the barrel and the "
    "other down, and it moves the aim error onto the axis that matters: x is ~15 mm "
    "wrong (run 18: 0.396 read, 0.380 spawned) while y lands within 1 mm - and 15 mm "
    "is the whole clearance a 50 mm barrel has in an 80 mm "
    "span. Run 18 turned and closed to 10-22 mm on the rim: a wedge, not a grip, "
    "gone at the first tilt stage. Descend with yaw ~0 and spend your accuracy "
    "budget on y.\n"
    "THE SEAT IS THE GRIP HEIGHT: the palm's underside reaches 31.6 mm out from the "
    "jaw axis - past this cup's 20 mm bore - and sits 3.7 cm ABOVE the reported z, "
    "so on an upright cup the hand stops by itself near z~0.10. That stop IS the "
    "grip, not a failure: forcing lower puts the palm on the rim and tips the cup "
    "over - run 17 lost a cup that way with y centred to 0.6 mm. Close there in "
    "place (no x/y/z target); grinding to 0.02 drags the readback 1-3 cm in x. The "
    "pads reach from 0.9 cm BELOW to 4.5 cm ABOVE the readback, so at the seat they "
    "grip 4.6 cm of barrel under the rim. So drop in "
    "TWO hops: 0.25 -> 0.15, fix x/y AT THAT HEIGHT, then -> 0.10, and never move "
    "x/y below it: each lateral shove walks the cup off the table.\n"
    "WATER: ~14 loose 5 mm blue balls - too small to enumerate, NEVER grasp "
    "one. Slosh flickers SLIPPING at an unchanged gap - not a drop.\n"
    "POUR THRESHOLD (measured): the mouth must point below horizontal; the slippery "
    "liner and water stacked near the rim start the pour at a ~1.65-1.7 readback. "
    "Stage 0.15 at a time and STOP at 1.7-1.75 "
    "(past 1.8 the pinch fails within ~2 s), letting the gap settle 8-10 steps per "
    "stage. Pour from z ~"
    f"{POUR_Z:.2f}, x ~0.50, widening onto the bowl with x, not tilt.\n"
    "TILT COSTS (measured): a SHRINKING gap = the cup sliding down the barrel: stop "
    "tilting and "
    "let it settle; do NOT open the jaws and do NOT re-hunt the cup with the "
    "cameras - a held cup is invisible to both, so a missing object line is NOT a "
    "drop, and the readback is the only witness.\n"
    "GRIP: the printed gap IS the real "
    "pad-to-pad opening, so a close seated on the barrel settles 44-52 mm (run 17 "
    "measured 47.3). A gap under ~40 mm is one wall or air - the HELD flag can "
    "lie, the millimetres cannot - and lifting on it loses the cup AND the run.\n"
)

TASKS: dict[str, TaskSpec] = {
    "pour": TaskSpec(
        name="llm-pour",
        instruction=(
            "Grasp the small white cup by its BODY and pour its water into the "
            "blue bowl by tilting it with the pitch dim. Come down with the wrist "
            "UPRIGHT (yaw ~0): the pads separate along world y, which is the axis "
            "the tilt turns about, and turning a quarter circle only moves the "
            "grip into the tilt plane and onto the axis this rig aims badly "
            "along. Do NOT pour on the first lift. Right the cup, set it down, "
            "open the jaws and finish. The gripper command is BINARY: 0.0 closes, "
            "1.0 opens."
        ),
        entities=(
            # cup: a 50 mm barrel, 135 mm tall. The barrel is what the open pads
            # clear ((JAW_SPAN_OPEN - 2*CUP_R_OUT)/2 leaves 15 mm a side); the palm
            # seats on the rim at GRIP_SEAT_Z and everything below it is 46 mm of
            # barrel under the pads (see the block above).
            EntitySpec(slot="cube_2", kind="cup", pos=(0.38, 0.0, CUP_FOOT_Z), semantic="cup"),
            # +pitch opens the mouth toward +x, so the receiver goes table-ward. A
            # 150 mm bowl: the parcels leave the mouth slowly and need landing margin.
            EntitySpec(slot="cube_3", kind="bowl", pos=(0.56, 0.0, 0.002), semantic="bowl"),
        ),
        water=WaterSpec(),
        target_slot="cube_2",
        # The search window and the viewport centre are NOT written here: the whole
        # layout (the two blobs' margin, the centre between vessel and receiver) is
        # derived from ``entities`` above by ``_layout``, so moving a prop retires
        # every hand-copied millimetre that used to have to travel with it. The
        # window still has to hold BOTH props whole - a window that slices a prop
        # biases its centroid, and a merged cup+bowl blob is how run 14 aimed 4 cm
        # off in y and closed on nothing - and that requirement is asserted, not
        # remembered.
        workspace=(0.28, 0.75, -0.35, 0.35),
        max_steps=1700,
        episode_len_s=90.0,
        # A seated cup's base hangs HELD_ROOT_DROP below the readback, so at the
        # z this task lifts to (~0.22) its root reads ~0.12. A threshold above
        # that only ever reported "not lifted" on a grip that had worked.
        lift_z=0.10,
        # The 135 mm cup tops out at 137 mm and must stay INSIDE this ceiling, or
        # the depth enumeration throws the target away as scenery. The wrist column
        # (it starts at 370 mm) is the thing the ceiling exists to reject.
        object_z_max=0.15,
        # The palm seat, not the arm's empty-air floor: run 17 measured the descent
        # stopping at 0.104 on a rim at 0.137 - 34 mm, within 3 mm of the 37.4 mm
        # the collider says. Gates under the seat are worse than useless: the agent
        # obeys them by driving the palm down onto the rim and tips the cup over, and
        # a gate nobody can reach is a deadlock, not a safety rule. The sloshing water
        # drives the slip tolerances; the windows cover the ROOT-vs-centre mismatch.
        grasp_height=GRIP_SEAT_Z,
        governor={
            # A lying cup is the recovery case and it breaks the lateral test: the
            # physics root is the BASE, 67 mm from the axis centre the cameras report,
            # so a perfectly aimed grip reads up to that far "off the jaw centre".
            "jaw_window": 0.075,
            # Must cover HELD_ROOT_DROP (97.6 mm) or a real grip never latches and
            # every raise above the close gate is refused as a shut-jaw move.
            "grip_window": round(HELD_ROOT_DROP + 0.03, 3),
            # Tilt is subtracted out of both windows now (grasp_fsm._grip_offsets),
            # so these are tolerances around the swing, not the swing itself: the
            # pour reaches 1.7 rad, where the root walks 9.5 cm sideways.
            "slip_sag": 0.03,
            "slip_drift": 0.035,
            "close_max_z": round(GRIP_SEAT_Z + 0.015, 3),
            "close_in_place_max_z": round(GRIP_SEAT_Z + 0.02, 3),
            # Releasing means setting the cup back on the table, which is the same
            # height as the seat: the base lands at 0.002 with the root HELD_ROOT_DROP
            # under the readback. A gate at the old 0.075 could never be reached.
            "release_max_z": round(GRIP_SEAT_Z + 0.03, 3),
        },
        notes_extra=POUR_NOTES,
    ),
}


def _footprint(kind: str, water: WaterSpec | None) -> float:
    """Outer half-extent of one asset in the table plane.

    This is the margin the depth search window has to leave around a prop so its blob
    stays whole: a window that cuts a surface deletes part of it and the reported
    centroid slides toward the window's interior. The cup counts as the wider of its
    barrel and the water spread inside it (parcels stack ``fill_radius`` off the axis
    plus their own radius), so a re-tuned grid cannot cut the blob it spawns in.
    """
    if kind == "cup":
        reach = CUP_R_OUT
        if water is not None:
            reach = max(reach, water.fill_radius + water.radius)
        return reach
    if kind == "bowl":
        return BOWL_R_OUT
    return 0.028  # the stock cube these slots came from


def _layout(
    spec: TaskSpec,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float]]:
    """The task's depth search window and viewport centre, from ``entities`` alone.

    Both were hand-written constants sitting next to the spawns, which made every
    layout change an edit in three places that nothing checked: move the cup and the
    run still boots, it just searches a window the cup is outside of and films the
    table edge. Deriving them leaves ONE fact to edit - where the props are - and lets
    the same function complain about a physically bad layout instead of letting
    several minutes of GPU boot discover it.

    Two rules the derivation encodes:

    * **No prop may be cut.** Each keeps its own outer radius as margin, so a window
      edge never passes through a blob (and the cup's radius is the wider of its
      barrel and the water it carries).
    * **Blobs must stay separate.** Two overlapping projections read as ONE blob and
      the servo then aims at a phantom centroid between them (run 14: 4 cm off in y,
      closed on air). Overlap is reported and never refused, because two props whose
      extents overlap can still enumerate apart if their CENTRES are far enough in
      depth - the run's census is the referee, not this function.

    The viewport centre is the middle of the props at the height the hand works: the
    Kit camera keeps its own sight line and only closes the distance, so this is
    "what to point at", not a camera pose.
    """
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


def _blob_clashes(spec: TaskSpec) -> list[str]:
    """Pairs of props whose table footprints overlap: they risk one merged blob."""
    items = [(e, _footprint(e.kind, spec.water)) for e in spec.entities]
    out: list[str] = []
    for i, (a, fa) in enumerate(items):
        for b, fb in items[i + 1 :]:
            if abs(a.pos[0] - b.pos[0]) < fa + fb and abs(a.pos[1] - b.pos[1]) < fa + fb:
                gap = math.hypot(*(a.pos[k] - b.pos[k] for k in (0, 1))) - (fa + fb)
                out.append(
                    f"the {a.semantic} and the {b.semantic} overlap by "
                    f"{-gap * 1000:.0f} mm in the table plane",
                )
    return out


# Generated-asset filenames, mirroring ``general_assets.ensure_assets()``. The
# names are repeated as a plain table because THIS process must never import
# pxr: Kit brings its own USD libraries and loading the standalone ``pxr``
# package into the same interpreter crashes Isaac at boot ("free(): invalid
# pointer", right after the "pxr ... were loaded before SimulationApp was
# started" warning). So authoring runs in a child interpreter and we only ever
# touch the resulting .usd files here.
_ASSET_DIR = Path(__file__).resolve().parent / "generated_assets"
_ASSET_FILES = {"cup": "cup_small.usd", "bowl": "bowl.usd", "ball": "water_ball.usd"}


def _asset_kinds(spec: TaskSpec) -> set[str]:
    """Which generated assets a task needs (the water ball rides along)."""
    kinds = {e.kind for e in spec.entities}
    if spec.water is not None:
        kinds.add("ball")
    return kinds


def _ensure_assets_offline(kinds: set[str]) -> dict[str, Path]:
    """Return the task's asset paths, generating any missing file in a subprocess."""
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


def _water_positions(
    cup_pos: tuple[float, float, float], water: WaterSpec
) -> list[tuple[float, float, float]]:
    """Stagger a ball stack inside the cup (world-frame spawn positions)."""
    pts: list[tuple[float, float, float]] = []
    step = water.spacing
    for layer in range(water.layers):
        offset = 0.0 if layer % 2 == 0 else step / 2.0
        gx = -step
        while gx <= step + 1e-9:
            gy = -step + offset
            while gy <= step + 1e-9:
                x, y = gx + offset * 0.577, gy
                if math.hypot(x, y) <= water.fill_radius:
                    pts.append(
                        (
                            cup_pos[0] + x,
                            cup_pos[1] + y,
                            cup_pos[2] + water.z0 + layer * step * 0.87 + 0.002,
                        )
                    )
                gy += step
            gx += step
    return pts


def _water_entities(spec: TaskSpec) -> list[tuple[str, str, tuple[float, float, float]]]:
    """Fake-water parcels as (scene attribute, prim_path, initial position).

    Every entity IsaacLab spawns needs a ``prim_path`` (it is a required field
    on ``AssetBaseCfg``); ``{ENV_REGEX_NS}`` is the env-namespace token that
    ties it to the same env as the rest of the scene, so the path stem MUST
    equal the attribute name. Getting this wrong is not silent: the env cfg
    validator fails the run with "Missing values detected ... prim_path".
    """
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
        # The parcels get a tame version. The 5 m/s depenetration cap and 1000
        # m/s velocity caps are tuned for a cube stack; on 5 mm balls they turn one
        # hard cup landing into a shotgun blast - a census found parcels a metre off
        # in x/y and on the floor BELOW the table, i.e. tunnelling through it.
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
        # Park the surviving distractor cube out of the way; deterministic spawn.
        remaining = {e.slot for e in spec.entities}
        for slot in ("cube_1", "cube_2", "cube_3"):
            if slot not in remaining:
                getattr(scene, slot).init_state = RigidObjectCfg.InitialStateCfg(
                    pos=list(spec.distractor_pos), rot=[0, 0, 0, 1]
                )
        if getattr(env_cfg, "events", None) is not None:
            env_cfg.events.randomize_cube_positions = None

    return hook


class GeneralEmbodiment(GovernedEmbodiment):
    """Governed embodiment for any TASKS entry.

    One override matters in multi-blob scenes: the tactile width gauge would
    default to the largest foreground blob, which is not necessarily the
    target (a wide bowl outranks a slim cup). Fold the gauge from the blob
    whose centroid sits nearest the target entity's privileged pose - the
    same binding the LLM performs from the image, done in code for the sensor.
    """

    def _sync_measured_width(self) -> None:
        """Feed the width gauge from the blob nearest the grasp target."""
        blobs = self.last_blobs
        pose = None
        try:
            pose = self.read_target_cube()
        except Exception:
            pose = None
        if not blobs or pose is None:
            super()._sync_measured_width()
            return
        best = min(blobs, key=lambda b: math.hypot(b.object.x - pose[0], b.object.y - pose[1]))
        self.governor.set_cube_width_mm(1000.0 * float(best.object.size_y))


def _base_notes(spec: TaskSpec) -> str:
    """Shared readout/binding/tool rules + the task's extra sections."""
    slots = ", ".join(f"the {e.semantic}" for e in spec.entities)
    # The two gripper-height gates, quoted from the same numbers the governor will
    # enforce (see grasp_fsm.CLOSE_MAX_Z): the prompt must not teach a rule the code
    # applies at a different height, and both travel with the wrist's reach.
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
        "grasp_height=..., grasp_offset_x=..., grasp_offset_y=..., grasp_yaw=...) "
        "perceives blob i from RGB-D and returns absolute waypoints to its "
        "centroid plus offset at your height. Call it while the arm is still "
        "clear of the objects - once the hand looms over them the depth "
        "foreground sees the arm. After it plays, check state[eef] against the "
        "numbers you aimed for.\n"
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
        "x/y/z target, once the descent has reached the SEAT the task notes give; "
        "raises while held are capped ~4.5 cm per move "
        f"against the READBACK (lags ~1 cm - ask ~4.2 cm); OPEN is refused above "
        f"z {open_z} while HELD - set the object down first; yaw changes only at "
        "hover height with the jaws open; PITCH changes only at a MEASURED z >= "
        "0.20 while holding (a tilt stage sags the arm, so lift back before the "
        "next one); an empty wrist may right itself in free space.\n"
        "MOTION & LAG: IK converges ~4 cm/s: after any move > ~2 cm, "
        "sleep(1.0) and judge only the settled readback; never re-issue the same "
        "target.\n"
        "CAMERAS: 'base_rgb' wide table view (which blob is which). 'near_rgb' "
        "close-up at the jaws (alignment). 'base_depth' grayscale, BRIGHT = NEAR. "
        "Image right = +y, down = +x.\n"
        f"BUDGET: {spec.max_steps} steps: align+close ~300, lift ~250, pour "
        "~450, right+down ~300, the rest spare.\n"
        "PROCEDURE (one phase per move; re-read state[eef], sensing lines, "
        "grasp sensor and an image after every move):\n"
        "1. LOOK: read base_rgb, apply BINDING, remember which object[i] is "
        "the cup and which is the bowl.\n"
        "2. ALIGN: with the arm at rest, servo_grasp(blob=<cup i>, "
        f"grasp_height {spec.grasp_height} (the notes say why that height and "
        "which axis the pads separate along), offsets 0). sleep, verify on "
        "near_rgb the pads straddle the body, then compare the settled readback "
        "with the centroid aimed at: past the tolerance the notes give along the "
        "pad line, a pad lands ON the body and shoves it, so servo again. A "
        "descent that stops at the SEAT the notes give has ARRIVED - close there "
        "- but one that stops well above it has the pads on the object: back up "
        "and re-align.\n"
        "3. CLOSE: gripper 0.0 only, sleep, read the sensor (expect HELD at the "
        "gap the task notes call good). A gap well under the object's own width "
        "means air or a single wall: the latch "
        f"still calls that HELD, so get back to z <= {close_z}, open there, then "
        "re-align - never lift on it. NOTHING HELD: re-align once more, then "
        "accept and report.\n"
        "4. LIFT: staged raises to z ~0.22, capped ~4.2 cm each, sensor after "
        "each. Swing/slosh with a stable gap is normal.\n"
        "5-7. POSITION, POUR, RIGHT: follow the task notes for the stand-off, "
        "the tilt angle and the stage size; sleep and re-read state[eef] "
        "between stages, watching base_rgb.\n"
        "8. SET DOWN: move to a clear spot, command z at the seat height the notes "
        "give (the base lands on the table there), open, raise the empty hand "
        "away. Done.\n" + spec.notes_extra
    )


def _pour_report(emb: Any, spec: TaskSpec) -> None:
    """Ask the scene, not the camera, where every fake-water ball ended up.

    The demo is graded by eye on the MP4, but whether the pour worked is a fact
    the simulator knows exactly: each parcel is a rigid body with a privileged
    pose. Reading them beats squinting at a 512 px frame in which the wrist
    occludes the bowl, and it turns a failed pour from a mystery into a
    measurement (how many, and where the strays lie).
    """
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
        in_bowl = in_cup = stray = 0
        zs: list[float] = []
        for name, _, _ in parcels:
            x, y, z = (float(v) for v in scene[name].data.root_pos_w[0])
            zs.append(z)
            if math.hypot(x - bx, y - by) <= 0.055:
                in_bowl += 1
            elif math.hypot(x - cx, y - cy) <= 0.035:
                in_cup += 1
            else:
                stray += 1
                print(f"[pour] stray ball {name}: x={x:.3f} y={y:.3f} z={z:.3f}", flush=True)
        print(
            f"[pour] CENSUS of {len(parcels)} balls: {in_bowl} in the bowl ("
            f"x={bx:.3f}), {in_cup} still in the cup (x={cx:.3f}), {stray} on the "
            f"table; cup z={cz:.3f} (on the table ~0.00, in the jaws "
            f"~{POUR_Z - HELD_ROOT_DROP:.2f}, below 0.00 = off it), ball z "
            f"{min(zs):.3f}..{max(zs):.3f}",
            flush=True,
        )
    except Exception as exc:  # a census must never be the reason a run dies
        print(f"[pour] ball census unavailable ({exc!r})", flush=True)


def main() -> None:
    """Run one LLM task episode from the TASKS registry in a visible window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="pour", choices=sorted(TASKS), help="task to run")
    parser.add_argument(
        "--instruction",
        default=None,
        help="override the task instruction text (generalisation experiments)",
    )
    parser.add_argument(
        "--record",
        action=argparse.BooleanOptionalAction,
        default=RECORD_VIDEO,
        help="record the Isaac Sim viewport to an MP4 during the episode",
    )
    parser.add_argument("--video-out", default=None, help="viewport MP4 path")
    parser.add_argument("--camera-video-out", default=None, help="camera MP4 path")
    parser.add_argument("--video-fps", type=int, default=10, help="recording frame rate")
    parser.add_argument("--headless", action="store_true", help="run without a GUI window")
    parser.add_argument(
        "--view-zoom",
        type=float,
        default=None,
        help="dolly the Kit viewport to this fraction of the distance it starts at "
        "(0.3 = three times closer); 1.0 leaves Isaac's own framing alone",
    )
    parser.add_argument(
        "--cup-pos",
        type=float,
        nargs=2,
        metavar=("X", "Y"),
        default=None,
        help="move the graspable vessel (the governor's target slot) to this spawn "
        "position in metres; the search window and the viewport framing are derived "
        "from it, so nothing else needs editing",
    )
    args = parser.parse_args()

    spec = TASKS[args.task]
    if args.cup_pos is not None:
        # Move the vessel: the water grid, the search window, the viewport centre and
        # the census radii all hang off this one number, so nothing else is edited.
        cx, cy = args.cup_pos
        target = spec.target_slot
        spec = replace(
            spec,
            entities=tuple(
                replace(e, pos=(cx, cy, e.pos[2])) if e.slot == target else e for e in spec.entities
            ),
        )
        print(f"moved the vessel in slot {target} to x={cx:.3f} y={cy:.3f}", flush=True)
    instruction = args.instruction or spec.instruction
    video_out = args.video_out or f"{spec.video_prefix}_run.mp4"
    camera_video_out = args.camera_video_out or f"{spec.video_prefix}_cam.mp4"

    # Resolve the props BEFORE the Isaac app boots: authoring them needs pxr,
    # which must stay out of this interpreter (see _ASSET_FILES above).
    assets = _ensure_assets_offline(_asset_kinds(spec))
    for kind in sorted(assets):
        print(f"asset {kind}: {assets[kind]}", flush=True)

    task = Task(
        name=spec.name,
        scenes=[Scene(id="s1", instruction=instruction, init_seed=0)],
        # cup_lifted is reference telemetry for the lift phase; the real grade
        # is the human watching the MP4 (per the demo agreement).
        scorer=[
            cube_lifted(min_z=spec.lift_z, hold_steps=10, name="cup_lifted"),
            success_at_end(),
            episode_length(),
        ],
        max_steps=spec.max_steps,
        epochs=Epochs(count=1),
    )

    record_viewport = args.record and not args.headless
    # Everything the layout depends on is derived here, once, from the (possibly
    # overridden) spawns - and echoed, because these are the numbers a run is judged
    # against and a silent recomputation looks like a regression.
    roi, centre = _layout(spec)
    print(f"search window {roi}, viewport centre {centre}", flush=True)
    for clash in _blob_clashes(spec):
        print(f"WARNING: {clash}; the depth foreground may merge them into one blob", flush=True)
    # Viewport framing: dolly in on the derived centre by the requested factor. A
    # zoom of 1.0 (or a headless run) hands the framing back to Isaac.
    view_zoom = spec.view_zoom if args.view_zoom is None else max(0.02, args.view_zoom)
    view = centre if (view_zoom < 1.0 and not args.headless) else None
    if view is not None:
        print(
            f"framing the viewport on {view} at {view_zoom:.2f}x its start distance",
            flush=True,
        )
    if record_viewport:
        Path(video_out).parent.mkdir(parents=True, exist_ok=True)
        print(f"recording the Isaac viewport to {video_out}", flush=True)
    Path(camera_video_out).parent.mkdir(parents=True, exist_ok=True)

    emb = GeneralEmbodiment(
        task_id="Isaac-Stack-Cube-Franka-IK-Abs-v0",
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(
            ("base_rgb", 512, 512, 3),
            ("base_depth", 512, 512, 1),
            ("near_rgb", 512, 512, 3),
        ),
        headless=args.headless,
        state_keys={"gripper": "gripper_pos"},
        success_info_key="Episode_Termination/success",
        record_video=record_viewport,
        video_out=video_out,
        camera_video_out=camera_video_out,
        record_camera=True,
        # The wide table view, not the wrist close-up: during a tilt the hand
        # fills near_rgb completely, so the recorded "proof" of the pour showed
        # nothing but the robot's own palm.
        camera_record_name="base_rgb",
        viewport_view=view,
        viewport_zoom=view_zoom,
        episode_length_s=spec.episode_len_s,
        target_cube=spec.target_slot,
        perception_mode="object",
        servo_skill=True,
        servo_roi=roi,
        servo_workspace=spec.workspace,
        servo_table_z=0.0,
        servo_z_max=spec.object_z_max,
        scene_hook=_make_scene_hook(spec, assets),
        **spec.governor,
    )

    policy = LLMAgentPolicy(
        model="deepseek/deepseek-flash",
        pre_check=emb.governor.pre_check,
        max_llm_calls=60,
        transcript_echo=True,
        depth="off",
        max_speed_frac=0.8,
        eval_notes=_base_notes(spec),
    )

    with emb:
        (log,) = eval(task, policy, emb, log_dir="logs", seed=0)
        print("STATUS", log.status)
        for name, value in sorted(log.results.metrics.items()):
            print("METRIC", name, round(float(value), 4))
        _pour_report(emb, spec)
        if not args.headless:
            emb.spin_until_enter("Episode finished. Press Enter to close the Isaac Sim window...")


if __name__ == "__main__":
    main()
