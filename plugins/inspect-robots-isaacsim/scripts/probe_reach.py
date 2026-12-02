"""Reach probe: replay the real side-grasp command stream and report the stall.

No LLM, no video, no perception. For each target x it builds the exact waypoint
burst the ``servo_grasp`` tool would send (``_side_servo_burst``: hover aside,
rotate, come over the column, lower BESIDE the body, slide in level), plays it,
holds the final setpoint, then prints the residual (readback minus command), the
measured joint angles and each joint's margin to its limit.

The cup's tilt is printed after every stage and again at the end: a pose that
reaches the aim but levers the vessel over is a failure the residual cannot see.
The cup is put back on its spawn pose before each attempt (``--no-reset-cup``
turns that off), because one knocked-over cup would otherwise turn the rest of
a sweep into measurements against a body lying on its side.

Two runs separate kinematics from contact:

    # props out of the way: is the pose reachable at all?
    python scripts/probe_reach.py --cup-x 1.10 --bowl-x 1.20

    # the real layout: the cup sits at x=0.54
    python scripts/probe_reach.py --cup-x 0.54

A residual that only appears with the cup present is a collision; one that is
there either way is a kinematic/controller limit.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pour_scene import (
    CUP_HEIGHT,
    TASKS,
    _asset_kinds,
    _ensure_assets_offline,
    _layout,
    _make_scene_hook,
    _near_camera_rig,
    _pour_report,
)

from inspect_robots.scene import Scene
from inspect_robots.types import Action
from inspect_robots_grasping.grasp_skill import (
    _SIDE_EXIT_X,
    _SIDE_GRIP_HOLD_STEPS,
    _SIDE_GRIP_TOL,
    _SIDE_HOVER_HOLD_STEPS,
    _SIDE_HOVER_X_TOL,
    _SIDE_LOW_EXIT_DZ,
    _SIDE_MAX_Y_CORRECTION,
    SIDE_PHASE_DESCEND,
    SIDE_PHASE_HOVER,
    SIDE_PHASE_INSERT,
    SIDE_PHASE_LOWER,
    servo_burst,
    side_check,
    side_insert_aim,
    side_phase_stages,
)
from inspect_robots_grasping.visual_servo import ServoConfig
from inspect_robots_isaacsim.embodiment import IsaacSimEmbodiment, _quat_rotate_xyzw

# Panda joint limits, joint order, from the task config.
JOINT_LIMITS = np.array(
    [
        (-2.897, 2.897),
        (-1.763, 1.763),
        (-2.897, 2.897),
        (-3.072, -0.070),
        (-2.897, 2.897),
        (-0.018, 3.753),
        (-2.897, 2.897),
    ],
    dtype=np.float64,
)


def _spec_with(cup_x: float | None, bowl_x: float | None) -> object:
    """Pour spec with the cup and/or bowl moved along x (y, z unchanged)."""
    spec = TASKS["pour"]
    moved = []
    for entity in spec.entities:
        if entity.kind == "cup" and cup_x is not None:
            entity = replace(entity, pos=(cup_x, entity.pos[1], entity.pos[2]))
        elif entity.kind == "bowl" and bowl_x is not None:
            entity = replace(entity, pos=(bowl_x, entity.pos[1], entity.pos[2]))
        moved.append(entity)
    return replace(spec, entities=tuple(moved))


def _margins(q: np.ndarray) -> tuple[float, int]:
    """Smallest distance from a joint to either of its limits, and which joint."""
    to_low = q - JOINT_LIMITS[:, 0]
    to_high = JOINT_LIMITS[:, 1] - q
    both = np.minimum(to_low, to_high)
    idx = int(np.argmin(both))
    return float(both[idx]), idx


def _joint_pos(emb: object) -> np.ndarray:
    """Measured arm joint angles straight from the Isaac Lab scene."""
    env = emb._env
    robot = env.unwrapped.scene["robot"]
    q = robot.data.joint_pos[0]
    q = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
    return np.asarray(q, dtype=np.float64).reshape(-1)[:7]


def _fingers(emb: object) -> tuple[float, float]:
    """The two finger joint positions (m) - each pad's offset from the centreline."""
    env = emb._env
    q = env.unwrapped.scene["robot"].data.joint_pos[0]
    q = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    return float(q[7]), float(q[8])


def _prop_state(emb: object, name: str) -> tuple[float, float]:
    """World z and tilt-from-upright (rad) of a scene rigid object."""
    env = emb._env
    data = env.unwrapped.scene[name].data
    pos = data.root_pos_w[0]
    quat = data.root_quat_w[0]
    pos = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos)
    quat = quat.detach().cpu().numpy() if hasattr(quat, "detach") else np.asarray(quat)
    x, y = (float(v) for v in np.asarray(quat, dtype=np.float64).reshape(-1)[:2])
    # world z axis of the body, in the (x, y, z, w) quaternion convention
    up_z = 1.0 - 2.0 * (x * x + y * y)
    return float(np.asarray(pos, dtype=np.float64).reshape(-1)[2]), float(
        np.arccos(np.clip(up_z, -1.0, 1.0))
    )


def _prop_pose(emb: object, name: str) -> np.ndarray:
    """Root pose of a scene rigid object as one [x, y, z, qx, qy, qz, qw] vector."""
    data = emb._env.unwrapped.scene[name].data
    pos = data.root_pos_w[0]
    quat = data.root_quat_w[0]
    pos = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos)
    quat = quat.detach().cpu().numpy() if hasattr(quat, "detach") else np.asarray(quat)
    return np.concatenate(
        [
            np.asarray(pos, dtype=np.float64).reshape(-1)[:3],
            np.asarray(quat, dtype=np.float64).reshape(-1)[:4],
        ]
    )


def _restore_prop(emb: object, name: str, pose: np.ndarray) -> None:
    """Put a prop back on its recorded pose, at rest.

    Read and write use the same buffer layout (``root_quat_w`` is xyzw, and so is
    ``write_root_pose_to_sim_index``), so the pair round-trips whatever the
    backend's internal order is.
    """
    import torch

    obj = emb._env.unwrapped.scene[name]
    device = emb._env.unwrapped.device
    root_pose = torch.as_tensor(pose, dtype=torch.float32, device=device).reshape(1, 7)
    obj.write_root_pose_to_sim_index(root_pose=root_pose)
    obj.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros((1, 6), dtype=torch.float32, device=device)
    )


def _cup_tilt(emb: object) -> float:
    """Tilt of the cup from upright, or NaN when the scene has no cup."""
    try:
        return _prop_state(emb, "cube_2")[1]
    except Exception:
        return float("nan")


def _cup_mouth(emb: object) -> tuple[np.ndarray, np.ndarray]:
    """The cup's own root and rim centre in world, straight from its quaternion.

    The pour is a question about where the MOUTH is, and the mouth's offset from
    the wrist is a model (``MOUTH_REACH`` times a function of the yaw/pitch
    readback). Reading it off the asset's own pose instead keeps the probe from
    grading the model against itself: the lathe is built about local +z from the
    base, so root + 0.125 * (R quat . z) is the rim centre whatever the wrist did.
    """
    pose = _prop_pose(emb, "cube_2")
    root = pose[:3]
    axis = _quat_rotate_xyzw(pose[3:7], np.array([0.0, 0.0, 1.0], dtype=np.float64))
    return root, root + axis * CUP_HEIGHT


def _eef(observation: object) -> np.ndarray:
    """The six-dim [x, y, z, yaw, pitch, grip] readback."""
    state = observation.state
    return np.asarray(state["eef"], dtype=np.float64).reshape(-1)


def main() -> None:
    """Run the probe over the requested cup positions and print each residual."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cup-x", type=float, default=None, help="spawn the cup at this x")
    parser.add_argument("--bowl-x", type=float, default=None, help="spawn the bowl at this x")
    parser.add_argument("--xs", default="0.54,0.58,0.62,0.66,0.74", help="target x list")
    parser.add_argument("--z", type=float, default=0.077, help="target z")
    parser.add_argument("--offsets", default="-0.010", help="target x offsets (comma separated)")
    parser.add_argument(
        "--pitch",
        type=float,
        default=None,
        help="target pitch (rad); default: the pour task's own grasp_pitch",
    )
    parser.add_argument("--pitches", default="", help="comma separated pitch list to sweep")
    parser.add_argument("--yaw", type=float, default=0.0, help="target yaw (rad)")
    parser.add_argument(
        "--aim-y",
        type=float,
        default=0.0,
        help="aim this far off the object in y, to measure whether the arm's y "
        "residual at grip height is a reach boundary or a tracking error",
    )
    parser.add_argument("--settle", type=int, default=40, help="steps to hold the final setpoint")
    parser.add_argument(
        "--normalize",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="return to a fixed ready pose before each attempt (removes start-pose history)",
    )
    parser.add_argument(
        "--reset-cup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="put the cup back on its spawn pose before each attempt",
    )
    parser.add_argument("--repeat", type=int, default=1, help="attempts per target")
    parser.add_argument(
        "--settle-each",
        type=int,
        default=0,
        help="hold each stage setpoint this many steps before the next stage",
    )
    parser.add_argument(
        "--start",
        default=None,
        help="start each attempt from this eef pose 'x,y,z,yaw,pitch' instead of the reset pose",
    )
    parser.add_argument(
        "--close-lift",
        action="store_true",
        help="once the sweep is done, close on the pose the skill leaves held and rise 5 cm "
        "(the agent's next two moves); reports the finger pair and whether the cup came up",
    )
    parser.add_argument(
        "--grip-here",
        action="store_true",
        help="with --close-lift: close where the CORRECTED aim left the hand (the skill's "
        "own path) instead of replaying the burst pose first. The replay is a control - it "
        "hands the +y offset back and closes on air (fingers 0.0000, cup never moves), so a "
        "pour measured after it is a pour with an empty hand",
    )
    parser.add_argument(
        "--staging",
        default="v1",
        help="comma separated staging variants: v1 (current), v2, v3, v4, v5",
    )
    parser.add_argument(
        "--close-hold",
        type=int,
        default=40,
        help="steps to hold the shut command before the lift, with --close-lift. This is "
        "the variable run14 got wrong: the skill's close chunk used to be ONE step, so a "
        "12-step hold is what the fix now gives the pads to seat - measure it against 1-2",
    )
    parser.add_argument(
        "--pour-x",
        type=float,
        default=None,
        help="after --close-lift, carry the held cup to this wrist x and sweep the pitch "
        "down to the pour angles - a full pour measured without a model in the loop",
    )
    parser.add_argument("--pour-z", type=float, default=0.225, help="wrist z for the pour sweep")
    parser.add_argument(
        "--pour-y",
        type=float,
        default=0.0,
        help="wrist y for the pour sweep. A roll pour lays the cup on its side along +y, "
        "so the mouth lands MOUTH_REACH to +y of the wrist and the wrist belongs that far "
        "-y of the bowl's centre",
    )
    parser.add_argument(
        "--pour-yaws",
        default="",
        help="comma separated wrist yaw targets - sweeps the ROLL at the pitch the cup was "
        "lifted with instead of the pitch. This is the axis the wrist still has travel in: "
        "at the grasp tilt a yaw of pi/2 lays the cup on its side, mouth level toward +y",
    )
    parser.add_argument(
        "--pour-pitches",
        default="-1.05,-0.85,-0.65,-0.45,-0.25,-0.05,0.15,0.35",
        help="comma separated wrist pitch targets for the pour sweep. The cup stays "
        "upright in this grip and its mouth points (cos p, 0, -sin p), so the pour side "
        "is the POSITIVE sweep: -1.25 is 18 deg off vertical, 0 is mouth-level (a 90 deg "
        "tilt), and only past 0 does the mouth point below horizontal",
    )
    args = parser.parse_args()

    spec = _spec_with(args.cup_x, args.bowl_x)
    if args.pitch is not None and args.pitches:
        raise SystemExit("pass either --pitch or --pitches, not both")
    if args.pitch is None and not args.pitches:
        args.pitch = float(spec.grasp_pitch or -math.pi / 2)
    assets = _ensure_assets_offline(_asset_kinds(spec))
    centre = _layout(spec)[1]

    scene_hook = _make_scene_hook(spec, assets)

    def hook(env_cfg: object) -> None:
        """Apply the task scene, then drop the episode terminals.

        The probe holds one pose for hundreds of steps and moves props out of the
        way, so a "cube dropped" terminal would silently reset the robot mid-probe
        and every reading would describe the reset pose instead of the target.
        """
        scene_hook(env_cfg)
        terminations = getattr(env_cfg, "terminations", None)
        for name in ("cube_1_dropping", "cube_2_dropping", "cube_3_dropping", "success"):
            if terminations is not None and hasattr(terminations, name):
                setattr(terminations, name, None)

    emb = IsaacSimEmbodiment(
        task_id="Isaac-Stack-Cube-Franka-IK-Abs-v0",
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(
            ("base_rgb", 512, 512, 3),
            ("base_depth", 512, 512, 1),
            ("near_rgb", 512, 512, 3),
        ),
        headless=True,
        state_keys={"gripper": "gripper_pos"},
        record_video=False,
        record_camera=False,
        camera_rig_overrides={"near_rgb": _near_camera_rig(centre)},
        episode_length_s=900.0,
        perception_mode="object",
        scene_hook=hook,
    )

    xs = [float(v) for v in args.xs.split(",")]
    offsets = [float(v) for v in args.offsets.split(",")]
    print(
        f"# probe: cup_x={args.cup_x} bowl_x={args.bowl_x} z={args.z} "
        f"pitch={args.pitch} yaw={args.yaw} offsets={offsets}",
        flush=True,
    )
    servo_config = ServoConfig()
    ready = np.array([0.25, 0.0, 0.35, 0.0, 0.0], dtype=np.float64)
    # Below this the pads can still be straddling the body, so a retreat has to
    # slide out level before it climbs (same test the skill uses at its start).
    low_exit_z = 0.25 - _SIDE_LOW_EXIT_DZ

    def play(points: list[np.ndarray]) -> object:
        """Send absolute [x, y, z, yaw, pitch] waypoints with the jaws open."""
        observation = obs
        for point in points:
            observation = emb.step(
                Action(
                    np.array(
                        [point[0], point[1], point[2], point[3], point[4], 1.0],
                        dtype=np.float32,
                    )
                )
            ).observation
        return observation

    def settle(aim: np.ndarray) -> object:
        """Hold one absolute setpoint for a while and return the last observation."""
        observation = obs
        for _ in range(args.settle):
            observation = emb.step(
                Action(np.array([aim[0], aim[1], aim[2], aim[3], aim[4], 1.0], dtype=np.float32))
            ).observation
        return observation

    def close_and_lift(pose: np.ndarray, hold: int = 40, lift: float = 0.05) -> object:
        """Close the jaws on ``pose`` then rise - the two moves an agent makes next.

        ``hold`` is the settle the agent does NOT get from the close chunk unless the
        skill asks for it: run14 (2026-12-02) lifted one step after the close and the
        pads had only travelled 26 % of their span, so they reached the cup while
        rising and cammed it over. The finger pair is printed BEFORE the lift, which is
        the reading that tells the two apart.
        """
        observation = obs
        cmd = np.array(
            [pose[0], pose[1], pose[2], pose[3], pose[4], 0.0],
            dtype=np.float32,
        )
        for _ in range(hold):
            observation = emb.step(Action(cmd)).observation
        fl, fr = _fingers(emb)
        print(
            f"    after {hold} closed steps: fingers=({fl:.4f}, {fr:.4f}) "
            f"gap={1000.0 * (abs(fl) + abs(fr)):.1f} mm",
            flush=True,
        )
        z0 = float(pose[2])
        for i in range(round(lift / 0.002)):
            cmd[2] = z0 + 0.002 * (i + 1)
            observation = emb.step(Action(cmd)).observation
        return observation

    def walk_stage(observation: object, label: str, stage: np.ndarray) -> object:
        """Play one setpoint, then report its error, the joint margins and the cup's tilt."""
        observation = play(servo_burst(_eef(observation)[:5], stage, servo_config))
        if args.settle_each:
            observation = settle(stage)
        got = _eef(observation)
        qs = _joint_pos(emb)
        ms, ws = _margins(qs)
        print(
            f"    stage {label:<8} err=("
            f"{got[0] - stage[0]:+.3f},{got[1] - stage[1]:+.3f},"
            f"{got[2] - stage[2]:+.3f},yaw{got[3] - stage[3]:+.3f},"
            f"p{got[4] - stage[4]:+.3f}) j{ws + 1} margin={ms:+.3f}"
            f" cup={_cup_tilt(emb):.2f}",
            flush=True,
        )
        return observation

    def hold(pose: np.ndarray, steps: int) -> object:
        """Command one setpoint for ``steps`` steps - what the skill does between phases.

        The skill ends every phase with copies of the same setpoint, so the wrist gets
        a few steps to stop travelling before anything is measured off it. Measuring
        straight off the burst instead reads the in-flight lag of a 30 cm lateral stage
        as a posture bias - which is exactly what the first plan-B probe round did.
        """
        observation = obs
        cmd = np.array([pose[0], pose[1], pose[2], pose[3], pose[4], 1.0], dtype=np.float32)
        for _ in range(steps):
            observation = emb.step(Action(cmd)).observation
        return observation

    def gated_walk(
        observation: object,
        phase: str,
        reference: np.ndarray,
        aim: np.ndarray,
    ) -> tuple[object, bool]:
        """Replay one of the skill's phases: measure against its gate, then walk it.

        The gate is ``side_check`` itself, so this reports the skill's own decision
        instead of a copy of its tolerances - and it holds first, because the skill
        sends that hold too (``_SIDE_HOVER_HOLD_STEPS``). The raw and settled ``dy``
        are printed side by side so a lag read is visible rather than taken for a bias.
        """
        raw = _eef(observation)
        settle = _SIDE_HOVER_HOLD_STEPS if phase == SIDE_PHASE_LOWER else _SIDE_GRIP_HOLD_STEPS
        observation = hold(reference, settle)
        measured = _eef(observation)
        check = side_check(
            reference, measured, x_tol=_SIDE_HOVER_X_TOL, y_tol=_SIDE_MAX_Y_CORRECTION
        )
        print(
            f"    phase gate {phase:<6} dy raw={(raw[1] - reference[1]) * 1000:+.1f} -> "
            f"settled={check.dy * 1000:+.1f} mm dx={check.dx * 1000:+.1f} mm "
            f"dpitch={check.dpitch:+.3f} -> {'GO' if check.ok else 'REFUSE'}"
            + ("" if check.ok else f" ({check.why})"),
            flush=True,
        )
        if not check.ok:
            return observation, False
        # The insert is aimed off the miss just measured, exactly as the skill aims it -
        # imported, not copied, so this replay cannot measure a path the skill stopped
        # sending (the drift that once hid a whole descent).
        aimed = side_insert_aim(aim, check.dy) if phase == SIDE_PHASE_INSERT else aim
        if phase == SIDE_PHASE_INSERT and abs(float(aimed[1]) - float(aim[1])) > 1e-9:
            print(
                f"    insert aim      y={float(aimed[1]) * 1000:+.1f} mm "
                f"({(float(aimed[1]) - float(aim[1])) * 1000:+.1f} mm off the object)",
                flush=True,
            )
        last = np.asarray(aim, dtype=np.float64)
        for label, stage in side_phase_stages(phase, _eef(observation)[:5], aimed):
            last = stage
            observation = walk_stage(observation, label, stage)
        holds = _SIDE_HOVER_HOLD_STEPS if phase == SIDE_PHASE_LOWER else _SIDE_GRIP_HOLD_STEPS
        return hold(last, holds), True

    def walk_approach(observation: object, start: np.ndarray, aim: np.ndarray) -> object:
        """The phases after hover, in order, exactly as ``auto_continue`` chains them.

        ``lower`` is measured against the hover setpoint, ``descend`` against the
        half-way checkpoint, ``insert`` against the beside point, and ``close`` against
        the aim. A refusal stops the chain where the skill stops it, so the cup is left
        alone either way.
        """
        hover = side_phase_stages(SIDE_PHASE_HOVER, start, aim)[-1][1]
        observation, ok = gated_walk(observation, SIDE_PHASE_LOWER, hover, aim)
        if not ok:
            return observation
        checkpoint = side_phase_stages(SIDE_PHASE_LOWER, hover, aim)[-1][1]
        observation, ok = gated_walk(observation, SIDE_PHASE_DESCEND, checkpoint, aim)
        if not ok:
            return observation
        beside = side_phase_stages(SIDE_PHASE_DESCEND, checkpoint, aim)[-1][1]
        observation, ok = gated_walk(observation, SIDE_PHASE_INSERT, beside, aim)
        if not ok:
            return observation
        close = side_check(aim, _eef(observation), x_tol=_SIDE_GRIP_TOL, y_tol=_SIDE_GRIP_TOL)
        print(
            f"    phase gate close  dx={close.dx * 1000:+.1f} mm dy={close.dy * 1000:+.1f} mm "
            f"dpitch={close.dpitch:+.3f} -> {'CLOSE' if close.ok else 'WITHDRAW'}"
            + ("" if close.ok else f" ({close.why})"),
            flush=True,
        )
        return observation

    def staging_stages(
        start: np.ndarray, aim: np.ndarray, name: str
    ) -> list[tuple[str, np.ndarray]]:
        """Named stages to the grasp pose, so a stall can be attributed to a stage.

        ``v1`` is the skill's own list, imported so the probe cannot measure a path
        the skill no longer sends: it used to be a hand-kept copy and stayed on the
        old descent through a whole rewrite. It returns only the HOVER phase -
        ``aside``/``rotate``/``over`` - because the skill now stops there and the
        later phases run on their own measurements. The caller replays those itself
        (see ``walk_approach``), so what this returns is exactly
        the chunk the skill would hand back first.
        The other variants test alternative paths: a higher detour, rotating in the
        grasp column, and a longer horizontal insertion.
        """
        hover_z = max(0.25, float(aim[2]))
        clear_y = float(aim[1]) - 0.30
        aside_x = float(aim[0]) - 0.10
        pitch = float(aim[4])
        yaw = float(aim[3])
        if name == "v1":  # the skill's hover phase, low-exit stage included
            return [
                (label, stage.copy())
                for label, stage in side_phase_stages(SIDE_PHASE_HOVER, start, aim)
            ]
        if name == "v2":  # rotate higher, then come over and drop
            high = hover_z + 0.10
            return [
                ("aside", np.array([aim[0], clear_y, high, yaw, start[4]])),
                ("rotate", np.array([aim[0], clear_y, high, yaw, pitch])),
                ("over", np.array([aim[0], aim[1], high, yaw, pitch])),
                ("descend", aim),
            ]
        if name == "v3":  # rotate in the grasp column, no lateral detour
            high = hover_z + 0.10
            return [
                ("rise", np.array([aim[0], aim[1], high, yaw, start[4]])),
                ("rotate", np.array([aim[0], aim[1], high, yaw, pitch])),
                ("descend", aim),
            ]
        if name == "v4":  # descend beside the body, then travel in along +x
            return [
                ("aside", np.array([aim[0], clear_y, hover_z, yaw, start[4]])),
                ("rotate", np.array([aim[0], clear_y, hover_z, yaw, pitch])),
                ("beside", np.array([aside_x, aim[1], hover_z, yaw, pitch])),
                ("lower", np.array([aside_x, aim[1], aim[2], yaw, pitch])),
                ("insert", aim),
            ]
        if name == "seed2":  # reach OUT first (extends the elbow), then the skill's path
            return [
                ("reach", np.array([aim[0] + 0.12, 0.0, 0.35, 0.0, 0.0])),
                ("aside", np.array([aim[0], clear_y, hover_z, yaw, start[4]])),
                ("rotate", np.array([aim[0], clear_y, hover_z, yaw, pitch])),
                ("over", np.array([aim[0], aim[1], hover_z, yaw, pitch])),
                ("descend", aim),
            ]
        if name == "seed":  # canonical top-down ready pose first, then the skill's path
            return [
                ("seed", np.array([0.30, 0.0, 0.35, 0.0, 0.0])),
                ("aside", np.array([aim[0], clear_y, hover_z, yaw, start[4]])),
                ("rotate", np.array([aim[0], clear_y, hover_z, yaw, pitch])),
                ("over", np.array([aim[0], aim[1], hover_z, yaw, pitch])),
                ("descend", aim),
            ]
        if name == "unwind":  # level near the body first, then come out already level
            # The wrist's winding lives in the JOINT configuration, not in the tool's
            # attitude: levelling out in the clear column recovered 1.06 of 1.23 rad and
            # the arm still ran j6 into its stop on the lateral move (probe v11,
            # 2026-11-27). Close in to the body the same posture has room, which is why
            # a reset to the ready pose repairs the branch and a side-column level does
            # not (v10, run 1: j6 1.79 from ready, 3.61 inherited).
            return [
                ("unwind", np.array([0.25, 0.0, hover_z + 0.10, yaw, 0.0])),
                ("aside", np.array([aim[0], clear_y, hover_z, yaw, 0.0])),
                ("rotate", np.array([aim[0], clear_y, hover_z, yaw, pitch])),
                ("over", np.array([aim[0], aim[1], hover_z, yaw, pitch])),
                ("descend", aim),
            ]
        if name == "v5":  # rotate at the aim y but high, then straight down
            high = hover_z + 0.10
            return [
                ("aside", np.array([aim[0], clear_y, high, yaw, start[4]])),
                ("rotate", np.array([aim[0], clear_y, high, yaw, pitch])),
                ("over", np.array([aim[0], aim[1], high, yaw, pitch])),
                ("settle", np.array([aim[0], aim[1], high, yaw, pitch])),
                ("descend", aim),
            ]
        raise SystemExit(f"unknown staging {name!r}")

    records: list[tuple[float, float, float, float, float]] = []
    last_burst: np.ndarray | None = None
    with emb:
        obs = emb.reset(Scene(id="probe", instruction="reach probe"))
        cup_home = _prop_pose(emb, "cube_2")
        home_z, home_tilt = _prop_state(emb, "cube_2")
        print(
            f"# cup spawn: z={home_z:.4f} tilt={home_tilt:.3f} rad "
            f"reset_each_attempt={args.reset_cup}",
            flush=True,
        )
        # A prop spawned past the table edge falls: its z collapses toward the ground
        # plane (-1.05) before the first attempt starts. Reading the receiver's spawn
        # height is the cheap check that a farther layout still lands ON the table,
        # which no amount of joint-margin reporting would reveal.
        bowl_z, bowl_tilt = _prop_state(emb, "cube_3")
        print(f"# bowl spawn: z={bowl_z:.4f} tilt={bowl_tilt:.3f} rad", flush=True)
        for x in xs:
            for offset, pitch in [
                (o, p)
                for o in offsets
                for p in (
                    [float(v) for v in args.pitches.split(",")] if args.pitches else [args.pitch]
                )
            ]:
                aim = np.array([x + offset, args.aim_y, args.z, args.yaw, pitch], dtype=np.float64)
                name = args.staging
                for attempt in range(args.repeat):
                    if args.start is not None and attempt == 0:
                        # Only the first attempt is teleported: a later one starts
                        # from wherever the previous attempt left the hand, which
                        # is what a retry in the live run actually looks like.
                        start_pose = np.array([float(v) for v in args.start.split(",")])
                        obs = play(servo_burst(_eef(obs)[:5], start_pose, servo_config))
                        obs = settle(start_pose)
                    elif args.normalize:
                        here = _eef(obs)[:5]
                        if here[2] < low_exit_z:
                            # The pads are still straddling the body. Climbing
                            # straight out of the column drags the rim up and levers
                            # the cup over - the move _side_servo_burst refuses at
                            # its own start, and the probe must not do it either.
                            out = np.array(
                                [here[0] - _SIDE_EXIT_X, here[1], here[2], here[3], here[4]],
                                dtype=np.float64,
                            )
                            obs = play(servo_burst(here, out, servo_config))
                        obs = play(servo_burst(_eef(obs)[:5], ready, servo_config))
                        obs = settle(ready)
                    if args.reset_cup:
                        # Only once the hand is parked clear of the cup, or the
                        # restore would teleport it into the pads.
                        _restore_prop(emb, "cube_2", cup_home)
                        obs = settle(_eef(obs)[:5])
                    start = _eef(obs)[:5]
                    q0 = _joint_pos(emb)
                    m0, w0 = _margins(q0)
                    print(
                        "    start q="
                        + " ".join(f"{v:+.3f}" for v in q0)
                        + f"  j{w0 + 1} margin={m0:+.3f}",
                        flush=True,
                    )
                    stages = staging_stages(start, aim, name)
                    for label, stage in stages:
                        obs = walk_stage(obs, label, stage)
                    if name == "v1":
                        # The skill stops here, measures and sends the descent itself.
                        obs = walk_approach(obs, start, aim)
                    burst_eef = _eef(obs)
                    burst_tilt = _cup_tilt(emb)
                    burst_resid = burst_eef[:5] - aim
                    last_burst = burst_eef[:5].copy()
                    # Where the skill's own descent actually leaves the hand. The
                    # descent is served on the CORRECTED y (the phase gate's settled
                    # offset), so this - not the raw aim - is the pose a real close
                    # happens at. It has to be taken before the control below moves
                    # the hand back onto the raw aim.
                    approach_eef = last_burst.copy()
                    # The hold below re-commands the RAW aim - the pose a model reads
                    # back and repeats when it closes the jaws itself. The skill no
                    # longer does that (phase three closes on the corrected y), so this
                    # is a control, not the grasp path: it measures what a stale
                    # command costs, which is how the mirror-pose sample swept a cup
                    # over. The burst's own end state is taken first.
                    obs = settle(aim)

                    eef = _eef(obs)
                    q = _joint_pos(emb)
                    resid = eef[:5] - aim
                    margin, worst = _margins(q)
                    at_limit = [
                        f"j{i + 1}"
                        for i in range(7)
                        if min(q[i] - JOINT_LIMITS[i, 0], JOINT_LIMITS[i, 1] - q[i]) < 0.02
                    ]
                    print(
                        f"x={x:.3f}#{attempt} start=({start[0]:.3f},{start[1]:+.3f},{start[2]:.3f},"
                        f"yaw{start[3]:+.3f},p{start[4]:+.3f}) staging={name}",
                        flush=True,
                    )
                    print(
                        f"x={x:.3f}#{attempt} aim=({aim[0]:.3f},{aim[1]:+.3f},{aim[2]:.3f},"
                        f"yaw{aim[3]:+.3f},p{aim[4]:+.3f}) "
                        f"-> got=({eef[0]:.3f},{eef[1]:+.3f},{eef[2]:.3f},"
                        f"yaw{eef[3]:+.3f},p{eef[4]:+.3f})",
                        flush=True,
                    )
                    dx, dy, dz, dyaw, dpitch = resid
                    print(
                        f"  burst: dy={(burst_eef[1] - aim[1]):+.4f} "
                        f"dz={(burst_eef[2] - aim[2]):+.4f} cup={burst_tilt:.2f} "
                        f"| after the aim is re-commanded: dy={dy:+.4f}",
                        flush=True,
                    )
                    print(
                        f"  resid: dx={dx:+.4f} dy={dy:+.4f} dz={dz:+.4f} "
                        f"dyaw={dyaw:+.4f} dpitch={dpitch:+.4f}",
                        flush=True,
                    )
                    print("  q=" + " ".join(f"{v:+.3f}" for v in q), flush=True)
                    print(
                        f"  tightest j{worst + 1} margin={margin:+.4f} rad; at limit: "
                        + (", ".join(at_limit) if at_limit else "none")
                        + f"; stages={len(stages)}",
                        flush=True,
                    )
                    try:
                        cup_z, cup_tilt = _prop_state(emb, "cube_2")
                        print(
                            f"  cup: z={cup_z:.4f} tilt={cup_tilt:.3f} rad",
                            flush=True,
                        )
                    except Exception as exc:
                        cup_tilt = float("nan")
                        print(f"  cup: unavailable ({exc})", flush=True)
                    records.append(
                        (
                            float(pitch),
                            float(np.linalg.norm(burst_resid[:3])),
                            float(max(abs(burst_resid[3]), abs(burst_resid[4]))),
                            burst_tilt,
                            margin,
                        )
                    )

        if args.close_lift and last_burst is not None:
            # The sweep ends by re-commanding the raw aim, which hands the arm its +y
            # offset back. Put the hand where the skill actually leaves it, then do
            # what the agent does next: close on that pose and rise 5 cm. The finger
            # pair is the parity check the pose readback cannot give - a grip centred
            # on a 25 mm-radius cup closes both pads 15 mm in off the 40 mm open span,
            # and a grip 10 mm off centre closes one 25 mm and the other only 5 mm.
            if args.grip_here:
                # Close where the skill's descent left the hand, which is the corrected
                # y. Neither the burst replay below nor the raw aim the control just
                # settled on is that pose: both hand the arm ~13 mm of +y offset back,
                # one pad then lands inside the barrel and the other in free air, and
                # the close levers the cup over (tilt 1.571 rad, fingers 0.0000/0.0000)
                # instead of gripping it - so everything downstream is read off a hand
                # holding nothing.
                obs = play(servo_burst(_eef(obs)[:5], approach_eef, servo_config))
                print(
                    "# close+lift: closing where the corrected descent left the hand "
                    f"(y={approach_eef[1]:+.4f}, not the raw aim)",
                    flush=True,
                )
            else:
                obs = play(servo_burst(_eef(obs)[:5], last_burst, servo_config))
            before = _eef(obs)
            obs = close_and_lift(before[:5], hold=args.close_hold)
            up_z, up_tilt = _prop_state(emb, "cube_2")
            fl, fr = _fingers(emb)
            print(
                f"# close+lift: eef y={before[1]:+.4f} z={before[2]:.4f} -> "
                f"cup z={up_z:.4f} (spawn {home_z:.4f}) tilt={up_tilt:.3f} rad "
                f"fingers=({fl:.4f}, {fr:.4f}) open_span=0.040",
                flush=True,
            )

            if args.pour_x is not None:
                # The pour, measured rather than predicted: carry the cup it is
                # actually holding, hold the roll at 0, and walk the pitch up to
                # level and through it. Every stage reports where the wrist got to,
                # which joint is closest to a stop, where the cup's own rim is,
                # and the census - so "does the water leave" stops being a model.
                def play_hold(points: list[np.ndarray], grip: float = 0.0) -> object:
                    """Waypoints with the jaws held at ``grip`` (play() opens them)."""
                    observation = obs
                    for point in points:
                        observation = emb.step(
                            Action(
                                np.array(
                                    [
                                        point[0],
                                        point[1],
                                        point[2],
                                        point[3],
                                        point[4],
                                        grip,
                                    ],
                                    dtype=np.float32,
                                )
                            )
                        ).observation
                    return observation

                def hold_grip(pose: np.ndarray, steps: int, grip: float = 0.0) -> object:
                    """Hold one setpoint with the jaws at ``grip``."""
                    observation = obs
                    cmd = np.array(
                        [pose[0], pose[1], pose[2], pose[3], pose[4], grip], dtype=np.float32
                    )
                    for _ in range(steps):
                        observation = emb.step(Action(cmd)).observation
                    return observation

                def pour_report(label: str, aim: np.ndarray) -> None:
                    """One stage: tracking error, tightest joint, the cup's rim, the census."""
                    eef = _eef(obs)
                    q = _joint_pos(emb)
                    margin, worst = _margins(q)
                    at_limit = [
                        f"j{i + 1}"
                        for i in range(7)
                        if min(q[i] - JOINT_LIMITS[i, 0], JOINT_LIMITS[i, 1] - q[i]) < 0.02
                    ]
                    try:
                        root, mouth = _cup_mouth(emb)
                        cup = (
                            f"cup=(root {root[0]:.3f},{root[1]:+.3f},{root[2]:.3f} "
                            f"tilt={_cup_tilt(emb):.2f} mouth="
                            f"{mouth[0]:.3f},{mouth[1]:+.3f},{mouth[2]:.3f})"
                        )
                    except Exception as exc:  # never let the report be the thing that dies
                        cup = f"cup unavailable ({exc})"
                    print(
                        f"  pour {label:<16} got=({eef[0]:.3f},{eef[1]:+.3f},{eef[2]:.3f},"
                        f"yaw{eef[3]:+.3f},p{eef[4]:+.3f}) err=("
                        f"{eef[0] - aim[0]:+.3f},{eef[1] - aim[1]:+.3f},"
                        f"{eef[2] - aim[2]:+.3f},yaw{eef[3] - aim[3]:+.3f},"
                        f"p{eef[4] - aim[4]:+.3f}) j{worst + 1} margin={margin:+.3f}"
                        + (f" at {','.join(at_limit)}" if at_limit else "")
                        + f" {cup}",
                        flush=True,
                    )
                    print("  q=" + " ".join(f"{v:+.3f}" for v in q), flush=True)
                    _pour_report(emb, spec)

                here = _eef(obs)[:5].copy()
                print(
                    f"# pour from ({here[0]:.3f},{here[1]:+.3f},{here[2]:.3f},"
                    f"yaw{here[3]:+.3f},p{here[4]:+.3f}) to x={args.pour_x} z={args.pour_z} "
                    f"roll pinned at 0",
                    flush=True,
                )
                pour_report("held after lift", here)
                stage = here.copy()
                while stage[2] < args.pour_z - 1e-9:
                    stage[2] = min(args.pour_z, float(stage[2]) + 0.045)
                    obs = play_hold(servo_burst(_eef(obs)[:5], stage, servo_config))
                    obs = hold_grip(stage, 20)
                    pour_report(f"lift z={stage[2]:.3f}", stage)
                stage = np.array(
                    [args.pour_x, args.pour_y, args.pour_z, 0.0, float(_eef(obs)[4])],
                    dtype=np.float64,
                )
                obs = play_hold(servo_burst(_eef(obs)[:5], stage, servo_config))
                obs = hold_grip(stage, 20)
                pour_report(f"travel x={stage[0]:.3f}", stage)
                if args.pour_yaws:
                    # The roll sweep: the pitch the cup was lifted with is held, the jaws
                    # line turns about the approach axis, and a quarter turn stands the
                    # cup on its side with the mouth level toward +y.
                    pitch = float(_eef(obs)[4])
                    for turn in [float(v) for v in args.pour_yaws.split(",")]:
                        stage = np.array(
                            [args.pour_x, args.pour_y, args.pour_z, turn, pitch],
                            dtype=np.float64,
                        )
                        obs = play_hold(servo_burst(_eef(obs)[:5], stage, servo_config))
                        obs = hold_grip(stage, args.settle)
                        pour_report(f"roll yaw={turn:+.2f}", stage)
                else:
                    for target in [float(v) for v in args.pour_pitches.split(",")]:
                        stage = np.array(
                            [args.pour_x, args.pour_y, args.pour_z, 0.0, target],
                            dtype=np.float64,
                        )
                        obs = play_hold(servo_burst(_eef(obs)[:5], stage, servo_config))
                        obs = hold_grip(stage, args.settle)
                        pour_report(f"tilt p={target:+.2f}", stage)
                print("# pour done", flush=True)

        # Printed INSIDE the block: leaving ``with emb`` runs ``app.close()``,
        # which tears Kit down and ends the process, so anything after the block
        # never runs.
        if records:
            print(
                "# summary  (measured at the end of the skill's own phases; the "
                "re-command of the raw aim below is a control, not the grasp path)",
                flush=True,
            )
            print("# tip = cup left more than 0.5 rad off upright", flush=True)
            print(
                f"  {'pitch':>7} {'n':>3} {'max dxyz':>9} {'max rot':>8} {'tips':>5} {'margin':>8}",
                flush=True,
            )
            for pitch in sorted({row[0] for row in records}, reverse=True):
                rows = [row for row in records if row[0] == pitch]
                tips = sum(1 for row in rows if row[3] > 0.5)
                print(
                    f"  {pitch:>7.2f} {len(rows):>3} {max(r[1] for r in rows):>9.4f} "
                    f"{max(r[2] for r in rows):>8.4f} {tips:>5} "
                    f"{min(r[4] for r in rows):>+8.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
