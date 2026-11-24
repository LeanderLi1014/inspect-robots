"""Run a vision LLM grasping a MUG with the visual-servo skill (general grasp).

This is the general-grasp counterpart of ``run_visual_llm.py`` (the cube run,
which stays untouched). The architecture is "LLM as brain + servo skill as
muscle": the LLM reasons about where/when to grasp and calls the contributed
``servo_grasp`` tool, which perceives the object from RGB-D and returns a burst
of absolute servo waypoints aligning the jaws to it. Repeated calls close the
outer loop; the gripper close and lift are ordinary ``move_to`` calls.

What makes it general (vs the cube run)
---------------------------------------
* The target is the open-source MuJoCo mug (``Props/Cups/mug.usd``), swapped into
  the stock stack scene's ``cube_2`` entity via a ``scene_hook`` - so the grasp
  governor and the lift scorer, both bound to that entity, track the mug with no
  cube-specific code change.
* Perception is the depth-foreground ``ObjectPerception`` (``perception_mode=
  "object"``), not the red-cube colour mask. A workspace ROI keeps the foreground
  on the mug and away from the arm / distractor cubes.
* ``servo_skill=True`` exposes ``servo_grasp``; the LLM aligns by calling it
  rather than hand-probing yaw. The jaws aim onto the mug HANDLE through the
  perceived ``handle:`` affordance line (an RGB-D protrusion fix the LLM turns
  into the servo offset itself - no offline object measurements), and the
  governor's tactile windows start cube-shaped and retune online from the same
  perceived bar.

Run on the host terminal (GPU + display):

    source .env   # DEEPSEEK_API_KEY at the repo root
    /media/li/1/isaac6_env/bin/python scripts/run_grasp_mug.py

Honest status: a HANDLE grasp is harder than a body grasp (thin bar, object
centre offset from the jaws). The modules are offline-validated, but the ROI /
arm rejection and the lift height need an Isaac runtime iteration to tune - the
grasp aim itself is now computed online from the perceived handle affordance.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from grasp_fsm import GovernedEmbodiment, cube_lifted
from inspect_robots_agent import LLMAgentPolicy

from inspect_robots import eval
from inspect_robots.scene import Scene
from inspect_robots.scorer import episode_length, success_at_end
from inspect_robots.task import Epochs, Task

RECORD_VIDEO = True

# The mug asset (open-source MuJoCo mug, real size: ~89 mm body, ~72 mm tall).
MUG_USD = "/home/li/isaac_assets/Assets/Isaac/6.0/Isaac/Props/Cups/mug.usd"
# Keep the stock entity name so the governor probe / lift scorer track the mug.
MUG_ENTITY = "cube_2"
# Mug base on the table, centred in the reachable workspace (root prim = base).
MUG_POS = (0.50, 0.0, 0.002)
# Default depth-foreground search window around the mug: excludes the arm at
# rest (x < 0.42) and the distractor cubes parked at y = +/-0.30. x_max covers
# the handle tip (mug centre 0.50 + handle reach ~0.079 = 0.579). The LLM may
# retune this per frame with the set_roi tool (see SERVO_WORKSPACE for the
# hard bound); this is only where the search starts.
SERVO_ROI = (0.42, 0.66, -0.12, 0.12)
# Hard reachability envelope the set_roi tool clamps the search window into. The
# model chooses WHERE to look; code keeps it inside what the arm can reach and
# off the arm's own body (x_min stays >= 0.42). Wider y than the default lets the
# model re-frame to bring an off-centre or distractor-side object into view.
SERVO_WORKSPACE = (0.42, 0.75, -0.35, 0.35)
# Where the grasp aims (the handle bar), how high (the bar's lower part, inside
# the z<=0.03 close gate) and which wrist angle pinch across the perceived bar -
# all of it comes ONLINE from the RGB-D ``handle:`` affordance line, which the
# LLM turns into servo_grasp offsets. No offline-measured object constants here:
# on a real camera there is no USD asset to measure beforehand.
# Lift goal: the mug BASE must clear this height (higher than the cube's 0.10).
MIN_LIFT_Z = 0.15
# Handle-grasp tactile tuning: these are STARTING tolerances only - the run
# retunes the jaw window online from the perceived bar (``set_jaw_window``) and
# the width gauge from the perceived pinch. The bar is thin (lower empty-close
# threshold); lifted by the handle the mug hangs free and swings/tilts, so the
# grip/slip windows are wider than the cube's - the stable finger gap is the
# real hold signal (the cube-tuned slip drift once flagged the swing as a drop).
MUG_JAW_WINDOW = 0.12
MUG_FINGER_EMPTY = 0.003
MUG_GRIP_WINDOW = 0.10
MUG_SLIP_SAG = 0.035
MUG_SLIP_DRIFT = 0.04
# A handle grasp burns steps: the first servo from rest ~170, each gripper
# open/close ~80, plus the staged raise to 0.185. 600 ran out mid-lift; give margin.
MAX_STEPS = 900


def _mug_scene_hook(env_cfg: Any) -> None:
    """Swap the target cube for the mug and make the spawn deterministic.

    Runs inside ``_ensure_env`` after the app boots, so Isaac Lab imports are
    available. The distractor cubes stay in the scene (the stock observation
    terms reference them) but are parked outside the servo ROI.
    """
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
    scene = env_cfg.scene
    scene.cube_2.spawn = UsdFileCfg(
        usd_path=MUG_USD,
        scale=(1.0, 1.0, 1.0),
        rigid_props=props,
        semantic_tags=[("class", "mug")],
    )
    scene.cube_2.init_state = RigidObjectCfg.InitialStateCfg(pos=list(MUG_POS), rot=[0, 0, 0, 1])
    scene.cube_1.init_state = RigidObjectCfg.InitialStateCfg(
        pos=[0.5, 0.30, 0.0203], rot=[0, 0, 0, 1]
    )
    scene.cube_3.init_state = RigidObjectCfg.InitialStateCfg(
        pos=[0.5, -0.30, 0.0203], rot=[0, 0, 0, 1]
    )
    # Deterministic spawn: the EventManager skips a None term.
    if getattr(env_cfg, "events", None) is not None:
        env_cfg.events.randomize_cube_positions = None


class MugGraspEmbodiment(GovernedEmbodiment):
    """GovernedEmbodiment wired for the general-grasp mug HANDLE run.

    Reuses the grasp governor (hover/close/latch/staged-raise rules) and the lift
    scorer, both bound to the mug entity. Two adaptations for a handle grasp: the
    tactile windows start widened only for the swing and are retuned online from
    the perceived bar, and the width gauge reports what perception measures on
    the handle, not an offline constant.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Force object perception + the servo skill + the mug scene hook."""
        kwargs.setdefault("target_cube", MUG_ENTITY)
        kwargs.setdefault("perception_mode", "object")
        kwargs.setdefault("servo_skill", True)
        kwargs.setdefault("servo_roi", SERVO_ROI)
        kwargs.setdefault("servo_workspace", SERVO_WORKSPACE)
        kwargs.setdefault("servo_table_z", 0.0)
        kwargs.setdefault("scene_hook", _mug_scene_hook)
        kwargs.setdefault("jaw_window", MUG_JAW_WINDOW)
        kwargs.setdefault("finger_empty", MUG_FINGER_EMPTY)
        kwargs.setdefault("grip_window", MUG_GRIP_WINDOW)
        kwargs.setdefault("slip_sag", MUG_SLIP_SAG)
        kwargs.setdefault("slip_drift", MUG_SLIP_DRIFT)
        super().__init__(*args, **kwargs)
        self._jaw_window_synced = False

    def _sync_measured_width(self) -> None:
        """Feed the tactile gauges from the perceived handle, never a prior.

        The RGB-D affordance line carries the pinch thickness the pads should
        stop at; the distance from the perceived bar to the perceived centroid
        is the reach the jaw window must cover (plus clearance). Until a handle
        fix exists the constructor's starting tolerances stand.
        """
        handle = self.last_handle_estimate
        if handle is None:
            return
        self.governor.set_cube_width_mm(1000.0 * float(handle.pinch_m))
        if self._jaw_window_synced:
            return
        est = self.last_cube_estimate
        if est is None:
            return
        reach = math.hypot(float(handle.x) - float(est.x), float(handle.y) - float(est.y))
        self.governor.set_jaw_window(min(max(reach + 0.04, 0.03), 0.15))
        self._jaw_window_synced = True


def main() -> None:
    """Run one visual-LLM mug-grasp episode in a visible Isaac Sim window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        action=argparse.BooleanOptionalAction,
        default=RECORD_VIDEO,
        help="record the Isaac Sim viewport to an MP4 during the episode",
    )
    parser.add_argument("--video-out", default="logs/mug_run.mp4", help="viewport MP4 path")
    parser.add_argument("--camera-video-out", default="logs/mug_cam.mp4", help="camera MP4 path")
    parser.add_argument("--video-fps", type=int, default=10, help="recording frame rate")
    parser.add_argument("--headless", action="store_true", help="run without a GUI window")
    args = parser.parse_args()

    task = Task(
        name="llm-grasp-mug",
        scenes=[
            Scene(
                id="s1",
                instruction=(
                    "Grasp the ceramic mug by its BODY (the cylindrical cup, "
                    "clamping across it) and lift it high clear of the table. "
                    "Aim at the body centroid the object line reports, not the "
                    "handle. Ignore the coloured cubes. The gripper command is "
                    "BINARY: 0.0 closes, 1.0 opens."
                ),
                init_seed=0,
            )
        ],
        # success_at_end reads the stock cubes_stacked termination (never earned
        # by a lift-only goal, kept as reference). mug_lifted scores the actual
        # goal from the embodiment's privileged telemetry on the mug entity.
        scorer=[
            cube_lifted(min_z=MIN_LIFT_Z, hold_steps=10, name="mug_lifted"),
            success_at_end(),
            episode_length(),
        ],
        max_steps=MAX_STEPS,
        epochs=Epochs(count=1),
    )

    record_viewport = args.record and not args.headless
    if record_viewport:
        Path(args.video_out).parent.mkdir(parents=True, exist_ok=True)
        print(f"recording the Isaac viewport to {args.video_out}", flush=True)
    Path(args.camera_video_out).parent.mkdir(parents=True, exist_ok=True)

    emb = MugGraspEmbodiment(
        task_id="Isaac-Stack-Cube-Franka-IK-Abs-v0",
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(("base_rgb", 512, 512, 3), ("base_depth", 512, 512, 1), ("near_rgb", 512, 512, 3)),
        headless=args.headless,
        state_keys={"gripper": "gripper_pos"},
        success_info_key="Episode_Termination/success",
        record_video=record_viewport,
        video_out=args.video_out,
        video_fps=args.video_fps,
        record_camera=True,
        camera_video_out=args.camera_video_out,
        camera_record_name="near_rgb",
    )

    policy = LLMAgentPolicy(
        model="deepseek/deepseek-flash",
        pre_check=emb.governor.pre_check,
        max_llm_calls=30,
        transcript_echo=True,
        depth="off",
        max_speed_frac=0.8,
        eval_notes=(
            "EEF CONTROL: move_to takes absolute [x, y, z] in metres (robot base "
            "frame), a grasp yaw in radians about +z, and a gripper switch; "
            "state[eef] reads back the same [x, y, z, yaw, pitch, grip] (pitch "
            "stays 0 unless you command a tilt). The controller "
            "holds a vertical top-down pose.\n"
            "TASK: grasp the mug by its BODY - the cylindrical cup, not the "
            "handle. Clamp across the body at its centroid. Whatever you see in "
            "the image, decide from the numbers the sensing lines report - "
            "nothing in these notes tells you where the mug is.\n"
            "OBJECT READOUT: every observation enumerates the foreground blobs - "
            "one `object[i]:` line per blob (largest first; with a single blob the "
            "lines stay unnumbered `object:` / `handle:`), each followed by its "
            "`handle[i]:` sub-line. Object line: centroid x/y/z and bbox size in "
            "the base frame (RGB-D derived). Handle line: the protrusion that "
            "blob's depth cloud found - its direction from the centroid, the "
            "bar's xy centre, its z band and its pinch thickness (the span the "
            "pads squeeze across). All numbers are within the current search "
            "window (see SET_ROI).\n"
            "BINDING (the target is YOUR choice, never the perception's): when "
            "several object[i] lines appear, pick the target blob by binding the "
            "instruction to base_rgb - word shape/colour to what you see, spatial "
            "words to centroid x/y (down in the image = larger x, right = larger "
            "y). If nothing in the instruction picks one and the image cannot "
            "settle it, ask the operator; do not silently take the largest. Do "
            "the size comparison, the arithmetic and the servo_grasp offsets with "
            "ONE blob's numbers and its own handle[i] line - never mix lines of "
            "different blobs.\n"
            "DECIDE: compare the target object line's size against the 0.08 m jaw span. "
            "The body fits within the span -> clamp it directly at its centroid. The "
            "body is WIDER than the span (a full-size mug likely is) -> you cannot "
            "close across it; fall back to the bar the handle line reports.\n"
            "COMPUTE (all from the sensing lines - do not guess numbers). BODY "
            "strategy: grasp_offset_x = grasp_offset_y = 0 (aim at the object "
            "centroid); grasp_height = a point on the lower body (the object z or "
            "its lower edge) and it MUST be <= 0.03 (the close gate); grasp_yaw = "
            "0.0 (the body is round - footprint yaw is not meaningful). FALLBACK "
            "(body too wide): switch to the handle line - grasp_offset_x/y = bar - "
            "centroid, grasp_height = the bar z band lower part (<= 0.03), grasp_yaw "
            "pinches ACROSS the bar: dir +x or -x -> 0.0, dir +y or -y -> +/-1.57.\n"
            "SERVO_GRASP TOOL (your aligner): servo_grasp(note=..., grasp_height=..., "
            "grasp_offset_x=..., grasp_offset_y=..., grasp_yaw=...) perceives the "
            "object from RGB-D and returns absolute waypoints to centroid PLUS "
            "offset at your height and yaw; its note echoes what it used. Call it "
            "FIRST while the arm is still at rest, because once the hand moves over "
            "the mug the depth foreground may see the arm instead. After it plays, "
            "sleep, then check state[eef] against the bar coordinates.\n"
            "SET_ROI TOOL (your view framer): set_roi(x_min, x_max, y_min, y_max, "
            "note) moves the depth search window (base-frame metres) - call it when "
            "the target is clipped by the window, when the instruction points at "
            "something outside it, or when you want to inspect another area. Code "
            "clamps the window to the arm's reachable workspace and the reply "
            "echoes the window actually applied; re-read the object lines after.\n"
            "DEGRADE: if the handle line says `no protrusion detected`, estimate "
            "the offsets yourself from base_rgb/near_rgb (right = +y, down = +x) "
            "and still call servo_grasp; if the object line says NOT DETECTED the "
            "foreground is polluted (usually the arm) - re-check with an image.\n"
            "GRIPPER (binary): <= 0.5 CLOSE, > 0.5 OPEN. state[gripper]: open "
            "~+/-0.04, closed on nothing ~0.0, closed on a thin object ~+/-half its "
            "measured thickness.\n"
            "GRASP SENSOR: every observation carries a `grasp sensor:` line - HELD "
            "/ SLIPPING / NOTHING HELD with the finger gap in mm. A body grip reads "
            "HELD with the gap near the body's measured width (or the pads at their "
            "closed limit). Trust it over "
            "the image. A lifted mug SWINGS as it rises: a "
            "brief SLIPPING while the finger gap holds its thickness is swing, not "
            "a drop - lower a touch and keep going; do NOT re-open/re-close the "
            "gripper (each cycle costs ~80 steps). Only re-grasp if the gap truly "
            "opens toward the open span (the grip escaped).\n"
            "GOVERNOR (enforced in code; a rejected move costs nothing and returns "
            "the reason): a close only at z <= 0.03; a raise while held is capped at "
            "~4.5 cm per move against the READBACK (which lags ~1 cm), so ask ~4.2 cm "
            "to stay inside the cap; OPEN is refused above z 0.035 while HELD - lower "
            "to the table first; yaw may only change at hover height with the jaws "
            "open, so settle grasp_yaw during align, before descending.\n"
            "MOTION & LAG: IK converges ~4 cm/s; a move plays as many env steps as its "
            "largest delta needs. After any move > ~2 cm: sleep(1.0), judge only the "
            "settled readback, never re-issue the same target.\n"
            "CAMERAS: 'base_rgb' wide table view - find the mug body. "
            "'near_rgb' close-up of the grasp area for jaw/handle alignment. "
            "'base_depth' grayscale depth, BRIGHT = NEAR. Image right = +y, down = "
            "+x. Ignore the coloured cubes.\n"
            "BUDGET: 900 env steps. Plan it: servo_grasp ONCE from rest (~170 steps), "
            "close ONCE (~80), then leave ~400+ for the staged raise and verification. "
            "Each gripper open/close costs ~80 steps, so avoid re-cycling. Spend steps "
            "on cheap verification (sleep + look), never on blind descends or closes.\n"
            "GRASP PROCEDURE (one phase per move; re-check state[eef], the sensing "
            "lines, the grasp sensor and the image after every move):\n"
            "1. LOOK: read base_rgb, apply BINDING if several object lines exist, "
            "then read the target's object line and handle line. "
            "2. DECIDE: body fits the jaw span (clamp the centroid) or too wide (bar fallback). "
            "3. COMPUTE: body strategy -> offsets 0, grasp_height from the object "
            "lower edge (<= 0.03), yaw 0.0; on the bar fallback use the handle line. "
            "4. ALIGN: with the arm at rest, call servo_grasp with exactly those "
            "computed values. sleep(1.0), then check the readback against the "
            "coordinates your strategy targeted.\n"
            "5. VERIFY: on near_rgb the pads straddle your target (the body, or the "
            "bar on fallback) at about your grasp_height. If they miss by more than "
            "~1 cm, nudge the offsets by ~1 cm and call servo_grasp once more; then "
            "stop correcting.\n"
            "6. CLOSE: name only gripper 0.0, sleep(1.0), read the sensor. HELD -> next phase. "
            "NOTHING HELD: open, re-read the sensing lines, re-align, close again.\n"
            "7. TEST LIFT: raise to z ~0.05 (do not re-name the gripper), "
            "sleep(1.0), read the sensor. HELD -> proceed. SLIPPING -> lower to z "
            "~0.02 so the mug re-seats, sleep, re-read. NOTHING HELD -> lower, "
            "re-align, re-grasp.\n"
            "8. STAGED RAISE: moves of ~4.2 cm up to z ~0.185 (0.05 -> 0.092 -> "
            "0.134 -> 0.176 -> 0.185), sleep(1.0) and a sensor read after each. "
            "The mug BASE must clear "
            f"{MIN_LIFT_Z} m; at eef z ~0.185 the base is ~0.157 m "
            "up. Hold there HELD - the lift is done.\n"
            "Never close unless the phase-5 image check passed; never descend with the "
            "jaws closed on nothing."
        ),
    )

    with emb:
        (log,) = eval(task, policy, emb, log_dir="logs", seed=0)
        print("STATUS", log.status)
        for name, value in sorted(log.results.metrics.items()):
            print("METRIC", name, round(float(value), 4))
        if not args.headless:
            emb.spin_until_enter("Episode finished. Press Enter to close the Isaac Sim window...")


if __name__ == "__main__":
    main()
