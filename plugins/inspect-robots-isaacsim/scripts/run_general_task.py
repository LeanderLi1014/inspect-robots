"""Compatibility entry point: neutral pour task + LLM policy + Isaac scene.

Run on the host terminal (GPU + display):

    source .env
    /media/li/1/isaac6_env/bin/python scripts/run_general_task.py --task pour

The task definition is provided by ``inspect-robots-tasks``. This module only
composes it with the Isaac pour scene and retains backend telemetry. A human
judges the recorded video; the simulator water census is diagnostic only.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from grasp_fsm import FOOTPRINT_PAD_MARGIN, GovernedEmbodiment, cube_lifted
from inspect_robots_agent import LLMAgentPolicy
from inspect_robots_tasks import pour_task
from pour_scene import (
    BOWL_R_OUT,
    TASKS,
    _asset_kinds,
    _base_notes,
    _blob_clashes,
    _ensure_assets_offline,
    _layout,
    _make_scene_hook,
    _near_camera_rig,
    _pour_report,
)

from inspect_robots import eval
from inspect_robots.rubric import Rubric
from inspect_robots.scene import Scene
from inspect_robots.scorer import episode_length, success_at_end

if TYPE_CHECKING:
    from inspect_robots.rollout import Record

RECORD_VIDEO = True


class _CliVerdict:
    """Record a verdict given on the command line instead of asking for one.

    The ``operator`` grader stops every trial at a y/n prompt, but this task is
    judged from the recorded video, not from the terminal. This satisfies the
    same contract - set ``operator_judgement``, append an operator event - which
    is all the ``operator`` scorer reads.
    """

    name = "cli-verdict"

    def __init__(self, verdict: str) -> None:
        self._verdict = verdict

    def grade(self, record: Record, scene: Scene) -> None:
        """Write the verdict without touching stdin."""
        from inspect_robots.transcript import operator_event

        record.operator_judgement = self._verdict
        record.events.append(
            operator_event(t=len(record.steps), verdict=self._verdict, source="cli")
        )


class GeneralEmbodiment(GovernedEmbodiment):
    """Governed Isaac embodiment with target-specific tactile blob binding."""

    def _sync_measured_width(self) -> None:
        """Feed the width gauge from the blob nearest the privileged target pose."""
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
        "--verdict",
        choices=("y", "n"),
        default=None,
        help="record this success verdict instead of asking at the end of the trial; "
        "omit it to skip grading altogether, which leaves the run without a judgement",
    )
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
    prompt_spec = replace(spec, instruction=instruction)
    video_out = args.video_out or f"{spec.video_prefix}_run.mp4"
    camera_video_out = args.camera_video_out or f"{spec.video_prefix}_cam.mp4"

    # Resolve assets before Isaac boots: authoring needs pxr in a child process.
    assets = _ensure_assets_offline(_asset_kinds(spec))
    for kind in sorted(assets):
        print(f"asset {kind}: {assets[kind]}", flush=True)

    neutral = pour_task(instruction=instruction, max_steps=spec.max_steps)
    scene = Scene(
        id="s1",
        instruction=instruction,
        init_seed=0,
        target=neutral.scenes[0].target,
        metadata=neutral.scenes[0].metadata,
        # Backend diagnostics remain scene-scoped; they do not define neutral success.
        rubrics=(
            Rubric("cup_lifted", cube_lifted(min_z=spec.lift_z, hold_steps=10)),
            Rubric("success_at_end", success_at_end()),
            Rubric("episode_length", episode_length()),
        ),
    )
    task = replace(neutral, scenes=(scene,))

    record_viewport = args.record and not args.headless
    roi, centre = _layout(spec)
    print(f"search window {roi}, viewport centre {centre}", flush=True)
    for clash in _blob_clashes(spec):
        print(f"WARNING: {clash}; the depth foreground may merge them into one blob", flush=True)
    view_zoom = spec.view_zoom if args.view_zoom is None else max(0.02, args.view_zoom)
    view = centre if (view_zoom < 1.0 and not args.headless) else None
    if view is not None:
        print(f"framing the viewport on {view} at {view_zoom:.2f}x its start distance", flush=True)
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
        camera_record_name="base_rgb",
        camera_rig_overrides={"near_rgb": _near_camera_rig(centre)},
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

    # The receiving bowl is a fixed obstacle: keep the wrist (and any held cup)
    # above its rim inside its footprint, so a sag or a low set-down cannot
    # drag anything through the rim and shove the bowl across the table.
    for entity in spec.entities:
        if entity.kind == "bowl":
            emb.governor.protect_footprint(
                entity.pos[0], entity.pos[1], BOWL_R_OUT + FOOTPRINT_PAD_MARGIN
            )

    policy = LLMAgentPolicy(
        model="deepseek/deepseek-flash",
        pre_check=emb.governor.pre_check,
        max_llm_calls=60,
        transcript_echo=True,
        depth="off",
        max_speed_frac=0.8,
        eval_notes=_base_notes(prompt_spec),
    )

    # No interactive grading: the video is the evidence, so the run ends by itself.
    grader = _CliVerdict(args.verdict) if args.verdict else None
    with emb:
        (log,) = eval(task, policy, emb, log_dir="logs", seed=0, grader=grader)
        print("STATUS", log.status)
        for name, value in sorted(log.results.metrics.items()):
            print("METRIC", name, round(float(value), 4))
        _pour_report(emb, spec)


if __name__ == "__main__":
    main()
