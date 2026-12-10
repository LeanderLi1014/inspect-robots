"""M2 acceptance: replay the scripted r1 pick-and-place through the env factory.

This boots Isaac once, builds the r1 through :class:`R1Env` (the gym-shaped
environment the embodiment will drive), then runs the fixed waypoint sequence
from ``pick_place_block_r1.py``. It must print ``RESULT: on card True`` with the
same key numbers as run32; after the verdict it also exercises the adapter's
real ``reset``/``step`` path with a small 6-D command, proving the wiring that
the LLM episodes will use.

    systemd-run --user --collect --unit=r1m2 -p LimitAS=infinity /bin/bash -c \
      '/media/li/1/isaac6_env/bin/python \
       plugins/inspect-robots-isaacsim/scripts/replay_pick_place_r1.py \
       --out /tmp/r1m2 > /tmp/r1m2.log 2>&1; echo EXIT=$? >> /tmp/r1m2.log'
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import traceback
from pathlib import Path

import numpy as np

faulthandler.enable()

from inspect_robots import Action, Scene  # noqa: E402
from inspect_robots_isaacsim import IsaacSimEmbodiment  # noqa: E402
from inspect_robots_isaacsim.robots.r1_env import R1Env, run_scripted_pick_place  # noqa: E402


def main() -> None:
    """Run the scripted sequence, then one adapter-level move."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="logs/r1_replay", help="where the summary JSON goes")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    env = R1Env(render_cameras=True, terminate_on_success=False)
    emb = IsaacSimEmbodiment(
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(
            ("left_rgb", 640, 480, 3),
            ("right_rgb", 640, 480, 3),
            ("right_depth", 640, 480, 1),
            ("breast_rgb", 640, 480, 3),
        ),
        depth_streams={"right_depth": ("right_rgb", 0.05, 3.0)},
        env_factory=lambda: env,
        headless=True,
        control_hz=12.0,
        name="r1-pick-place",
        record_camera=False,
    )

    try:
        scene = Scene(id="block-on-card", instruction="place the block on the card")
        observation = emb.reset(scene)
        print(
            f"reset obs images={sorted(observation.images)} state={sorted(observation.state)}",
            flush=True,
        )
        result = run_scripted_pick_place(env)

        # The scripted path calls the driver directly; this proves the adapter's
        # eef_abs expansion + R1Env.step path that the LLM will actually use.
        # The sequence ends with the tool top-down, so yaw=pitch=0 is the pose
        # the driver already holds; command the measured position plus 1 cm.
        pos_now = env.driver.ee_pose()[0].detach().cpu().numpy()
        target = np.array([*pos_now, 0.0, 0.0, 1.0], dtype=np.float64)
        target[2] += 0.01
        step = emb.step(Action(data=target))
        moved = float(step.observation.state["eef"][2]) - float(pos_now[2])
        print(f"adapter step: dz {moved * 1000:+.1f} mm images={sorted(step.observation.images)}")
        result["adapter_step_dz_mm"] = moved * 1000.0
        result["adapter_step_images"] = sorted(step.observation.images)

        summary = {
            key: (value.tolist() if isinstance(value, np.ndarray) else value)
            for key, value in result.items()
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"summary -> {out / 'summary.json'}")
    except BaseException:
        # Print before close(): Kit's app.close() can exit the process without
        # flushing a pending traceback, which is how earlier runs "finished"
        # with status 0 and no error.
        traceback.print_exc()
        raise
    finally:
        emb.close()


if __name__ == "__main__":
    main()
