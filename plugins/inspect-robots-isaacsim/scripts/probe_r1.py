"""Read-only audit of the r1 asset, driven by :mod:`inspect_robots_isaacsim.robots.r1`.

It exists to answer the questions the USD text cannot, and to answer them with
the same numbers the rest of the project uses rather than a second copy of them:

  1. does the articulation load, and what are the joint limits PhysX uses
  2. does every right-arm joint actually move - j12 included, which the
     demonstration data holds at 1.491 rad but the robot does not have to
  3. how wide does the jaw really open across its stroke
  4. where the fingers are in the gripper's frame (the grasp point)

Run headless, no cameras, no policy:

    /media/li/1/isaac6_env/bin/python scripts/probe_r1.py
"""

from __future__ import annotations

import argparse
import faulthandler

faulthandler.enable()

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
args.enable_cameras = False

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

from inspect_robots_isaacsim.robots import r1  # noqa: E402

#: One right-arm joint to nudge, to show it is not welded shut.
J12 = "j12"
J12_STEP = 0.2


def main() -> None:
    """Load the asset, check the arm, and measure the jaw."""
    print(f"usd: {r1.USD_PATH}  exists={r1.USD_PATH.is_file()}", flush=True)
    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, device="cuda:0"))

    from pxr import Usd

    stage = Usd.Stage.Open(str(r1.USD_PATH))
    print(f"default prim: {stage.GetDefaultPrim().GetPath()}", flush=True)

    robot = Articulation(cfg=r1.articulation_cfg(prim_path="/World/R1"))
    print("articulation spawned", flush=True)
    sim.reset()
    robot.update(1.0 / 120.0)

    names = list(robot.data.joint_names)
    idx = {n: i for i, n in enumerate(names)}
    lim = robot.data.joint_pos_limits[0].detach().cpu().numpy()
    bodies = list(robot.data.body_names)
    print(f"\njoints ({len(names)}): {names}", flush=True)
    print(f"bodies ({len(bodies)})\n", flush=True)

    missing = [
        j for j in (*r1.RIGHT_ARM_JOINTS, *r1.LEFT_ARM_JOINTS, *r1.FINGER_JOINTS) if j not in idx
    ]
    print(f"joints named by the description but absent: {missing or 'none'}", flush=True)
    for j in (*r1.RIGHT_ARM_JOINTS, *r1.FINGER_JOINTS):
        lo, hi = lim[idx[j]]
        print(f"  {j:22s} [{lo:+.4f}, {hi:+.4f}]  travel {hi - lo:.4f}", flush=True)

    def hold(joint_pos: dict[str, float], steps: int = 120) -> None:
        target = robot.data.default_joint_pos.clone()
        for name, value in joint_pos.items():
            target[0, idx[name]] = value
        for _ in range(steps):
            robot.set_joint_position_target(target)
            robot.write_data_to_sim()
            sim.step(render=False)
            robot.update(1.0 / 120.0)

    def measured() -> dict[str, float]:
        return {
            n: robot.data.joint_pos[0, idx[n]].item()
            for n in (*r1.RIGHT_ARM_JOINTS, *r1.FINGER_JOINTS)
        }

    # ---- does the right arm move, all seven joints? ---------------------- #
    before = measured()
    target_j12 = before[J12] + J12_STEP
    hold({J12: target_j12})
    after = measured()
    moved = after[J12] - before[J12]
    print(
        f"\n{J12}: {before[J12]:+.4f} -> {after[J12]:+.4f} "
        f"(asked {J12_STEP:+.3f}, got {moved:+.4f}) "
        f"{'MOVES' if abs(moved) > 0.5 * J12_STEP else 'STUCK'}",
        flush=True,
    )
    hold({J12: before[J12]})

    # ---- how wide does the jaw really open? ------------------------------ #
    def pad_span(link: str) -> tuple[float, float] | None:
        """World span of one finger's mesh along the closing axis.

        A USD BBoxCache cannot answer this - it reads the authored xform while
        PhysX moves the bodies in its own buffers, so the box stays at the spawn
        pose (measured 2026-12-03: identical numbers closed and open). Rotating
        the mesh extent's eight corners by the body quaternion gives the span
        the pads actually occupy.
        """
        import omni.usd
        from isaaclab.utils.math import quat_apply
        from pxr import Usd, UsdGeom

        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath("/World/R1")
        ext = None
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if prim.GetTypeName() == "Mesh" and f"/{link}/" in str(prim.GetPath()):
                ext = UsdGeom.Mesh(prim).GetExtentAttr().Get()
                break
        if ext is None:
            return None
        body = bodies.index(link)
        pos = robot.data.body_pos_w[0, body]
        quat = robot.data.body_quat_w[0, body]
        ys = []
        for x in (ext[0][0], ext[1][0]):
            for y in (ext[0][1], ext[1][1]):
                for z in (ext[0][2], ext[1][2]):
                    corner = torch.tensor([[x, y, z]], device=pos.device, dtype=pos.dtype)
                    ys.append((pos + quat_apply(quat.unsqueeze(0), corner))[0, 1].item())
        return min(ys), max(ys)

    # The waist yaw puts the gripper's closing axis along world y, so world y is
    # the axis to measure on. It is the pose the dataset starts from.
    for closure in (r1.CLOSURE_OPEN, 0.25, 0.5, 0.75, r1.CLOSURE_CLOSED):
        left, right = r1.closure_to_fingers(closure)
        hold({r1.LEFT_FINGER: left, r1.RIGHT_FINGER: right})
        got = measured()
        spans = pad_span("r_left_finger_link"), pad_span("r_right_finger_link")
        if all(spans):
            (llo, lhi), (rlo, rhi) = spans
            gap = max(llo, rlo) - min(lhi, rhi)  # inner faces, order-agnostic
            print(
                f"\n[closure {closure:.2f}] joints {got[r1.LEFT_FINGER]:+.4f} / "
                f"{got[r1.RIGHT_FINGER]:+.4f}  -> pads [{llo * 1e3:+.1f}, {lhi * 1e3:+.1f}] "
                f"and [{rlo * 1e3:+.1f}, {rhi * 1e3:+.1f}] mm"
            )
            print(
                f"      PAD GAP = {gap * 1e3:+.2f} mm "
                f"(predicted by pad_gap(): {r1.pad_gap(closure) * 1e3:+.2f} mm)"
            )

    print(
        "\nright wrist at the dataset start pose: "
        f"{np.round(robot.data.body_pos_w[0, bodies.index(r1.EE_BODY)].cpu().numpy(), 4)}"
    )
    sim.clear_instance()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
