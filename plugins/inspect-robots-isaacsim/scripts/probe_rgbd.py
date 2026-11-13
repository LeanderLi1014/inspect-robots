"""Offline RGB-D probe: camera framing, depth sanity and calibration accuracy.

Run on the host with the Isaac env python (headless, no GUI, no policy):

    /media/li/1/isaac6_env/bin/python scripts/probe_rgbd.py --seed 0
    /media/li/1/isaac6_env/bin/python scripts/probe_rgbd.py --sweep-near --settle 12
    /media/li/1/isaac6_env/bin/python scripts/probe_rgbd.py --seeds 0 1 2 3 --settle 12

Stage A (default): dump one frame per declared stream, report whether the depth
map is non-degenerate, whether the close-range view frames all three cubes, and
which base-frame axis each image direction corresponds to.

Stage B (--seeds): compare the RGB-D derived cube pose against the simulator's
privileged pose. **The truth is read here only, to validate the calibration; it
is never handed to a policy.** This script builds no policy at all.

--sweep-near moves the close-range camera through candidate positions in one
session (Camera.reset recomputes poses from the prim, it does not re-apply the
cfg offset, so a runtime pose survives reset) and dumps a frame for each.

--settle N holds the arm still for N physics steps after reset before dumping.
The reset frame can be rendered before the freshly spawned cubes have come to
rest, which makes the image and the privileged poses disagree; settling removes
that artefact from the calibration check.
"""

from __future__ import annotations

import argparse
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from grasp_fsm import GovernedEmbodiment

from inspect_robots.scene import Scene
from inspect_robots.types import Action
from inspect_robots_isaacsim import embodiment as emb_mod
from inspect_robots_isaacsim.rgbd_perception import CameraCalibration, RgbdPerception, wrap_yaw

# cube_2 is red, cube_1 blue, cube_3 green in the stock stack scene
# (stack_joint_pos_env_cfg.py spawns red_block.usd as cube_2).
_CUBE_COLOURS = (("cube_2", 0), ("cube_1", 2), ("cube_3", 1))
# The red block, i.e. the one the policy is asked to lift.
_TARGET_CUBE = "cube_2"
# Candidate close-range positions, all sharing the wide camera's orientation so
# the image-axis mapping stays the same. (x, y, z) in the robot base frame.
#
# With that orientation the optical axis meets the table at
# x = pos_x - 1.732 * (pos_z - 0.02), so a useful candidate has to be chosen to
# aim at the cube cluster (x ~ 0.51, y ~ 0), not just slid along the wide
# camera's own axis - sliding keeps the aim point fixed and leaves the cubes
# pinned to the bottom edge of the frame.
_NEAR_CANDIDATES = (
    (0.81, 0.0, 0.20),
    (0.86, 0.0, 0.225),
    (0.92, 0.0, 0.26),
    (0.99, 0.0, 0.30),
)


def _colour_mask(rgb: np.ndarray, channel: int) -> np.ndarray:
    """Dominant-channel mask, same margins as the red-cube segmenter."""
    arr = rgb.astype(np.float64)
    own = arr[..., channel]
    others = [arr[..., i] for i in range(3) if i != channel]
    mask = own > 50.0
    for other in others:
        mask &= (own - other) > 25.0
    return mask


def _blob(mask: np.ndarray) -> dict[str, Any] | None:
    """Area, bbox and centroid of a mask, or None when it is empty."""
    area = int(mask.sum())
    if area == 0:
        return None
    vs, us = np.nonzero(mask)
    return {
        "area": area,
        "u": float(us.mean()),
        "v": float(vs.mean()),
        "bbox": (int(us.min()), int(vs.min()), int(us.max()), int(vs.max())),
    }


def _project(calib: CameraCalibration, point: np.ndarray) -> tuple[float, float, float]:
    """Base-frame point -> (u, v, depth). Independent inverse of back_project."""
    cam = calib.rotation.T @ (np.asarray(point, dtype=np.float64) - calib.translation)
    depth = float(cam[2])
    if depth <= 0.0:
        return math.nan, math.nan, depth
    return (
        calib.fx * float(cam[0]) / depth + calib.cx,
        calib.fy * float(cam[1]) / depth + calib.cy,
        depth,
    )


def _save_png(path: Path, frame: np.ndarray) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    if frame.ndim == 3 and frame.shape[-1] == 1:
        frame = frame[:, :, 0]  # PIL wants (H, W) for grayscale, not (H, W, 1)
    Image.fromarray(frame).save(path)


def _save_annotated(
    path: Path,
    rgb: np.ndarray,
    calib: CameraCalibration,
    truth: dict[str, tuple[float, float, float, float]],
) -> None:
    """Mark where each privileged cube pose projects, to check truth vs render."""
    from PIL import Image, ImageDraw

    image = Image.fromarray(rgb).convert("RGB")
    draw = ImageDraw.Draw(image)
    for cube, pose in sorted(truth.items()):
        u, v, depth = _project(calib, np.array(pose[:3]))
        if not math.isfinite(u):
            continue
        draw.ellipse((u - 6, v - 6, u + 6, v + 6), outline=(255, 255, 0), width=2)
        draw.text((u + 8, v - 8), f"{cube} d={depth:.2f}", fill=(255, 255, 0))
        # Sample what the renderer actually drew at that pixel.
        ui, vi = round(u), round(v)
        if 0 <= vi < rgb.shape[0] and 0 <= ui < rgb.shape[1]:
            print(f"    render RGB at {cube} projection: {rgb[vi, ui].tolist()}")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _report_depth(name: str, raw: np.ndarray, near: float, far: float) -> None:
    finite = np.isfinite(raw)
    print(f"  {name}: shape={raw.shape} dtype={raw.dtype}")
    if not finite.any():
        print("    DEGENERATE: no finite depth at all")
        return
    values = raw[finite]
    at_near = float((values <= near + 1e-6).mean())
    at_far = float((values >= far - 1e-6).mean())
    print(
        f"    finite={finite.mean():.3f} min={values.min():.3f} max={values.max():.3f} "
        f"median={np.median(values):.3f} unique={len(np.unique(values))}"
    )
    print(f"    rails: at_near={at_near:.3f} at_far={at_far:.3f} (inf/nan={1 - finite.mean():.3f})")
    if len(np.unique(values)) < 8 or at_near > 0.98 or at_far > 0.98:
        print("    WARNING: depth looks degenerate (flat or pinned to a rail)")


def _report_axes(calib: CameraCalibration) -> None:
    """Image right / down / forward expressed in the base frame."""
    labels = ("right (+u)", "down  (+v)", "forward (+z)")
    for label, axis in zip(labels, calib.rotation.T, strict=True):
        print(f"    image {label} -> base ({axis[0]:+.3f}, {axis[1]:+.3f}, {axis[2]:+.3f})")


def _report_view(
    tag: str,
    rgb: np.ndarray,
    calib: CameraCalibration | None,
    truth: dict[str, tuple[float, float, float, float]],
    depth: np.ndarray | None,
    out: Path,
) -> None:
    """Blob framing plus, when calibration is known, a projection cross-check."""
    _save_png(out / f"{tag}.png", rgb)
    print(f"  {tag}: shape={rgb.shape} dtype={rgb.dtype} -> {out / f'{tag}.png'}")
    for cube, channel in _CUBE_COLOURS:
        blob = _blob(_colour_mask(rgb, channel))
        if blob is None:
            print(f"    {cube}: NOT VISIBLE")
            continue
        u0, v0, u1, v1 = blob["bbox"]
        line = (
            f"    {cube}: area={blob['area']}px centroid=({blob['u']:.1f},{blob['v']:.1f}) "
            f"bbox=({u0},{v0})-({u1},{v1}) span={u1 - u0 + 1}x{v1 - v0 + 1}"
        )
        if calib is not None and cube in truth:
            point = np.array(truth[cube][:3])
            pu, pv, pd = _project(calib, point)
            line += f" | truth projects to ({pu:.1f},{pv:.1f}) d={pd:.3f}"
            if math.isfinite(pu):
                line += f" err=({blob['u'] - pu:+.1f},{blob['v'] - pv:+.1f})px"
            if depth is not None and 0 <= int(blob["v"]) < depth.shape[0]:
                window = depth[
                    max(0, int(blob["v"]) - 3) : int(blob["v"]) + 4,
                    max(0, int(blob["u"]) - 3) : int(blob["u"]) + 4,
                ]
                good = window[np.isfinite(window) & (window > 0.0)]
                if good.size:
                    line += f" depth_median={np.median(good):.3f}m"
        print(line)


def _report_estimate(
    images: dict[str, np.ndarray],
    lines: list[str],
    calib: CameraCalibration | None,
    depth: np.ndarray | None,
    truth: dict[str, tuple[float, float, float, float]],
) -> None:
    """The policy-facing readout, and its error against the offline truth."""
    for line in lines:
        print(f"  policy line: {line}")
    rgb = images.get("base_rgb")
    if rgb is None or depth is None or calib is None:
        print("  RGB-D readout UNAVAILABLE (no calibration or no depth stream)")
        return
    estimate = RgbdPerception(calib).estimate(rgb, depth)
    if estimate is None:
        print("  RGB-D estimate: None (segmentation or depth rejected)")
        return
    print(
        f"  RGB-D estimate: x={estimate.x:.4f} y={estimate.y:.4f} z={estimate.z:.4f} "
        f"yaw={estimate.yaw:+.4f} range={estimate.range_m:.3f} area={estimate.area_px} "
        f"source={estimate.source}"
    )
    if _TARGET_CUBE not in truth:
        return
    tx, ty, tz, tyaw = truth[_TARGET_CUBE]
    # mod-90 distance: fmod keeps the sign, so a naive fmod(x + pi/4, pi/2) - pi/4
    # reports ~pi/2 for two yaws that are actually almost identical.
    dyaw = abs(wrap_yaw(estimate.yaw - tyaw))
    print(
        f"  truth (offline only): x={tx:.4f} y={ty:.4f} z={tz:.4f} yaw={tyaw:+.4f}\n"
        f"  ERROR dx={estimate.x - tx:+.4f} dy={estimate.y - ty:+.4f} "
        f"dz={estimate.z - tz:+.4f} dyaw={dyaw:.4f} rad"
    )
    ok = abs(estimate.x - tx) < 0.01 and abs(estimate.y - ty) < 0.01 and dyaw < 0.1
    print(f"  Stage B gate (|dx|,|dy| < 1cm, dyaw < 0.1rad): {'PASS' if ok else 'FAIL'}")


def _read_truth(emb: Any) -> dict[str, tuple[float, float, float, float]]:
    """Privileged cube poses, for this offline check only."""
    env = emb._env.unwrapped
    truth: dict[str, tuple[float, float, float, float]] = {}
    for cube, _ in _CUBE_COLOURS:
        try:
            body = env.scene[cube]
            pos = body.data.root_pos_w.torch[0].detach().cpu().numpy()
            quat = body.data.root_quat_w.torch[0].detach().cpu().numpy()
            x, y, z, w = (float(v) for v in quat[:4])
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            truth[cube] = (float(pos[0]), float(pos[1]), float(pos[2]), yaw)
        except Exception as exc:
            print(f"  truth unavailable for {cube}: {exc!r}")
    return truth


def _settle(emb: Any, observation: Any, steps: int) -> Any:
    """Hold the arm still for ``steps`` physics steps; return the last observation.

    The gripper stays open and the commanded pose is the one just read back, so
    nothing is touched - this only lets the freshly spawned cubes come to rest
    and the renderer catch up with them.
    """
    hold = np.array(observation.state["eef"], dtype=np.float32, copy=True)
    hold[4] = 1.0  # gripper open fraction, same scale as the state readback
    for _ in range(steps):
        result = emb.step(Action(data=hold))
        observation = result.observation
        if result.terminated or result.truncated:
            break
    return observation


def _snapshot(emb: Any, observation: Any, out: Path, tag: str) -> None:
    """Dump every stream plus the calibration / depth / estimate reports."""
    print(f"\n=== {tag} ===")
    images = observation.images
    lines = list(observation.extra.get("motion_report", {}).get("lines", []))
    for name, frame in images.items():
        print(f"  stream {name}: shape={frame.shape} dtype={frame.dtype}")
    depth_raw = emb._last_depth.get("base_depth")
    if depth_raw is not None:
        _report_depth("base_depth (metres)", depth_raw, 0.1, 2.0)
    if "base_depth" in images:
        grey = images["base_depth"]
        print(
            f"  base_depth (display): min={grey.min()} max={grey.max()} "
            f"mean={grey.mean():.1f} unique={len(np.unique(grey))}"
        )
        _save_png(out / f"{tag}_base_depth.png", grey)

    truth = _read_truth(emb)
    for cube, pose in sorted(truth.items()):
        print(f"  truth {cube}: x={pose[0]:.4f} y={pose[1]:.4f} z={pose[2]:.4f} yaw={pose[3]:+.4f}")

    base_calib: CameraCalibration | None = None
    for sensor in ("base_rgb", "near_rgb"):
        if sensor not in images:
            continue
        spec = next(c for c in emb.info.observation_space.cameras if c.name == sensor)
        calib = emb._camera_calibration(sensor, spec.width, spec.height)
        if calib is None:
            print(f"  {sensor}: CALIBRATION UNAVAILABLE")
            continue
        if sensor == "base_rgb":
            base_calib = calib
        print(
            f"  {sensor} calibration: fx={calib.fx:.2f} fy={calib.fy:.2f} "
            f"cx={calib.cx:.1f} cy={calib.cy:.1f}"
        )
        print(f"    pos={np.round(calib.translation, 4).tolist()}")
        _report_axes(calib)
        _report_view(
            f"{tag}_{sensor}",
            images[sensor],
            calib,
            truth,
            depth_raw if sensor == "base_rgb" else None,
            out,
        )
        if sensor == "base_rgb":
            _save_annotated(out / f"{tag}_truth_overlay.png", images[sensor], calib, truth)
            _dump_npz(out / f"{tag}.npz", images[sensor], depth_raw, calib, truth)
    _report_estimate(images, lines, base_calib, depth_raw, truth)


def _dump_npz(
    path: Path,
    rgb: np.ndarray,
    depth: np.ndarray | None,
    calib: CameraCalibration,
    truth: dict[str, tuple[float, float, float, float]],
) -> None:
    """Save the raw sensor pair so the estimator can be iterated on offline.

    Re-running Isaac for every estimator tweak costs a minute of boot time; the
    dump makes the calibration check a plain numpy exercise. The truth rides
    along for the offline gate only - it never reaches a policy.
    """
    if depth is None:
        return
    cubes = np.array([truth[c] for c, _ in _CUBE_COLOURS if c in truth], dtype=np.float64)
    names = np.array([c for c, _ in _CUBE_COLOURS if c in truth])
    np.savez_compressed(
        path,
        rgb=rgb,
        depth=depth,
        fx=calib.fx,
        fy=calib.fy,
        cx=calib.cx,
        cy=calib.cy,
        rotation=calib.rotation,
        translation=calib.translation,
        truth=cubes,
        truth_names=names,
    )


def main() -> None:
    """Boot the env headless and write the framing / calibration reports."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Stage B: several seeds")
    parser.add_argument("--out", default="logs/rgbd_probe", help="directory for the dumped frames")
    parser.add_argument(
        "--sweep-near",
        action="store_true",
        help="Stage A: try several close-range camera positions in one session",
    )
    parser.add_argument(
        "--near-pos", type=float, nargs=3, default=None, help="override the close-range position"
    )
    parser.add_argument(
        "--settle",
        type=int,
        default=0,
        help="hold steps after reset before dumping (lets the spawned cubes settle)",
    )
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.near_pos is not None:
        emb_mod._CAMERA_RIG["near_rgb"]["pos"] = tuple(args.near_pos)
        print(f"near_rgb position override: {args.near_pos}")

    emb = GovernedEmbodiment(
        task_id="Isaac-Stack-Cube-Franka-IK-Abs-v0",
        num_arm_joints=7,
        action_mode="eef_abs",
        cameras=(("base_rgb", 512, 512, 3), ("base_depth", 512, 512, 1), ("near_rgb", 512, 512, 3)),
        headless=True,
        state_keys={"gripper": "gripper_pos"},
        success_info_key="Episode_Termination/success",
        governor_echo=False,
        target_cube=_TARGET_CUBE,
    )
    scene = Scene(id="probe", instruction="Grasp the red cube and lift it.", init_seed=args.seed)

    with emb:
        try:
            _probe(emb, scene, args, out)
        except BaseException:
            # Isaac's app.close() ends the process with os._exit(0), which would
            # kill it before Python prints the traceback. Print it here first.
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            raise

    print(f"\nframes written to {out.resolve()}")


def _probe(emb: Any, scene: Scene, args: argparse.Namespace, out: Path) -> None:
    """Reset, snapshot, and optionally sweep the close-range camera."""
    seeds = args.seeds if args.seeds else [args.seed]
    for seed in seeds:
        observation = emb.reset(scene, seed=seed)
        if args.settle:
            print(f"\n--- seed{seed}: poses at reset, before {args.settle} hold steps ---")
            for cube, pose in sorted(_read_truth(emb).items()):
                print(
                    f"  {cube}: x={pose[0]:.4f} y={pose[1]:.4f} z={pose[2]:.4f} yaw={pose[3]:+.4f}"
                )
            observation = _settle(emb, observation, args.settle)
        _snapshot(emb, observation, out, f"seed{seed}")

    if args.sweep_near:
        camera = emb._env.unwrapped.scene["near_rgb"]
        rig = emb_mod._CAMERA_RIG["near_rgb"]
        for pos in _NEAR_CANDIDATES:
            camera.set_world_poses(
                positions=np.array([pos], dtype=np.float64),
                orientations=np.array([rig["rot"]], dtype=np.float64),
                convention="ros",
            )
            for seed in seeds:
                # reset re-renders (num_rerenders_on_reset) and re-spawns the
                # cubes at the same seeded poses, so the frames stay comparable.
                observation = emb.reset(scene, seed=seed)
                if args.settle:
                    observation = _settle(emb, observation, args.settle)
                _snapshot(emb, observation, out, f"near_{pos[0]:.2f}_{pos[2]:.3f}_seed{seed}")


if __name__ == "__main__":
    main()
