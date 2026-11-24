"""Procedural cup / bowl / water USD assets, generated offline with pxr.

The demo tasks must not depend on the network asset mirrors (this box only has
``Props/Cups/mug.usd`` locally, and its body is wider than the 0.08 m jaw
span). Everything here is built from primitives so the grasp target can be
sized to what the gripper can actually close:

- ``make_cup``  : an open-top cylinder sized to the gripper, not to the eye: a
  50 mm barrel (the 80 mm pad span minus the lateral error the arm cannot avoid)
  on a foot ring, 95 mm tall so the pads meet the barrel and not the mouth.
- ``make_bowl`` : a shallow open vessel that catches the pour (rigid, heavy
  enough to sit still while water lands in it).
- ``make_ball`` : one small sphere; the runner spawns N copies as "water".

Visuals are smooth lathed triangle meshes (a profile polyline revolved in
``n_theta`` steps). Collision is a ring of thin box facets plus a bottom slab:
PhysX forbids triangle-mesh colliders on *dynamic* bodies, and the cup must be
dynamic because the gripper lifts it. The facets are each approximated as a
cube collider under an Xform, which compound-assembles into one convex-shelled
hull good enough to keep the water balls inside while tilting.

Run standalone to (re)generate the bundled set:
    python scripts/general_assets.py
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

OUT_DIR = Path(__file__).resolve().parent / "generated_assets"


def _lathe(profile: list[tuple[float, float]], n_theta: int) -> tuple[list[Gf.Vec3f], list[int]]:
    """Revolve an ``(r, z)`` profile about +z into (points, triangle indices).

    The profile is a polyline (walls, rim, floor); consecutive profile points
    make quad strips, emitted as two CCW triangles each (outward normals when
    the profile runs bottom -> rim as constructed below).
    """
    pts: list[Gf.Vec3f] = []
    for r, z in profile:
        for k in range(n_theta):
            a = 2.0 * math.pi * k / n_theta
            pts.append(Gf.Vec3f(r * math.cos(a), r * math.sin(a), z))
    tris: list[int] = []
    for i in range(len(profile) - 1):
        for k in range(n_theta):
            k2 = (k + 1) % n_theta
            a = i * n_theta + k
            b = i * n_theta + k2
            c = (i + 1) * n_theta + k
            d = (i + 1) * n_theta + k2
            tris += [a, c, b, b, c, d]
    return pts, tris


def _add_mesh(
    stage: Usd.Stage, parent: str, name: str, pts: list[Gf.Vec3f], tris: list[int], color: Gf.Vec3f
) -> None:
    """Attach a flat-shaded display-colored mesh prim under ``parent``."""
    mesh = UsdGeom.Mesh.Define(stage, f"{parent}/{name}")
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr([3] * (len(tris) // 3))
    mesh.CreateFaceVertexIndicesAttr(tris)
    mesh.CreateDisplayColorAttr([color])
    mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)


def _add_box_collider(
    stage: Usd.Stage,
    parent: str,
    name: str,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    yaw: float = 0.0,
) -> None:
    """A scaled + rotated cube carrying the pxr collision API.

    Marked ``purpose=guide`` so Hydra renders nothing for it: PhysX still builds
    the collider (that is IsaacLab's own convention for collision geometry), but
    without it the wall facets show up as a cage of white boxes around the cup
    and the bowl, hiding the vessel and the water inside it from the cameras the
    agent - and the human grading the video - have to read.
    """
    cube = UsdGeom.Cube.Define(stage, f"{parent}/{name}")
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    xf.AddRotateZOp().Set(math.degrees(yaw))
    xf.AddScaleOp().Set(Gf.Vec3d(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _rigid_body(root: Usd.Prim, mass: float) -> None:
    """Mark the root dynamic with a sane demo mass (grams-scale objects)."""
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass_api = UsdPhysics.MassAPI.Apply(root)
    mass_api.CreateMassAttr().Set(mass)


def _static_collider(root: Usd.Prim) -> None:
    UsdPhysics.CollisionAPI.Apply(root)


def _define_material(
    stage: Usd.Stage, path: str, *, friction: float, restitution: float
) -> UsdShade.Material:
    """Author one USD Physics material prim.

    PhysX merges the two sides of a contact by AVERAGE unless told otherwise, and
    the standalone pxr that authors these files has no ``PhysxSchema`` (no
    combine-mode attribute), so every number below is written knowing it will be
    averaged against the 0.5 default of whatever it touches. That is what makes
    the pour a friction problem rather than an angle problem: parcels sliding on
    a bare 0.5 wall need the axis ``atan(0.5)`` = 28 deg past horizontal (a
    readback past 2.03 rad), and every degree of that extra tilt levers the cup
    further out of the jaws. Keep the surfaces the water touches near 0.02 and
    the parcels begin to OOZE a few degrees past horizontal, slowly enough to
    land under the mouth instead of jetting past the bowl.
    """
    mat = UsdShade.Material.Define(stage, path)
    pmat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    pmat.CreateStaticFrictionAttr(friction)
    pmat.CreateDynamicFrictionAttr(friction)
    pmat.CreateRestitutionAttr(restitution)
    return mat


def _bind(prim: Usd.Prim, mat: UsdShade.Material) -> None:
    """Bind a material to a COLLIDER prim, never to the rigid-body root.

    USD Physics does not allow a collider on the body prim at all (see
    ``make_ball``), and PhysX looks materials up on the shape that collides.
    """
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def _profile_cup(
    r_out: float,
    h: float,
    wall: float,
    foot: float,
    floor: float,
    flare_r: float | None = None,
    flare_h: float = 0.012,
) -> list[tuple[float, float]]:
    """Cup cross-section, traversed outside-bottom -> up the outside -> rim -> down the inside.

    ``flare_r`` turns the top ``flare_h`` into a collar wider than the barrel - the
    lip of a beaker. Its job is not looks: it is the only thing that bounds where the
    finger pads can reach (see ``make_cup``).
    """
    r_in = r_out - wall
    profile = [(0.0, foot), (r_out, foot)]  # under-floor centre, outer base edge
    if flare_r is None:
        profile += [(r_out, h), (r_in, h)]  # up the outer wall, over the rim
    else:
        profile += [
            (r_out, h - flare_h),  # up the barrel to the shoulder
            (flare_r, h - flare_h),  # out over the collar underside
            (flare_r, h),  # up the collar's outside
            (r_in, h),  # in over the rim
        ]
    profile += [(r_in, floor + foot), (0.0, floor + foot)]  # inner wall, floor centre
    return profile


def _profile_bowl(
    r_out: float, depth: float, wall: float, floor: float, foot: float
) -> list[tuple[float, float]]:
    """Bowl cross-section: wider than deep, straight tapered-enough walls for the demo."""
    r_in = r_out - wall
    return [
        (0.0, foot),
        (r_out, foot),
        (r_out, foot + depth),  # outer rim
        (r_in, foot + depth),  # rim top
        (r_in, foot + floor),  # inner wall down to the inner floor
        (0.0, foot + floor),
    ]


def _collider_ring(
    stage: Usd.Stage,
    parent: str,
    r_mid: float,
    wall: float,
    z_lo: float,
    z_hi: float,
    r_bot: float,
    prefix: str,
    n_facets: int = 14,
    material: UsdShade.Material | None = None,
    add_floor: bool = True,
) -> None:
    """Bottom slab + ``n_facets`` tangential wall boxes around ``r_mid``.

    ``material`` binds a surface treatment to every box of this ring, and
    ``add_floor=False`` builds the wall ring alone - that pair is how the cup's
    inner liner is authored: a second, slightly smaller ring of guide boxes
    INSIDE the structural wall, overlapping it by a millimetre (same rigid body,
    so PhysX never self-collides them) whose only job is to present a slippery
    face to the water.
    """
    h = z_hi - z_lo
    facet_w = wall + 0.002  # overlap neighbours radially a hair to plug seams
    facet_l = 2.2 * math.pi * r_mid / n_facets  # a touch over one segment
    for k in range(n_facets):
        a = 2.0 * math.pi * (k + 0.5) / n_facets
        _add_box_collider(
            stage,
            parent,
            f"{prefix}_wall_{k}",
            (r_mid * math.cos(a), r_mid * math.sin(a), (z_lo + z_hi) / 2.0),
            (facet_l, facet_w, h),
            yaw=a,
        )
        if material is not None:
            _bind(stage.GetPrimAtPath(f"{parent}/{prefix}_wall_{k}"), material)
    if add_floor:
        _add_box_collider(
            stage,
            parent,
            f"{prefix}_floor",
            (0.0, 0.0, z_lo - 0.004),
            (2.1 * r_bot, 2.1 * r_bot, 0.010),
        )
        if material is not None:
            _bind(stage.GetPrimAtPath(f"{parent}/{prefix}_floor"), material)


def make_cup(
    path: Path,
    *,
    r_out: float = 0.025,
    h: float = 0.135,
    wall: float = 0.005,
    flare_r: float | None = None,
    flare_h: float = 0.012,
    liner_r: float = 0.0215,
    n_theta: int = 36,
    color: Gf.Vec3f = Gf.Vec3f(0.90, 0.92, 0.95),
    mass: float = 0.095,
    liner_friction: float = 0.02,
    grip_friction: float = 0.5,
) -> None:
    """Write a tall, slim tumbler USD: 50 mm barrel, 135 mm high, one diameter.

    WHY THE BARREL SHRANK TO 50 mm (run 15 measured the whole failure). The pads
    separate along the wrist's own x, so with the jaw line set to yaw 1.57 (the
    pour-safe line) that separation is along WORLD y, and the arm's y never settles
    where it is told: a plain descent from 0.28 to the floor dragged the readback
    11 mm in y on its own, and the servo's centroid was another 5 mm off. A 58 mm
    barrel inside an 80 mm span leaves 11 mm per side - less than the error - so a
    pad arrived ON the wall, the descent "stalled" there and every further millimetre
    walked the cup across the table until it fell off it. 50 mm leaves 15 mm, which
    is the smallest body that clears the measured error, and the water does not care
    because its liner keeps its own radius (``liner_r``, decoupled from the wall).

    AND WHY IT IS 135 mm AND NOT 95 (runs 16-17, settled from the hand's own USD
    colliders). The pads hang from 8.8 mm BELOW to 44.9 mm ABOVE the z the
    observation reports - the cube task grips a 44.8 mm cube at eef z=0.012 and reads
    a 42.7 mm gap, which says both that the gap reading IS the width between the pads
    and where the band sits. But the hand BODY is 63.2 mm across the jaw line -
    WIDER than this barrel - and its own collider bottoms out 37.4 mm ABOVE the
    reported z, so a descent onto an upright cup never gets the pads past the rim:
    the PALM seats on the rim and stops the hand at rim - 37 mm (run 17 stalled at
    0.104 under a 0.137 rim). What the jaws then pinch is 46 mm of barrel under the
    rim, at any cup height - so height is not what keeps the pads out of the mouth,
    and a flared collar is strictly worse (it narrows the clearance exactly where the
    pads end up, which is why run 15's collar was dropped). The tall body buys two
    other things: the seat lands clear ABOVE the turned wrist's kinematic floor (run
    15 stalled at 0.061 even 16 cm from any object), so the descent ends on a stop the
    agent can feel instead of on a reach limit the solver pays for by dragging the
    readback 1-3 cm in x; and it gives room to stack the water in the UPPER half
    (``WaterSpec.z0`` 0.090 of a 135 mm cup), so the parcels climb ~25 mm to the lip
    instead of ~80 mm and the pour threshold stays inside the ~1.7 rad the pinch
    survives.

    TWO surfaces, deliberately opposite. The water side is a thin liner ring just
    inside the wall (inner face at ``liner_r - 0.0025`` = 19 mm, floor included)
    carrying a near-frictionless material: on the bare wall the parcels need a
    readback past 2.03 rad, deep in the region where no pinch survives, and the liner
    lets them ooze out a little past horizontal instead. The grip side stays at
    PhysX's stock 0.5 - authored explicitly so the number is visible - because RAISING
    it broke the grasp: at 1.0 the pads stopped sliding down the barrel into the
    settled pinch they reach at 0.5, the lift ran on a shallow ~43 mm grip and the cup
    walked out at the FIRST 0.2 rad tilt stage (run 12), instead of holding to 1.85 as
    it did in run 11. The cup is light (95 g, scaled with the taller body) and the
    water stacks in the UPPER half (``WaterSpec.z0`` 0.090 of a 135 mm cup) so the
    parcels only climb ~25 mm to the lip instead of ~80 mm.
    """
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/cup").GetPrim()
    stage.SetDefaultPrim(root)
    pts, tris = _lathe(
        _profile_cup(r_out, h, wall, foot=0.002, floor=0.004, flare_r=flare_r, flare_h=flare_h),
        n_theta,
    )
    _add_mesh(stage, "/cup", "body", pts, tris, color)
    grip = _define_material(stage, "/cup/grip_material", friction=grip_friction, restitution=0.02)
    _collider_ring(
        stage,
        "/cup",
        r_out - wall / 2.0,
        wall,
        0.002,
        h if flare_r is None else h - flare_h,
        r_out,
        "hit",
        material=grip,
        add_floor=False,
    )
    if flare_r is not None:
        # Only when a collar is asked for: a wall ring of its own at the flare radius.
        _collider_ring(
            stage,
            "/cup",
            flare_r - wall / 2.0,
            wall,
            h - flare_h,
            h,
            flare_r,
            "lip",
            material=grip,
            add_floor=False,
        )
    liner = _define_material(
        stage, "/cup/liner_material", friction=liner_friction, restitution=0.02
    )
    _collider_ring(
        stage,
        "/cup",
        liner_r,
        0.003,
        0.002,
        h,
        liner_r,
        "lin",
        material=liner,
    )
    _rigid_body(root, mass)
    stage.GetRootLayer().Save()


def make_bowl(
    path: Path,
    *,
    r_out: float = 0.075,
    depth: float = 0.032,
    wall: float = 0.004,
    n_theta: int = 48,
    color: Gf.Vec3f = Gf.Vec3f(0.15, 0.45, 0.85),
    mass: float = 0.35,
) -> None:
    """Write a wide shallow bowl USD.

    It must be a *dynamic rigid body*, not a static collider: the runner places
    it in a stock scene slot typed ``RigidObjectCfg``, and IsaacLab then demands
    exactly one RigidBodyAPI under that prim ("Expected exactly one RigidBodyAPI
    prim under '.../Cube_3', found 0"). The mass is ~4x the water parcels' total
    so the pour does not shove it around.

    The diameter is 150 mm, not the 120 mm of the first drafts: the parcels
    leave the mouth with some lateral speed, so the receiver needs margin around
    the landing spot rather than an exact aim. It still clears the cup at
    x 0.44 (near rim 0.4875 vs cup outer wall 0.469).
    """
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/bowl").GetPrim()
    stage.SetDefaultPrim(root)
    pts, tris = _lathe(_profile_bowl(r_out, depth, wall, floor=0.002, foot=0.002), n_theta)
    _add_mesh(stage, "/bowl", "body", pts, tris, color)
    _collider_ring(
        stage, "/bowl", r_out - wall / 2.0, wall, 0.002, depth + 0.002, r_out, "hit", n_facets=20
    )
    _rigid_body(root, mass)
    stage.GetRootLayer().Save()


def make_ball(
    path: Path,
    *,
    radius: float = 0.005,
    color: Gf.Vec3f = Gf.Vec3f(0.20, 0.55, 0.95),
    mass: float = 0.002,
    friction: float = 0.1,
    restitution: float = 0.02,
) -> None:
    """Write one sphere USD used as a water parcel (spawned N times).

    The rigid body and the collider live on SEPARATE prims, exactly as in the
    cup and the bowl. USD Physics does not allow ``PhysicsCollisionAPI`` on the
    same prim as ``PhysicsRigidBodyAPI``, and PhysX does not complain - it just
    builds a colliderless point mass, so every parcel fell straight through the
    cup, the table and the world (the end-of-episode census read
    ``root_pos_z = -28875 m`` for all 24 of them). A cup holding nothing can
    never pour, which is why four runs of tilt physics looked like a geometry
    problem instead of this one-line authoring bug.

    The collider also carries its own low-friction, low-restitution material
    (see ``_define_material``): the parcels must ooze out of a tilted rim and land
    where they drop, not skitter off a bounce.
    """
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/water_ball").GetPrim()
    stage.SetDefaultPrim(root)
    geom = UsdGeom.Sphere.Define(stage, "/water_ball/geom")
    geom.CreateRadiusAttr(radius)
    geom.CreateDisplayColorAttr([color])
    UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    _bind(
        geom.GetPrim(),
        _define_material(stage, "/water_ball/physmat", friction=friction, restitution=restitution),
    )
    _rigid_body(root, mass)
    stage.GetRootLayer().Save()


def ensure_assets(out_dir: Path = OUT_DIR) -> dict[str, Path]:
    """Generate the demo set unless it already exists; return their paths.

    Authoring goes through a temporary directory and the finished files are
    swapped in with ``os.replace``. ``Usd.Stage.CreateNew`` truncates its target
    the moment it is called, so any exception raised while the stage is being
    filled left an empty crate behind on disk - and a half-written file passes an
    ``is_file()`` check forever after, so every later run spawned an invisible,
    colliderless nothing and looked like a physics failure rather than a
    generator crash.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        "cup": out_dir / "cup_small.usd",
        "bowl": out_dir / "bowl.usd",
        "ball": out_dir / "water_ball.usd",
    }
    if all(p.is_file() for p in targets.values()):
        return targets
    staging = out_dir / ".staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True, exist_ok=True)
    try:
        make_cup(staging / targets["cup"].name)
        make_bowl(staging / targets["bowl"].name)
        make_ball(staging / targets["ball"].name)
        for path in targets.values():
            os.replace(staging / path.name, path)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return targets


if __name__ == "__main__":
    for kind, p in ensure_assets().items():
        print(f"{kind}: {p} ({p.stat().st_size} bytes)")
