"""Procedural cup / bowl / water USD assets, generated offline with pxr.

The demo tasks must not depend on the network asset mirrors (this box only has
``Props/Cups/mug.usd`` locally, and its body is wider than the 0.08 m jaw
span). Everything here is built from primitives so the grasp target can be
sized to what the gripper can actually close:

- ``make_cup``  : an open-top cylinder sized to the gripper, not to the eye: a
  50 mm barrel (the 80 mm pad span minus the lateral error the arm cannot avoid)
  on a foot ring, 125 mm tall so the pads meet the barrel and not the mouth.
- ``make_bowl`` : a funnel-shaped bowl that catches the pour and KEEPS it (rigid,
  heavy enough to sit still while water lands in it, and its inner surface only
  ever descends toward the axis - see the function).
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

import itertools
import math
import os
import shutil
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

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
    tilt: float = 0.0,
) -> None:
    """A scaled + rotated cube carrying the pxr collision API.

    Marked ``purpose=guide`` so Hydra renders nothing for it: PhysX still builds
    the collider (that is IsaacLab's own convention for collision geometry), but
    without it the wall facets show up as a cage of white boxes around the cup
    and the bowl, hiding the vessel and the water inside it from the cameras the
    agent - and the human grading the video - have to read.

    ORDER MATTERS, and so does which axis is which. The ops run translate ->
    yaw about +z -> tilt about the LOCAL +y (the tangential direction of a facet
    at azimuth ``yaw``) -> scale, so ``size`` is read in the facet's own frame:
    ``(radial thickness, tangential length, height)``. ``tilt`` leans that frame
    onto a cone of revolution, which is how the cup's tapered bore is built.
    """
    cube = UsdGeom.Cube.Define(stage, f"{parent}/{name}")
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*center))
    rot = Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw))
    if tilt:
        # ``Gf.Rotation.__mul__`` composes the RIGHT operand first, so ``Ry * Rz``
        # is the matrix product Rz(a) * Ry(tilt): yaw, then a lean about the yawed
        # (tangential) y. Written the other way round every plate leans in the same
        # world direction instead of onto its own facet.
        rot = Gf.Rotation(Gf.Vec3d(0, 1, 0), math.degrees(tilt)) * rot
    xf.AddOrientOp().Set(Gf.Quatf(rot.GetQuat()))
    xf.AddScaleOp().Set(Gf.Vec3d(*size))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _rigid_body(
    root: Usd.Prim,
    mass: float,
    *,
    linear_damping: float | None = None,
    angular_damping: float | None = None,
) -> None:
    """Mark the root dynamic with a sane demo mass (grams-scale objects).

    ``angular_damping`` is the only rolling resistance USD Physics offers: PhysX
    has no rolling-friction coefficient on a material, and a 5 mm sphere with no
    angular damping rolls until something solid stops it. The water parcels set
    both (see ``make_ball``); the cup and the bowl leave them alone, because a
    damped vessel would lag its servo setpoint.
    """
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass_api = UsdPhysics.MassAPI.Apply(root)
    mass_api.CreateMassAttr().Set(mass)
    # ``physics:linearDamping`` / ``physics:angularDamping`` are part of USD
    # Physics' rigid-body schema, but this pxr build ships no accessor for them
    # (``UsdPhysics.RigidBodyAPI`` has no ``Create*DampingAttr``), so they are
    # authored by name. PhysX reads them off the prim either way.
    for name, value in (
        ("physics:linearDamping", linear_damping),
        ("physics:angularDamping", angular_damping),
    ):
        if value is not None:
            root.CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(float(value))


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
    further out of the jaws. Keep the INSIDE of the cup near 0.02 and the parcels
    begin to OOZE a few degrees past horizontal, slowly enough to land under the
    mouth instead of jetting past the bowl.

    The two sides are not the same fact and must not be made the same number: the
    cup's liner is 0.02 so the water leaves, the bowl is 0.8 so it stays, and the
    parcel is 0.35 because of what it averages against the TABLE - see
    ``make_ball``. Raising the parcel to the bowl's 0.8 would put 0.4 on the
    cup's inner wall and turn the pour back into an angle problem.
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
    bore_floor_z: float,
    bore_r_floor: float,
    flare_r: float | None = None,
    flare_h: float = 0.012,
) -> list[tuple[float, float]]:
    """Cup cross-section, traversed outside-bottom -> up the outside -> rim -> down the inside.

    ``flare_r`` turns the top ``flare_h`` into a collar wider than the barrel - the
    lip of a beaker. Its job is not looks: it is the only thing that bounds where the
    finger pads can reach (see ``make_cup``).

    The inside is a straight cone from ``(bore_r_floor, bore_floor_z)`` up to the
    rim - not a bore of one diameter. That cone is the whole pour mechanism: see
    ``_collider_cone``.
    """
    r_in = r_out - wall
    profile = [(0.0, foot), (r_out, foot)]  # under-floor centre, outer base edge
    if flare_r is None:
        profile += [(r_out, h)]  # up the outer wall
    else:
        profile += [
            (r_out, h - flare_h),  # up the barrel to the shoulder
            (flare_r, h - flare_h),  # out over the collar underside
            (flare_r, h),  # up the collar's outside
        ]
    profile += [
        (r_in, h),  # in over the rim
        (bore_r_floor, bore_floor_z),  # down the tapered bore
        (0.0, bore_floor_z),  # bore floor centre
    ]
    return profile


def _bowl_curve(
    r_floor: float, r_rim: float, z_floor: float, z_rim: float, bands: int
) -> list[tuple[float, float]]:
    """The bowl's cavity as ``(r, z)`` points, bottom -> rim.

    ``r(t) = r_floor + (r_rim - r_floor) * sin(pi*t/2)`` with ``t`` linear in z:
    steepest at the floor, vertical at the rim. That is what makes a bowl a
    receiver and a walled plate not one - a parcel landing anywhere on this
    surface has exactly one direction downhill, and it is toward the axis.
    """
    return [
        (
            r_floor + (r_rim - r_floor) * math.sin(0.5 * math.pi * i / bands),
            z_floor + (z_rim - z_floor) * i / bands,
        )
        for i in range(bands + 1)
    ]


def _profile_bowl(
    r_out: float,
    depth: float,
    wall: float,
    r_base: float,
    floor: float,
    rim_drop: float,
    bands: int,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Bowl cross-section: outside-bottom -> up the outside -> lip -> down the inside.

    Returns BOTH the lathe profile and the cavity polyline, and the two are built
    from the same numbers on purpose: the visual surface and the collision surface
    of this bowl are one fact, so they cannot drift apart. The outside is the same
    funnel curve offset by ``wall``, flaring from ``r_base`` to ``r_out``, and the
    lip between them is a short ramp that slopes INWARD (``rim_drop``) - a parcel
    that lands on it rolls into the cavity, while a flat annular rim is a 4 mm
    balance beam over a 150 mm drop.
    """
    r_rim_in = r_out - wall
    z_rim_in = depth - rim_drop
    cavity = _bowl_curve(r_base - wall, r_rim_in, floor, z_rim_in, bands)
    outside = [
        (r_base + (r_out - r_base) * math.sin(0.5 * math.pi * i / bands), depth * i / bands)
        for i in range(bands + 1)
    ]
    # (0, 0) closes the base disc; the last cavity point is reached by the lip
    # ramp, and (0, floor) closes the cavity floor.
    profile = [(0.0, 0.0), *outside, *reversed(cavity), (0.0, floor)]
    return profile, cavity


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
    inner liner is authored: a second, thinner ring of guide boxes INSIDE the
    structural wall (same rigid body, so PhysX never self-collides them) whose
    only job is to present a slippery face to the water.

    ``wall`` is the RADIAL thickness and ``2.2*pi*r/n`` the tangential length. For
    the whole life of this file those two were passed the other way round, which
    put ``2.2*pi*r/n`` - 11 mm on the cup, 36 mm on the bowl - on the radial axis:
    the cup's bore measured 32.8 mm instead of 38 mm, its collision shell reached
    r=26.9 mm instead of 25.0, and the 45 mm floor slab had corners 6.9 mm outside
    the barrel. The jaws then closed to a 45-46 mm gap on a shell they were 4 mm
    inside of, which is where the reported grip instability came from.
    """
    h = z_hi - z_lo
    facet_l = 2.2 * math.pi * r_mid / n_facets  # a touch over one segment
    for k in range(n_facets):
        a = 2.0 * math.pi * (k + 0.5) / n_facets
        _add_box_collider(
            stage,
            parent,
            f"{prefix}_wall_{k}",
            (r_mid * math.cos(a), r_mid * math.sin(a), (z_lo + z_hi) / 2.0),
            (wall, facet_l, h),
            yaw=a,
        )
        if material is not None:
            _bind(stage.GetPrimAtPath(f"{parent}/{prefix}_wall_{k}"), material)
    if add_floor:
        # Inscribed square, not ``2.1 * r_bot``: that side carves corners at
        # 1.48 * r_bot, i.e. 6.9 mm of collider outside a 50 mm barrel.
        side = 1.35 * r_bot
        _add_box_collider(
            stage,
            parent,
            f"{prefix}_floor",
            (0.0, 0.0, z_lo - 0.004),
            (side, side, 0.010),
        )
        if material is not None:
            _bind(stage.GetPrimAtPath(f"{parent}/{prefix}_floor"), material)


def _collider_shell(
    stage: Usd.Stage,
    parent: str,
    inner: list[tuple[float, float]],
    thickness: float,
    prefix: str,
    *,
    n_facets: int = 24,
    material: UsdShade.Material | None = None,
    trim: float = 0.0,
    floor_side: float | None = None,
    floor_center_z: float = 0.0,
    floor_thickness: float = 0.010,
) -> None:
    """One band of wall plates per segment of a lathe profile, plus a floor slab.

    ``inner`` is the surface the parcels touch, bottom -> top, as ``(r, z)``
    points. Every segment gets its own ring of boxes, leaned by that segment's own
    lean and pushed half a thickness out along its normal, so the INNER faces lie
    exactly on the polyline through ``inner``. One segment is a cone (the cup's
    bore), several make a curve (the bowl's funnel) - the parcels see the shape
    either way, which is the whole reason this exists instead of a vertical ring.

    ``trim`` shortens each plate; the cup passes 2 mm so its liner does not
    overshoot the rim. Adjacent bands share their profile point, so leave it at 0
    for a multi-band shell: a shortened plate would leave a notch at every seam,
    and a notch is exactly where a 5 mm parcel parks itself for good.
    """
    for band, ((r0, z0), (r1, z1)) in enumerate(itertools.pairwise(inner)):
        dz = z1 - z0
        dr = r1 - r0
        alpha = math.atan2(dr, dz)
        t_len = math.hypot(dz, dr) - trim
        r_mid = 0.5 * (r0 + r1)
        z_mid = 0.5 * (z0 + z1)
        # Plate centre = the segment's midpoint plus half a thickness along its
        # OUTWARD normal (cos a, -sin a). Offsetting radially by t/(2 cos a)
        # instead - what this did while only the cup's single cone used it - puts
        # the inner face on the same plane but slides the band t*tan(a)/2 ALONG
        # the profile, which walks a steep band past its own segment: 1 mm on the
        # cup's 34 deg liner, 6 mm of phantom lip on the bowl's 58 deg flare, and
        # a notch at every seam of a multi-band shell.
        r_c = r_mid + 0.5 * thickness * math.cos(alpha)
        z_c = z_mid - 0.5 * thickness * math.sin(alpha)
        for k in range(n_facets):
            a = 2.0 * math.pi * (k + 0.5) / n_facets
            _add_box_collider(
                stage,
                parent,
                f"{prefix}_wall_{band}_{k}",
                (r_c * math.cos(a), r_c * math.sin(a), z_c),
                (thickness, 2.2 * math.pi * r_mid / n_facets, t_len),
                yaw=a,
                tilt=alpha,
            )
            if material is not None:
                _bind(stage.GetPrimAtPath(f"{parent}/{prefix}_wall_{band}_{k}"), material)
    if floor_side is not None:
        _add_box_collider(
            stage,
            parent,
            f"{prefix}_floor",
            (0.0, 0.0, floor_center_z),
            (floor_side, floor_side, floor_thickness),
        )
        if material is not None:
            _bind(stage.GetPrimAtPath(f"{parent}/{prefix}_floor"), material)


def _collider_cone(
    stage: Usd.Stage,
    parent: str,
    r_lo: float,
    z_lo: float,
    r_hi: float,
    z_hi: float,
    thickness: float,
    prefix: str,
    n_facets: int = 24,
    material: UsdShade.Material | None = None,
    add_floor: bool = True,
) -> None:
    """A tapered (cone of revolution) shell: wall plates leaned onto the cone.

    ``r_lo``/``r_hi`` are the surfaces the water touches at ``z_lo``/``z_hi``, so
    the plates are pushed OUT by half their thickness and leaned by the cone's
    own half-angle - the face the parcels see is then exactly the cone through
    those two circles.

    Why a cone and not a cylinder: a parcel in a straight bore can only leave once
    the mouth is turned past horizontal (~90 deg), and this wrist cannot get there
    (j5/j6 pin at 0.6-0.9 rad). A wall leaning away from the axis turns the climb
    into a descent - the rim becomes the LOWEST point of the cavity once
    ``tilt > 90 deg - alpha`` - and ``make_cup`` picks alpha against the tilt this
    arm was measured to reach, so the numbers live there rather than here.
    """
    _collider_shell(
        stage,
        parent,
        [(r_lo, z_lo), (r_hi, z_hi)],
        thickness,
        prefix,
        n_facets=n_facets,
        material=material,
        trim=0.002,  # trim the rim overshoot
        floor_side=1.35 * r_lo if add_floor else None,
        floor_center_z=z_lo - 0.004,
    )


def make_cup(
    path: Path,
    *,
    r_out: float = 0.025,
    h: float = 0.125,
    wall: float = 0.005,
    flare_r: float | None = None,
    flare_h: float = 0.012,
    bore_floor_z: float = 0.104,
    bore_r_floor: float = 0.005,
    liner_gap: float = 0.001,
    liner_thickness: float = 0.004,
    n_theta: int = 36,
    color: Gf.Vec3f = Gf.Vec3f(0.90, 0.92, 0.95),
    mass: float = 0.095,
    liner_friction: float = 0.02,
    grip_friction: float = 0.5,
) -> None:
    """Write a 50 mm x 125 mm tumbler whose bore is a CONE, not a cylinder.

    THE BORE IS THE POUR (2026-12-01, run 10 measured it). A rigid parcel cannot
    leave a straight bore until the rim's lowest point drops below the floor it
    rests on, i.e. the mouth has to be turned past horizontal: ~90 deg, and no wrist
    posture this arm owns gets there - the pour stance pins j5 at its +2.897 stop
    with the cup at 0.25-0.65 rad, and run 10's free-stance sweep topped out near
    0.9 rad. Every run so far therefore lifted, carried and tilted the cup with the
    water still sitting in the bottom of a 121 mm well, and scored 0.

    A cone fixes it at the source. A parcel leaves when the rim's lowest point drops
    below the point it rests on, and for a wall leaning away from the axis by
    ``alpha`` that is ``tilt > 90 deg - alpha`` - a pure shape property, independent
    of how full the cup is, how big the parcels are and how tall the cup is. The bore
    here runs from r=5 mm at z=104 mm to r=19 mm at the 125 mm rim (depth 21 mm,
    alpha = 33.7 deg), so the pour starts at 56.3 deg.

    WHY 56.3 AND NOT 67 (the first bore was a 23 deg cone, and run 10 poured
    nothing). Run 10 tilted a loaded cup from a dozen postures and the pitch readback
    saturated at -0.46 rad every time - a cup tilt of 64.5 deg, the most this wrist
    gives with a 95 g cup in the pads. 67 deg sat 2.5 deg outside that, which is the
    entire zero on the score board. `probe_tilt.py` measures what the bore actually
    does, holding the cup rigidly at a commanded tilt (weight cancelled by an
    external force, so the fixture is really static) and counting the parcels left
    inside; 13 parcels, 150 steps per angle:

        cup tilt   20   30   35   40   45   50   55   60   70   85  (deg)
        poured      0    1    3    6    6    9   11   13   13   13  (of 13)

    Empty by 60 deg, i.e. 4.5 deg inside the measured 64.5 deg cap, and it starts
    shedding at 30 - the "90 deg - alpha" rule is the static criterion for a parcel
    at the bore's floor edge, and a parcel rolling down the cone carries enough to
    clear the last few millimetres of lip. The margin is the point: run 10 scored 0
    at 64.5 deg with the old bore, and the same reach now empties the cup.

    WHY NOT LOAD A REAL POURING VESSEL INSTEAD (checked 2026-12-01 against the open
    sets, because that was the obvious move). Every vessel in them needs a tilt this
    arm cannot produce: the same criterion applied to their published dimensions
    gives 70-89 deg, because a vessel a human pours from gets *inverted* on the way
    out and its wall is nearly vertical.

        asset                        size             alpha      pour at
        YCB 025_mug (real scan)      80 x  82 mm       3.3 deg    86.7 deg
        G1 pouring glass             70 x  80 mm       2.5 deg    87.5 deg
        BEHAVIOR jug-hjjeeh         180 x 250 mm       1.2 deg    88.8 deg
        YCB 024_bowl                159 x  53 mm      19.3 deg    70.7 deg
        this cup, run 10 bore        50 x 125 mm      23.0 deg    67.0 deg
        this cup, now                50 x 125 mm      33.7 deg    56.3 deg

    So dropping in the YCB mug would not have poured either - it is 20 deg WORSE than
    run 10's cup - and it does not fit: 80 mm across is the entire jaw span with 0 mm
    of clearance per side, and 82 mm tall under a 2/3-up grip puts the rim inside the
    pad band. The pour has to be bought with the bore, because the exterior is what
    the gripper dictates: the pad band spans 8.8 mm below to 44.9 mm above the
    reported z, so the rim must sit more than a pad above the grip, and a 56 mm
    barrel was already measured failing (run 15: pads arrived on the wall at an 11 mm
    y error and walked the cup off the table).

    Raising the bore floor instead of shortening the cup keeps every exterior
    measurement the grasp was tuned against, and it puts the water 6 mm under the rim
    where the cameras can SEE it: run 10's agent spent 600 steps convinced the cup
    was empty because the parcels were 100 mm down an opaque tube.

    Deep enough to carry, shallow enough to pour: the 13-parcel stack (``WaterSpec``)
    tops out 6.6 mm under the rim, ~1.3 parcel diameters of freeboard, so the
    0.19-0.49 rad wobble the lift puts on the cup does not shed parcels, while a
    56.3 deg tilt does.

    WHY THE BARREL IS 50 mm (run 15 measured the whole failure). The pads separate
    along the wrist's own x, so with the jaw line set to yaw 1.57 (the pour-safe
    line) that separation is along WORLD y, and the arm's y never settles where it
    is told: a plain descent from 0.28 to the floor dragged the readback 11 mm in y
    on its own, and the servo's centroid was another 5 mm off. A 58 mm barrel inside
    an 80 mm span leaves 11 mm per side - less than the error - so a pad arrived ON
    the wall, the descent "stalled" there and every further millimetre walked the cup
    across the table until it fell off it. 50 mm leaves 15 mm.

    WHY NOT A FLARED COLLAR (run 15): a lip wider than the barrel is a second,
    tighter obstacle placed exactly at the height the pads end up at.

    TWO surfaces, deliberately opposite. The water side is a thin liner CONE just
    inside the bore (face 1 mm inside the visual wall) carrying a near-frictionless
    material; the grip side stays at PhysX's stock 0.5 - authored explicitly so the
    number is visible - because RAISING it broke the grasp: at 1.0 the pads stopped
    sliding down the barrel into the settled pinch they reach at 0.5, the lift ran
    on a shallow ~43 mm grip and the cup walked out at the FIRST 0.2 rad tilt stage
    (run 12), instead of holding to 1.85 as it did in run 11.

    MASS stays 95 g even though the base is solid: the grip dynamics above were
    tuned against that number, and a heavier cup slides out of a 0.5-friction pinch
    sooner. This is a sim asset standing in for a thin-walled cup.
    """
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/cup").GetPrim()
    stage.SetDefaultPrim(root)
    pts, tris = _lathe(
        _profile_cup(
            r_out,
            h,
            wall,
            foot=0.002,
            bore_floor_z=bore_floor_z,
            bore_r_floor=bore_r_floor,
            flare_r=flare_r,
            flare_h=flare_h,
        ),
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
    # The water-facing bore: a cone from the floor circle up to a face `liner_gap`
    # inside the visual wall, so the parcels slide on a smooth lean instead of
    # sitting in a well they cannot climb out of.
    _collider_cone(
        stage,
        "/cup",
        bore_r_floor,
        bore_floor_z,
        r_out - wall - liner_gap,
        h,
        liner_thickness,
        "lin",
        material=liner,
    )
    _rigid_body(root, mass)
    stage.GetRootLayer().Save()


def make_bowl(
    path: Path,
    *,
    r_out: float = 0.090,
    depth: float = 0.066,
    wall: float = 0.004,
    r_base: float = 0.034,
    floor: float = 0.009,
    rim_drop: float = 0.0025,
    bands: int = 5,
    n_theta: int = 56,
    n_facets: int = 24,
    color: Gf.Vec3f = Gf.Vec3f(0.15, 0.45, 0.85),
    mass: float = 0.70,
    friction: float = 0.8,
    restitution: float = 0.0,
) -> None:
    """Write the receiving bowl as a FUNNEL, not as a walled plate.

    It must be a *dynamic rigid body*, not a static collider: the runner places it
    in a stock scene slot typed ``RigidObjectCfg``, and IsaacLab then demands
    exactly one RigidBodyAPI under that prim ("Expected exactly one RigidBodyAPI
    prim under '.../Cube_3', found 0").

    WHY IT IS NOT THE OLD ONE (run 12, 2026-12-02). The first bowl was a cylinder:
    150 mm across, a 32 mm VERTICAL wall, a flat 4 mm rim, and a floor collider
    that hung 9 mm below the visual base, so the body settled with the bowl's base
    9 mm off the table. Three ways out, and the video shows all three: a parcel
    arriving low rolled UNDER the rim and was gone; one landing on the 4 mm rim
    ledge was balanced on it and most fell outward; the ones that made it in
    bounced off a vertical wall inside a 30 mm well that gives nothing back.

    A funnel has one property a wall does not: its inner surface only ever descends
    toward the axis (``_bowl_curve``). A parcel landing anywhere on the wall - or
    on the lip, now a 4 mm ramp sloping INWARD instead of a flat annulus - has one
    way to go, and depth does the rest: 54.5 mm of cavity is 11 parcel diameters.

    It is 180 mm across (not 150) because the parcels' landing spread scales with
    the pour height: run 13 put them 87-109 mm off centre, and a 75 mm rim was
    simply not in that distribution. 90 mm still clears the cup - the rim starts at
    0.630 against the cup's outer wall at 0.565, 65 mm of bare table between - and
    the derived search window still fits inside the workspace (0.845 < 0.85).

    The base is the local ORIGIN, no 2 mm foot offset like the cup's, because the
    floor slab is authored to end exactly on the base plane: the bowl then rests ON
    the table and nothing can roll beneath it.

    The cavity is authored once and handed to BOTH the lathe and
    ``_collider_shell``, so the parcels touch the surface the cameras see. The
    floor slab is sized off the cavity's floor circle - the ``1.35 * r_bot`` rule
    the cup uses leaves crescent gaps on a floor this wide, and a 5 mm parcel falls
    straight through them.

    Mass is a 180 mm ceramic bowl's (~0.7 kg): the pour arrives at ~2 m/s and a
    lighter receiver skates. Friction is deliberately HIGH on this side, the exact
    mirror of the cup's near-frictionless liner - the cup must let the water out,
    the bowl must stop it. PhysX averages the two sides, so 0.8 against the
    parcel's 0.45 is the ~0.6 that ends a slide in a couple of centimetres.

    The cavity's floor circle is 2 * (r_base - wall) = 60 mm, so the floor slab
    below is 2.2 * 30 = 66 mm: still one continuous plate under everything a
    parcel can rest on.
    """
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/bowl").GetPrim()
    stage.SetDefaultPrim(root)
    profile, cavity = _profile_bowl(r_out, depth, wall, r_base, floor, rim_drop, bands)
    pts, tris = _lathe(profile, n_theta)
    _add_mesh(stage, "/bowl", "body", pts, tris, color)
    mat = _define_material(stage, "/bowl/physmat", friction=friction, restitution=restitution)
    _collider_shell(
        stage,
        "/bowl",
        # The lip ramp is part of the shell: without it the collider stops one
        # ring below the visual rim and a parcel that lands on the lip falls
        # between the two, i.e. inside the wall.
        [*cavity, (r_out, depth)],
        wall,
        "hit",
        n_facets=n_facets,
        material=mat,
        floor_side=2.2 * cavity[0][0],
        floor_center_z=0.5 * floor,
        floor_thickness=floor,
    )
    _rigid_body(root, mass)
    stage.GetRootLayer().Save()


def make_ball(
    path: Path,
    *,
    radius: float = 0.0025,
    color: Gf.Vec3f = Gf.Vec3f(0.20, 0.55, 0.95),
    mass: float = 0.0005,
    friction: float = 0.35,
    restitution: float = 0.0,
    linear_damping: float = 0.3,
    angular_damping: float = 1.2,
) -> None:
    """Write one sphere USD used as a water parcel (spawned N times).

    5 mm across, not 10: the prompt has always called these "5 mm blue balls" while
    the asset was twice that, and a 10 mm parcel is too big for the cup's tapered
    bore - two of them stack to 20 mm and the bore is 33 mm deep, so the pour angle
    would have to grow to keep them from sitting at the lip during the lift.

    The rigid body and the collider live on SEPARATE prims, exactly as in the
    cup and the bowl. USD Physics does not allow ``PhysicsCollisionAPI`` on the
    same prim as ``PhysicsRigidBodyAPI``, and PhysX does not complain - it just
    builds a colliderless point mass, so every parcel fell straight through the
    cup, the table and the world (the end-of-episode census read
    ``root_pos_z = -28875 m`` for all 24 of them). A cup holding nothing can
    never pour, which is why four runs of tilt physics looked like a geometry
    problem instead of this one-line authoring bug.

    The contact numbers are set so a parcel STOPS WHERE IT LANDS. They were not,
    and run 13 (2026-12-02) paid for it: friction 0.1 / restitution 0.02 / no
    damping is a nearly frictionless ball with a 2% bounce, so the 13 parcels left
    the mouth, landed inside the bowl's footprint, and kept rolling - the final
    spread spanned 223 x 583 mm and two of them ended 30 cm away. The landing
    points were fine; the roll after landing was not. Now:

    * ``friction 0.35`` - PhysX averages the two sides, so against the table's 0.5
      it is ~0.43 and against the bowl's 0.8 ~0.58: enough to bite on first
      contact. It is deliberately not higher, because the cup's inner liner is
      0.02 (the water has to leave) and every point of parcel friction costs pour
      angle: 0.35 already averages 0.19 against that liner, i.e. a 10.7 deg slide
      threshold on a 36 deg cone wall - still nothing, but 0.45 would be 0.24;
    * ``restitution 0.0`` - a water parcel does not bounce;
    * ``angular_damping 1.2`` / ``linear_damping 0.3`` - USD Physics has no rolling
      friction, and a sphere with clearance under it does not care how much
      sliding friction it has: it rolls. Damping is what actually ends the roll
      (the ball's angular speed decays to ~30% in a second). The bowl is still
      allowed to be sloped - the parcels are meant to roll INTO it - but they no
      longer cross the table afterwards.

    Note the cup's inner liner stays at friction 0.02: the water has to leave.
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
    _rigid_body(
        root,
        mass,
        linear_damping=linear_damping,
        angular_damping=angular_damping,
    )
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
