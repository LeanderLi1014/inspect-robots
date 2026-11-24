"""Build a graspable mug USD from the open-source MuJoCo mug asset.

Source (Apache-2.0, ships with Isaac Sim's mujoco_warp test data):
    exts/isaacsim.pip.newton/pip_prebundle/mujoco_warp/test_data/mug/
        mug.obj  (visual mesh, centimetres)  + mug.png (texture) + mug.xml

Why collision proxies
---------------------
The mug mesh is concave (cup cavity + handle loop); PhysX dynamic rigid bodies
need convex collision. We keep the FULL textured mesh for rendering but collide
two convex proxies: a cylinder matching the cup body, plus a box matching the
handle's outer vertical bar so the Franka jaws can pinch the HANDLE (the body is
wider than the 80 mm jaw span, so the handle is the graspable affordance). Both
proxies are rigid children of /mug, so lifting the handle lifts the whole mug.
This mirrors how red_block.usd sets up its rigid body (RigidBodyAPI + MassAPI +
CollisionAPI + a bound PhysicsMaterial). Gravity is enabled by the scene's
RigidBodyPropertiesCfg (disable_gravity=False); mass is a realistic ceramic mug.

Scale
-----
GRASP_SCALE=1.0 keeps the mug at its real size (~89 mm body, ~72 mm tall). The
body is too wide to grasp directly, which is the point: the run grasps the
handle. The mesh is rotated from the OBJ's y-up to Isaac's z-up, in metres.

Run:
    /media/li/1/isaac6_env/bin/python scripts/make_mug_asset.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

MUG_DIR = Path(
    "/media/li/1/isaac-sim-standalone-6.0.1-linux-x86_64/exts/isaacsim.pip.newton/"
    "pip_prebundle/mujoco_warp/test_data/mug"
)
OUT_DIR = Path("/home/li/isaac_assets/Assets/Isaac/6.0/Isaac/Props/Cups")
GRASP_SCALE = 1.0  # real-size mug (~89 mm body); the HANDLE is the grasp target
MASS_KG = 0.35  # realistic ceramic mug mass (gravity enabled by the scene)
CM_TO_M = 0.01


def load_obj(path: Path) -> tuple[np.ndarray, np.ndarray, list[int], list[int], list[int]]:
    """Parse vertices, texcoords and faces (v / vt indices) from an OBJ file."""
    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    counts: list[int] = []
    v_idx: list[int] = []
    vt_idx: list[int] = []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("vt "):
            uvs.append([float(x) for x in line.split()[1:3]])
        elif line.startswith("f "):
            tokens = line.split()[1:]
            counts.append(len(tokens))
            for tok in tokens:
                parts = tok.split("/")
                v_idx.append(int(parts[0]) - 1)
                vt_idx.append(int(parts[1]) - 1 if len(parts) > 1 and parts[1] else 0)
    return np.array(verts), np.array(uvs), counts, v_idx, vt_idx


def transform(verts: np.ndarray) -> np.ndarray:
    """OBJ y-up centimetres -> Isaac z-up metres, scaled to a graspable size."""
    s = CM_TO_M * GRASP_SCALE
    # +90 deg about x maps (x, y, z) -> (x, -z, y): obj height (y) becomes world z.
    out = np.column_stack([verts[:, 0] * s, -verts[:, 2] * s, verts[:, 1] * s])
    out[:, 2] -= out[:, 2].min()  # rest the base on z = 0
    return out


def build_usd(
    out_path: Path,
    points: np.ndarray,
    uvs: np.ndarray,
    counts: list[int],
    v_idx: list[int],
    vt_idx: list[int],
    body_radius: float,
    body_height: float,
    handle_center: tuple[float, float, float],
    handle_size: tuple[float, float, float],
) -> None:
    """Write the mug stage: rigid body + body/handle collision + textured mesh."""
    stage = Usd.Stage.CreateNew(str(out_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/mug")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(MASS_KG)

    # Collision proxy: a cylinder matching the cup body (invisible, guide purpose).
    collision = UsdGeom.Cylinder.Define(stage, "/mug/collision")
    collision.CreateRadiusAttr(body_radius)
    collision.CreateHeightAttr(body_height)
    collision.CreateAxisAttr("Z")
    UsdGeom.Xformable(collision).AddTranslateOp().Set(Gf.Vec3d(0, 0, body_height / 2))
    collision.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(collision.GetPrim())

    # Handle collision: a box on the outer vertical bar (the graspable affordance).
    # Unit cube scaled to the bar's bbox, centred on it; a rigid child of /mug.
    handle = UsdGeom.Cube.Define(stage, "/mug/handle_collision")
    handle.CreateSizeAttr(1.0)
    handle_xf = UsdGeom.Xformable(handle)
    handle_xf.AddTranslateOp().Set(Gf.Vec3d(*handle_center))
    handle_xf.AddScaleOp().Set(Gf.Vec3d(*handle_size))
    handle.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(handle.GetPrim())

    # Visual mesh: the full textured mug, a child of the rigid body so it follows.
    visual = UsdGeom.Mesh.Define(stage, "/mug/visual")
    visual.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    visual.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    visual.CreateFaceVertexIndicesAttr(Vt.IntArray(v_idx))
    st = UsdGeom.PrimvarsAPI(visual.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    st.Set(Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in uvs]))
    visual.GetPrim().CreateAttribute("primvars:st:indices", Sdf.ValueTypeNames.IntArray).Set(
        Vt.IntArray(vt_idx)
    )

    # Physics material (same friction as the cubes) bound to the collision.
    phys = UsdPhysics.MaterialAPI.Apply(
        UsdShade.Material.Define(stage, "/mug/PhysicsMaterial").GetPrim()
    )
    phys.CreateStaticFrictionAttr(0.8)
    phys.CreateDynamicFrictionAttr(1.0)
    phys.CreateRestitutionAttr(0.0)
    collision.GetPrim().CreateRelationship("material:binding:physics").SetTargets(
        [Sdf.Path("/mug/PhysicsMaterial")]
    )
    handle.GetPrim().CreateRelationship("material:binding:physics").SetTargets(
        [Sdf.Path("/mug/PhysicsMaterial")]
    )

    # Visual material: UsdPreviewSurface driven by the mug.png texture.
    material = UsdShade.Material.Define(stage, "/mug/Looks/mug_material")
    surface = UsdShade.Shader.Define(stage, "/mug/Looks/mug_material/Shader")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.4)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    texture = UsdShade.Shader.Define(stage, "/mug/Looks/mug_material/texture")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("mug.png"))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex_out = texture.CreateOutput("rgb", Sdf.ValueTypeNames.Color3f)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex_out)
    material.CreateSurfaceOutput().ConnectToSource(
        surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)

    stage.GetRootLayer().Save()


def main() -> None:
    """Generate the mug USD + texture next to the cube assets."""
    verts, uvs, counts, v_idx, vt_idx = load_obj(MUG_DIR / "mug.obj")
    points = transform(verts)
    # Body extent (exclude the handle, which sticks out in +x): use the z-derived
    # radius (symmetric about the axis) and the full height.
    body_radius = float(max(abs(points[:, 0].min()), points[:, 1].max()))
    body_height = float(points[:, 2].max())
    # Handle outer bar: the outermost +x protrusion (the graspable vertical bar).
    handle_tip = float(points[:, 0].max())
    bar = points[points[:, 0] > 0.8 * handle_tip]
    h_min, h_max = bar.min(axis=0), bar.max(axis=0)
    handle_center = tuple(float(v) for v in (h_min + h_max) / 2.0)
    handle_size = tuple(float(v) for v in (h_max - h_min))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "mug.usd"
    if out_path.exists():
        out_path.unlink()
    build_usd(
        out_path,
        points,
        uvs,
        counts,
        v_idx,
        vt_idx,
        body_radius,
        body_height,
        handle_center,
        handle_size,
    )
    shutil.copyfile(MUG_DIR / "mug.png", OUT_DIR / "mug.png")
    print(f"wrote {out_path}")
    diam_mm = 2 * body_radius * 1000
    height_mm = body_height * 1000
    print(f"body diameter ~ {diam_mm:.1f} mm, height ~ {height_mm:.1f} mm, mass {MASS_KG} kg")
    print(f"handle bar center {tuple(round(v, 4) for v in handle_center)} m")
    print(f"handle bar size {tuple(round(v, 4) for v in handle_size)} m (y = pinch thickness)")
    print(f"vertices {len(points)}, faces {len(counts)}")


if __name__ == "__main__":
    main()
