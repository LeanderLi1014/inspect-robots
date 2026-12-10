"""The table the demonstrations were recorded on, described once.

Most numbers here are **measured from the recordings**, not copied from the
reference implementation (whose ``SceneParams`` put the table at 0.80 m and a
45 mm cube on it). Two measurements produce them:

* the recorded joint angles put the jaw at the grasp at
  ``(0.587, -0.184, 0.877)`` - median over 40 episodes, 14 mm spread in z - so
  the table is 0.867 and the block starts there;
* the block sits *beside* the cardboard, not on it: the chest view leaves a
  66 px gap between the card's right edge and the block (~0.11 m at 0.57 m
  depth), i.e. the task is to flip it *onto* the card from off it.

The card is 148 x 105 mm (A6), measured against the 20 mm block in the same
view; the reference's 300 x 210 mm is a sheet 4x the area the recordings show.

The camera script and the grasp probe both build their scenes from this module
so the block is never in one place in a picture and another place under the
gripper. Nothing imports Isaac at module scope: the spawn helpers import
``sim_utils`` inside the call, the same way :func:`..r1.articulation_cfg` does.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: Edge of the real block, in metres. The demos' reference scene used 0.045 and
#: the recorded video measures ~0.085; the physical object on the real table is
#: 20 mm, and that is the one this project has to pick up.
BLOCK_EDGE = 0.020

#: Mass of the 20 mm block, in kilograms. A 20 mm printed cube of ~1.5 g/cm^3.
BLOCK_MASS = 0.012


@dataclass(frozen=True)
class Workspace:
    """Where everything sits, in metres, in the robot's base frame.

    World axes are the robot's: +X straight ahead, +Y to its left, +Z up. The
    robot's ``base_link`` is at the origin, so the table numbers below are also
    the distances from the robot's waist to the table's edge.
    """

    table_top_z: float = 0.867
    table_size: tuple[float, float] = (0.90, 0.80)
    table_center_xy: tuple[float, float] = (0.68, 0.00)
    #: A6, long side across the robot: 100 px wide by 57 px deep in the chest view.
    paper_size: tuple[float, float] = (0.105, 0.148)
    paper_xy: tuple[float, float] = (0.610, 0.010)
    #: The block is not on the card - it starts ~0.12 m to the robot's right of
    #: it (the recorded chest view leaves a ~0.11 m gap). The earlier -0.184
    #: put it 0.195 m away, which contradicted both the video and the model's
    #: own visual estimate; the jaw's recorded grasp y is not the block centre.
    block_xy: tuple[float, float] = (0.587, -0.110)

    def block_rest_z(self, edge: float = BLOCK_EDGE) -> float:
        """Centre height of a block resting on the cardboard-less table top."""
        return self.table_top_z + edge / 2.0


def spawn_room(sim_utils: Any, ws: Workspace, prim_root: str = "/World") -> None:
    """Table (top + base), brown card, and a floor. All kinematic.

    The card is brown cardboard rather than white paper: the dataset's chest
    view shows it plainly, and it is what the block gets flipped onto. Its
    3 mm thickness is part of the geometry, so the block's resting height on
    the card would be 3 mm higher than on the bare table.
    """

    def box(
        prim: str,
        size: tuple[float, float, float],
        pos: tuple[float, float, float],
        color: tuple[float, float, float],
    ) -> None:
        cfg = sim_utils.CuboidCfg(
            size=size,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=True, disable_gravity=True
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=10.0),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, restitution=0.0
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
        )
        cfg.func(f"{prim_root}/{prim}", cfg, translation=pos)

    box(
        "table_top",
        (ws.table_size[0], ws.table_size[1], 0.04),
        (ws.table_center_xy[0], ws.table_center_xy[1], ws.table_top_z - 0.02),
        (0.02, 0.02, 0.02),
    )
    box(
        "table_base",
        (0.70, 0.60, ws.table_top_z - 0.04),
        (ws.table_center_xy[0], ws.table_center_xy[1], (ws.table_top_z - 0.04) / 2),
        (0.05, 0.05, 0.05),
    )
    box(
        "paper",
        (ws.paper_size[0], ws.paper_size[1], 0.003),
        (ws.paper_xy[0], ws.paper_xy[1], ws.table_top_z + 0.0015),
        (0.42, 0.30, 0.18),
    )
    box("ground", (4.0, 4.0, 0.02), (0.0, 0.0, -0.01), (0.18, 0.18, 0.18))


def spawn_block(
    sim_utils: Any,
    ws: Workspace,
    edge: float = BLOCK_EDGE,
    mass: float = BLOCK_MASS,
    prim: str = "/World/block",
    xy: tuple[float, float] | None = None,
) -> Any:
    """The white block, as a free rigid body. Returns the config to hand to a spawner.

    Friction is 1.0 both ways and restitution is 0, matching the recordings; the
    block is small enough (12 g) that a low-friction table would let the jaw push
    it around instead of gripping it.
    """
    from isaaclab.assets import RigidObjectCfg

    x, y = xy if xy is not None else ws.block_xy
    return RigidObjectCfg(
        prim_path=prim,
        spawn=sim_utils.CuboidCfg(
            size=(edge, edge, edge),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, max_depenetration_velocity=1.0
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0, restitution=0.0
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.95, 0.95)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, ws.table_top_z + edge / 2.0)),
    )


def spawn_lights(
    sim_utils: Any, prim_root: str = "/World", dome: float = 90.0, sun: float = 300.0
) -> None:
    """Dome + distant light. Defaults are the reference scene's 90/300.

    The recordings are dark (black cloth table); anything much brighter blows
    the white block out to flat white. Renderers that need to fight speckle
    raise both and say so at the call site rather than changing the default.
    """
    dome_cfg = sim_utils.DomeLightCfg(intensity=dome, color=(1.0, 1.0, 1.0))
    dome_cfg.func(f"{prim_root}/Light/dome", dome_cfg)
    sun_cfg = sim_utils.DistantLightCfg(intensity=sun, angle=0.53)
    sun_cfg.func(f"{prim_root}/Light/distant", sun_cfg)
