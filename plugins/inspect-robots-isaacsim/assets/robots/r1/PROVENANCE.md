# r1 asset: a verbatim mirror, plus four documented patches

This directory is a **file-for-file copy** of

```
/media/li/1/lerobot_new/lerobot/lerobot0.5_hw/pi0_deploy/isaac/assets
```

taken 2026-12-03: 17 files, 7.6 MB. One entry the copy deliberately skips is
`r1_robot_description/meshes`, a symlink into the recording machine holding
130 MB of STL/DAE files (see Caveats). `MANIFEST.md5` lists every file with its
checksum as copied, so the copy can be verified without the original:

```bash
cd assets/robots/r1 && md5sum -c MANIFEST.md5
```

`pytest tests/test_r1_asset.py` runs the same check, plus one that fails if a
file appears that the manifest does not know about.

## Layout

| path | what it is |
| --- | --- |
| `usd/r1_sim/r1_sim.usda` | the articulation we spawn; payloads the four files below |
| `usd/r1_sim/payloads/base.usda` | prim hierarchy, xforms, joint frames |
| `usd/r1_sim/payloads/geometries.usd` | the meshes (7.5 MB, all of the weight) |
| `usd/r1_sim/payloads/instances.usda` | instanceable props |
| `usd/r1_sim/payloads/materials.usda` | materials |
| `usd/r1_sim/payloads/Physics/{physx,physics,mujoco}.usda` | the `Physics` variant set; `physx` is the default |
| `usd/config.yaml` | the URDF→USD conversion recipe that produced the above |
| `usd/.asset_hash` | converter's hash of the source asset |
| `r1_robot_description/urdf/r1_sim.urdf` | the URDF the USD was converted from |
| `r1_robot_description_latest/urdf/*` | the current description: xacro, `desk.urdf`, `initial_positions.yaml` |
| `r1_robot_description_latest/launch/*.py` | the camera and TF launches the dataset was recorded with |

`initial_positions.yaml` is the dataset's starting arm pose and `desk.urdf` the
table it stands at — both were guessed at from other sources before this copy
existed, so treat them as the reference from now on.

## The four deviations

**1. Jaw travel.** `usd/r1_sim/payloads/Physics/physics.usda` is patched. Vendor
`32404b5385fa4995d2baf76530511807` → local `af97570e3f9c9ffa38734a38b56c0ad8`:
each finger's joint limit goes from 20 mm to 50 mm. The limit is only headroom
now - the commanded travel is `r1.FINGER_TRAVEL = 20 mm`, which is the vendor's
own value. It was widened to 50 mm while the collision body was still the whole
43 mm pad, because at 20 mm of stroke those pads overlapped by 11.7 mm and the
jaw could not open; that diagnosis was wrong. The 43 mm box was the problem, not
the stroke (deviation 4), and with the measured 17.5 mm fingertip box the vendor
travel gives a 36.3 mm opening, inside the 30-40 mm the real jaw shows on the
bench. Reverting the limit to +-20 mm is safe and would drop this deviation
entirely (handoff.md section 68).

**2. Arm mount yaw.** Both arms hang off `waist_tilt_link` at a 45 degree yaw in
`r1_robot_description_latest/urdf/r1_robot_description.xacro`
(`l_diff = r_diff = 0.785`), but the URDF the USD was converted from
(`r1_robot_description/urdf/r1_sim.urdf`) has that angle baked out - `0 0 0` on
the left, `3.1416 0 0` on the right. With it missing the recorded joints put the
gripper 535 mm from the block they had just picked up; with it back the replay
closes to 24 mm (`scripts/replay_episode_r1.py`).

**3. Left jaw fingers.** The vendor ships the left jaw's two fingers as *fixed*
joints, both at the same origin (`xyz = 0 0 0.0895`), so the two 43 mm finger
meshes sat on top of each other: the left jaw rendered as a single finger and
could never open. The right jaw is the mirror-image part - same meshes, same
`axis = 1 0 0`, same origin - so the fix is to pin each left finger where the
right jaw's prismatic joint sits when fully open: `l_left_finger_joint` at
`-0.02`, `l_right_finger_joint` at `+0.02`, i.e. `+-FINGER_TRAVEL`. Both jaws
then present the same 39.0 mm gap between their fingertip boxes, measured from
`base.usda` at the pinned pose. An earlier revision pinned at `+-0.05` - the
vendor's full 50 mm stop - which left the left jaw 39 mm wider than the right
one and was visible in the chest view; the right jaw is the reference because it
is the one checked against the real gripper (a 30 mm cube goes in, a 40 mm one
does not).
The pose is frozen rather than driven because the left arm never moves in the
recordings and neither left finger joint is ever commanded; promoting them to
`PhysicsPrismaticJoint` with the right jaw's drive block is the follow-up if the
left jaw ever has to close (handoff.md sections 54 and 69).

The visual xform (`base.usda`) and the joint frame (`physics.usda`) both carry
it, as with the mount yaw, and `r1_sim.urdf` carries it too so a re-conversion
does not silently undo it.

**4. Fingertip-only finger collision (both jaws).** `base.usda` again, a
different prim. The pad mesh is 43 x 30 x 66.2 mm and, as a `convexHull`, it is
a rigid slab running the whole way back toward the palm. With the gripper
pitched 39 degrees - the orientation every demo uses - that slab lands on the
tabletop before the fingertips can get down beside a 20 mm block: the jaws
bottomed out ~40 mm high and the pads only grazed the block's top face, so the
grip closed on nothing (handoff.md section 57). The collision prim under
`r_left_finger_link` / `r_right_finger_link` (`left_finger_link_1`,
`right_finger_link_1`) is now an inline `Cube` over the fingertip 25 mm only -
local z 32.7..57.7 mm, and **x/y the measured fingertip section, 17.5 x 21.6 mm**
(x -16.985..+0.5, y -12.633..+9.0 in the left link's frame) - in place of the
`convexHull` reference into `geometries.usd`. The 43 x 30 mm footprint the box
first carried belongs to the pad *root* at z 0..8; reusing it at the tip put
24 mm of invisible wall inside each pad, so the jaws closed on the block through
a body that was not there while the real pads stayed in the air. That is the gap
visible in every wrist view, and the reason a "successful" grasp had nothing to
do with the pads (handoff.md section 67). Narrowing the box also removed what
had been limiting the jaw's opening, so `FINGER_TRAVEL` moved with it in the same
change - editing one without the other moves the opening away from the real
30-40 mm (handoff.md section 68). The visual prim beside it is untouched, so the
pads still render at full length and will visibly clip the tabletop whenever a
grasp is taken at block height. That clipping is the accepted cost of a change
that is a two-line revert; shortening the visual mesh as well is the cleaner
variant, deferred (handoff.md section 58). Both arms carry the box
(`l_left_finger_link` / `l_right_finger_link` as well as the right arm's two).
The left arm's contacts are never measured, but its pads have to be the same
width as the right one's for the two jaws to open to the same 39.0 mm: with the
vendor hull the left inner faces sit 24 mm further out, so pinning that jaw to
`+-0.02` (deviation 3) would drive the two hulls through each other. All four
cubes carry `purpose = "guide"` so the
renderer skips them; without it a collision prim at the default purpose is
drawn, and with no material bound it shows up as a dark grey block beside the
fingers in every wrist-view frame (handoff.md section 60). The vendor asset sets
its own collision geometry (`gripper_base_link_1`) to guide for the same reason.
Physics is unaffected - collision comes from `PhysicsCollisionAPI`, not from the
purpose.

| file | vendor | local |
| --- | --- | --- |
| `usd/r1_sim/payloads/base.usda` | `62dca419ca9444e9e0c276c401d5101f` | `8a135acc2dd8bbd5653b50c6adc11a51` |
| `usd/r1_sim/payloads/Physics/physics.usda` | `32404b5385fa4995d2baf76530511807` | `3fe993d959268ef0d0a8cbf0342fab90` |
| `r1_robot_description/urdf/r1_sim.urdf` | `0342ea37753cc87e6b8be72c7289b493` | `ec4e97183096ed0a1efc344c9e13eb03` |

`base.usda` appears in both deviation 3 and 4; one row covers both. All patches
are commented in place. Everything else is bit-identical, so
`diff -r assets/robots/r1 <vendor>/assets` reports exactly these three files.

## Caveats

- `r1_robot_description/meshes` is a **symlink** in the vendor tree, not a
  directory: it points at the recording machine's ROS workspace
  (`.../io_teleop_robot_descriptions/jack_r1_new/r1_robot_description/meshes`,
  130 MB of STLs plus `d405.dae`). It was not copied. A link stored in git is a
  dead absolute path on every other machine, and nothing at runtime reads it -
  the USD carries its geometry baked into
  `usd/r1_sim/payloads/geometries.usd`. The consequence is that the URDF cannot
  be re-converted from here: the USD is the only complete form of this robot,
  and the URDF is kept for joint names, limits and link frames.
- `usd/r1_sim/Textures/` is genuinely empty in the vendor tree as well.
- `usd/config.yaml` holds absolute paths from the authoring machine. Re-point
  `asset_path`, `usd_dir` and `ros_package_paths` before running
  `convert_urdf.py` from here.
- Neither directory survives git, so a fresh clone has neither `Textures/` nor
  `meshes/`. Nothing reads them.
