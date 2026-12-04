The r1's arms were mounted 45 degrees off in simulation: the vendor xacro has
`l_diff = r_diff = 0.785`, the URDF the USD was converted from has it baked out.
Replaying a recorded episode therefore missed the block by 535 mm; with the
mount yaw restored the same joints close to 24 mm (`scripts/replay_episode_r1.py`).
Fixed in both the visual xform (`base.usda`) and the fixed joint's local rotation
(`physics.usda`), pinned by `tests/test_r1_asset.py`, documented in
`PROVENANCE.md`.
