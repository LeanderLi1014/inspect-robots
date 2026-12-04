The scene the r1 picks its block up in now comes from the recordings instead of
the reference implementation: table 0.867 m (was 0.80), the block starts at
(0.587, -0.184) with a 20 mm edge, and the card it gets flipped onto is
148 x 105 mm (was 300 x 210) sitting beside the block rather than under it.
`Workspace` in `robots/workspace.py` is still the single source for the camera
script and the grasp probe; `tests/test_r1_robot.py` pins the three relations.
