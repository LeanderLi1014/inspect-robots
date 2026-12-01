**Isaac Sim / Isaac Lab plugin:** `servo_grasp` now accepts an explicit
`grasp_pitch`, and both signs of a horizontal approach work: the pitch action bound
opened to `(-2.2, 2.2)`, so `grasp_pitch=-1.57` with `grasp_yaw=0` drives the hand
in along world `+x` from the arm side and `+1.57` along `-x` from the far side, in
both cases with the jaws separating along world y. The servo stages this as hover,
step aside, open-jaw rotation, then move in and descend; the governor tracks the
full held-object offset relative to wrist pitch and checks clearance only while the
wrist is rotating.
Legacy yaw-only targets and top-down grasps remain compatible. The general pour task
now uses the `-1.57` (arm-side) approach, which pours toward `-x`, so its bowl moved
in front of the cup and both props moved 8 cm further down the table; the aim is the
cup centroid itself (`SIDE_GRIP_OFFSET_X=-0.010`, cancelling the RGB-D centroid bias).
Real Isaac smoke verified closing at a 43-49 mm gap, HELD through the staged lift to
16 cm, and a 9 mm push, both through the probe's own stages and through the
`servo_grasp` tool the agent calls, not a complete pour.
