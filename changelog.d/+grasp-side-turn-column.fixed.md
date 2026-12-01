**Grasping plugin:** the `servo_grasp` side grasp now reaches the pose it commands. The
staged horizontal burst turned the wrist to a horizontal pitch *in the column it had to
grasp in*, where the arm's inverse kinematics cannot fold: the turn stalled near one
radian and walked the reach out past the workspace boundary, so the hand closed on empty
air 90 mm from the cup. The rotation now happens 0.30 m aside, toward -y, and the arm
translates in afterwards. The side is fixed rather than taken from the arm's current y --
a 0.4 mm centroid noise flipped the detour to +y, where the arm stalls the same way with
0.38 rad of yaw wound up, and that side is not symmetric for this mount.

Alignment now lands on the commanded pose to within 0.03 mm in x and 0.16 deg of yaw, and
the grasp holds: a 48.8 mm gap at the close, the cup root lifted to 0.164 m, pushed 7 mm.
