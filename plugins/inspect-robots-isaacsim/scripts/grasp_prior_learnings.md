# Franka red-cube grasp: prior learnings (physics-probe verified 2026-11-12/13)

Reference knowledge for the grasp procedure in eval_notes. Read the yaw rules
before issuing your first yaw command.

## YAW ALIGNMENT (full classification rules)

The cube spawns with a random yaw; jaws closing corner-to-corner (DIAGONAL)
slip out on lift. Judge yaw by the OVERALL SHAPE of the red top face, NOT by
the tilt of one edge - this is a low perspective camera: a 45-deg-rotated
cube's far edge looks almost horizontal and a single-edge tilt reads ~0 (the
exact mistake of an earlier run).
Classification:
(i) top face an UPRIGHT SQUARE (near edge horizontal, parallel to the jaw line
joining the open pads) -> yaw ~ 0;
(ii) a DIAMOND (a corner points at the camera / image-down, left+right corners
stick out) -> yaw ~ 0.79 (45 deg; sign irrelevant, a square is mod-90
symmetric);
(iii) in between -> interpolate 0..0.79 by how diamond-like it looks; sign from
the near vertical corner edge: LEFT of the top-face centre = positive,
RIGHT = negative.
Keep yaw in [-0.79, 0.79] rad (mod 90 deg). After a yaw move, re-check the
shape at hover: the top face must look like an upright square relative to the
jaw line; if it still looks like a diamond you are ~45 deg off - add 0.79 and
wrap into [-0.79, 0.79]. Aim for FULL-FACE contact: pad planes flush against
a pair of faces; ~10 deg of yaw error already turns face contact into edge
contact and the cube rolls out of the pads on lift.

## PROBE EVIDENCE (why the gates are shaped this way)

- Force and friction are NOT the drop cause: cube mu=0.8, 0.02 kg (0.196 N
  weight); the ~44 N full close gives an 80-340x friction margin and holds
  exactly as well as any lighter squeeze. Lift speed is not the cause either:
  perfect geometry holds even with a single fast raise from z 0.02 to 0.107.
- Failure thresholds: yaw error >= 20 deg or diagonal offset >= 1 cm ->
  asymmetric close (e.g. [0.018, -0.027]) -> slips on lift. Pure normal offset
  <= 1 cm self-centres under the close force (HELD); tangential <= 1 cm HELD.
- Marginal band: ~1 mm finger asymmetry (e.g. [0.0211, -0.0221]) passed a 3 cm
  test lift once and then slipped out on the full raise - treat ANY asymmetry
  > 1 mm as a bad grasp and re-grasp.
- Slip signature: fingers shrink from +/-0.021 toward 0 DURING a lift while
  the gripper command stays 0.0 = the cube escaped a FULLY CLOSED gripper (an
  open gripper would read +/-0.04). Re-tightening is a no-op (binary close is
  already max). Fixes: reopen + re-align + re-grasp, or mid-slip (fingers not
  yet 0) stay closed and lower to z 0.02 to re-seat.
- Open jaws at grasp height shove/rotate the cube while rotating yaw, so the
  close then meets a moved cube (empty close or marginal grasp) - hence the
  hover-only yaw rule in eval_notes.
- Budget lesson: one bad 10 cm x estimate burned 311 of the 600 steps on an
  empty close - always verify the estimate from the hover image before
  descending.
