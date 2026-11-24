# Franka cube grasp: prior learnings (physics-probe verified 2026-11-12/13)

Reference knowledge for the grasp procedure in eval_notes. Read the yaw rules
before issuing your first yaw command. The target cube (colour and scene
entity) is bound by the run script; every rule below applies to whichever
cube is targeted - all three blocks are the same size and physics.

## YAW ALIGNMENT (full classification rules)

The cube spawns with a random yaw; jaws closing corner-to-corner (DIAGONAL)
slip out on lift. Judge yaw by the OVERALL SHAPE of the target's top face, NOT
by the tilt of one edge - this is a low perspective camera: a 45-deg-rotated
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

## THE GRIP DIAGNOSTIC THAT ACTUALLY WORKS: GAP vs CUBE WIDTH

The target cube spawns resting flat with its centre at
z ~ 0.0203, so it is ~40.6 mm across. The pad gap is the two finger joints
summed, ``|f1| + |f2|``:

- gap ~ 40.6 mm (within ~1.5 mm) -> the pads are flush on a pair of faces:
  a full-face grip that survives the lift;
- gap >= ~42 mm -> the pads closed on edges/corners. The normal force then has
  a component that pushes the cube out, and it escapes on the raise no matter
  how hard the close is.

Finger ASYMMETRY is the weaker signal and misled an earlier analysis: a close
reading [+0.0216, -0.0223] looks near-symmetric (0.7 mm) yet its gap is
43.9 mm, i.e. 3.3 mm wider than the cube - an edge grip. Read the gap, not the
asymmetry. The `grasp sensor:` line in every observation prints gap, cube width
and the verdict, so use it instead of re-deriving either from the image.

## LESSONS FROM THE 2026-11-13 LLM RUN (log.md)

- The gripper was NEVER commanded open during the lift: every move from step 395
  to step 439 carried ``gripper 0.0``, and at step 439 the fingers read
  [0.0001, -0.0001] - closed on nothing. The cube had slipped out of a fully
  closed gripper (an open gripper reads +/-0.04); the open at step 446 came
  after the loss. So "it let go" was a contact-geometry failure, not a command.
  A hard latch now refuses an OPEN while the cube is held above z 0.035, but the
  latch cannot re-grasp what already escaped - get the gap right at close time.
- The staged raise was prose-only then, and the policy flew z 0.047 -> 0.102 in
  one move, skipping the check that would have caught the progressive slip. It
  is now enforced in Python: a ``move_to`` that raises more than ~4.5 cm while
  the cube is held is refused before it costs a single env step, with the reason
  returned as the tool error. Never re-issue a refused move - lower the target.
- Naming a dimension you did not change costs real steps. The gripper readback
  follows the FINGERS (~0.55 after a close on the cube), so re-naming
  ``gripper 0.0`` on every move bought nothing and burned ~44 steps each time
  (|0.55 - 0| / 0.0125 per-step cap). That run's moves cost 44 / 44 / 56 / 80 /
  112 steps; omitting unchanged dims is what makes 600 steps enough.
- ``success_at_end`` is 0.0 by construction and always will be: the stock
  termination is ``mdp.cubes_stacked`` (cube_2 on cube_1 AND cube_3 on cube_2),
  which a lift-only goal cannot satisfy. The graded goal is ``cube_lifted``:
  cube z peaking and ending >= 0.10 with an unbroken grip over the last 10
  steps. Do not spend budget chasing the stacking metric.
- Recovery discipline: the failed retry started with 161 steps left, combined
  opening with descending, and closed again without a fresh full localisation.
  Do not run a compressed retry. Only retry when the remaining budget covers a
  complete reopen -> hover -> verify -> descend -> close -> test-lift -> staged
  raise sequence (~300 steps); otherwise hold what you have and stop.
