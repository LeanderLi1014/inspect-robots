# r1 pick-and-place: tool notes

These notes describe the interface only. They deliberately contain no block or
card coordinates: the scene is re-perceived every episode, and a position from
another episode is not safe to reuse on a real robot.

## Tools

- `move_to` takes absolute `[x, y, z, yaw, pitch]` in metres and radians in the
  robot base frame; `yaw = pitch = 0` is vertical top-down; omitted dimensions
  keep their previous command.
- The controller caps one call's steps; read `state[eef]` after a move instead
  of assuming the target was reached (the IK settles a few millimetres short).
- The gripper is binary: `<= 0.5` closes, `> 0.5` opens. Wait several steps
  after a close or open before judging the grasp or the place.
- Perceive before moving: use the images and, when present, the `object:` line
  (RGB-D block centroid, size, yaw) and the `jaw:` line (FK pad centre). If
  `object:` is missing or says NOT DETECTED, use the wrist image and the last
  measurement; never invent coordinates.

## Success

- The block must be lifted with the jaws closed, the pad gap no wider than the
  block plus a small slack, the block between the pads, and it must end on the
  card with the jaws open.
