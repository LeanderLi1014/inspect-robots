### Fixed: the grasp latch no longer depends on the simulator's object pose

`GraspGovernor` compared the object's physics root against the wrist on every
step, to decide whether the cup was still between the pads and whether it had
slipped. A simulator can do that. A cell with a gap sensor and a camera cannot,
and the difference is not cosmetic: the privileged read catches a cup sliding out
of the jaws that the finger gap still describes as a grip, so a policy tuned
against it needs one set of reflexes in here and another in the lab while the
transcript shows nothing unusual.

The pose is now opt-in (`object_pose`, default **off**). Without it the latch
keeps the fingers' verdict - "no evidence it left" is not "evidence it is gone" -
and slip detection stays quiet rather than inventing a second opinion out of the
same wrist it is measuring. The pour task opts out explicitly, so the numbers it
produces are the ones a rig with a depth camera could reproduce.

Two smaller leaks went with it. The width gauge no longer seeds itself from
`2000 * root_z` (that guess reads 4.6 mm for a cup of this size, i.e. off by a
factor of ten, exactly while the depth span has not arrived); it reports that it
does not know until a measured span lands. And the notes now say to check the
image while lifting, since the gap alone cannot see a cup sliding out sideways.

Still reading the simulator: the footprint rules in `pre_check` use the object's
position to keep open pads from descending onto the vessel. They need a perceived
position rather than a ground-truth one before this is portable; until then they
err toward refusing.
