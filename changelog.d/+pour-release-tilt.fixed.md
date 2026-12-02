**Isaac Sim / Isaac Lab plugin:** opening the jaws over the table no longer drops a
laid-over cup on its rim. The release latch only asked "is the wrist down?", which
run13 (2026-12-02) answered yes at z=0.090 - but the pour's roll had only come back
from 1.34 to 0.66 rad, so the cup was still ~33 deg over, the rim met the table
first, and it rolled 74 mm across the bench and finished on its side. The latch now
also measures the residual ROLL and refuses an OPEN while it is more than 0.25 rad
(~14 deg, inside the ~22 deg a 50 mm x 125 mm cup needs to topple) from the posture
the object was actually grasped in - not from yaw 0, because this side grasp reads
yaw ~0.1 with the cup upright. The reference is anchored at the grasp (and at any
re-grasp near the close height) and survives a mid-air re-arm, which the latch does
whenever perception blinks the object out of the pads - run13 re-armed at z=0.213,
mid-pour, which would otherwise have called a laid-over cup upright.

The end-of-trial census also scores heights in the BOWL's own frame now. The bowl is
a dynamic body and settles with its root ~4 mm below the world origin, so its cavity
comes down with it and a parcel resting on its floor reads z=0.007 in world z; the
world-z test called all seven of run13's parcels "under the bowl" while they sat in
it. One parcel radius of slack absorbs how deep a 5 mm sphere settles into the floor
slab, and a parcel genuinely pushed under the bowl is a whole floor thickness (8 mm)
below that, so it still reads as lost.

The pour notes say the same two things, so the policy is not fighting the gate: roll
back to the grasp yaw at height, aim ~0.1 rad UNDER it (every roll lands above its
ask at this pitch), and unroll only when setting down - "do not unroll" is about the
pour, not the set-down.
