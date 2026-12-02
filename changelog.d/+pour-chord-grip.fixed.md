**Grasping / Isaac Sim plugin:** a side grasp now closes on the cup's DIAMETER instead of
a chord of it, so the pads stop squeezing the cup out sideways. run15 (2026-12-02) armed
the latch at 42.6 mm against a 50 mm cup and the gap then went 35.6, 13.5 and 6.5 mm while
the wrist climbed: the insert had stopped 7.8 mm arm-side of the cup's axis, so the pad
pair closed across a chord and the closing pads pushed the cup out of the jaws. 42.6 mm
is that chord - `2*sqrt(25^2-13^2) = 42.3 mm` - which is why the number looked like a
perfect body grip. Two changes:

- the insert is a closed loop on x. y and x are not alike: the fingers close
  symmetrically along y and therefore centre the body (a 10.5 mm y offset still closed
  (0.0255, 0.0270) and lifted 45 mm), but nothing centres the object along the approach
  axis. The close phase now demands `_SIDE_INSERT_X_TOL` (4 mm) on x only, and when x is
  the one thing wrong it pushes in and re-measures instead of closing or refusing -
  carrying the whole measured miss (this arm lands short of an x setpoint as well, 7.8 mm
  then 6.0 mm in run16), up to `_SIDE_INSERT_RETRIES` (2) times;
- the latch only arms on a gap that has STOPPED. Every value on a close's way in passes
  through "looks like a body grip", so the width test that catches run14 (wider than the
  body) is blind to run15 (narrower, because a chord is). A seated grip spans under
  0.2 mm across `LATCH_STILL_WINDOW` (4) observations; a sliding one spans 1.8 mm or
  more, so a window spread over `LATCH_STILL_TOL_MM` (0.6 mm) never arms.

The grasp sensor grew a `CLOSING` state for the sweep: "the gap is still travelling
(42.6 -> 35.6 mm in one read) ... If the gap settles NARROWER than the body, the pads were
never across its diameter (they closed on a chord)". `SEATING` covered "too wide" and
`NOTHING HELD` covered "shut on air"; the state that actually cost run15 was neither, and
it had no words.

run17, same command: the close measured `dx=-2.0 mm, dy=+1.8 mm`, armed at 42.9 mm and
held **42.4 mm for the next 130 steps** through lift, carry and pour - the cup never moved
in the pads - then 26 of 34 parcels landed in the bowl and the cup was set back down
upright (`cup z=-0.005`). Runs 14 and 15 both ended with the cup either toppled or still
in the jaws.
