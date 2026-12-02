**Grasping / Isaac Sim plugin:** a side grasp no longer hands the agent a "HELD" it
has not earned, so the cup stops slipping out on the first lift. run14 (2026-12-02)
closed on the cup and the next observation - one step later - read a 59.2 mm gap on a
50 mm body: fingers 0.0296 of their 0.040 span, i.e. 4.6 mm of air on each side, the
pads still a step and a half short of the wall. The close chunk was ONE action and its
note said "lifting is your next move", so the model lifted; the pads reached the cup
while rising, cammed it over toward +y, 28 of the 34 parcels ended on the table, the
jaws finished on air and the trial was over. Three things were wrong and all three are
fixed:

- the close phase now holds the shut pose for `_SIDE_CLOSE_SETTLE_STEPS` (12 steps,
  0.6 s) so the pads travel their last few millimetres and seat before anything is
  measured off them, and its report says the jaws were *told* to shut rather than that
  the cup is in them;
- the latch only arms on a gap consistent with the measured body. A body grip reads
  NARROWER than the cup (43-49 mm on 50 mm), never wider, so a gap wider than the
  measured span by more than `max(4 mm, 12 %)` cannot arm - it is the pads travelling
  in, or resting on the rim. That margin is 6 mm at this cup, half of run14's 9.2 mm
  of air. The rule applies only on the way IN: a late or noisy width estimate can
  never disarm a grip that is already real;
- a shut hand that has taken nothing may no longer rise inside the vessel's
  footprint. The pre-check's rise rule used to demand open jaws, so run14's 4 cm raise
  from z=0.071 with the fingers closed on air was free to drag them up the wall. It is
  refused now, with the recovery spelled out: hold the pose and lift once the sensor
  reads HELD, or open and travel out level first.

The grasp sensor grew a `SEATING` state for the middle of that sweep - "gap 59.2 mm
against a 50.0 mm body is 9.2 mm of air ... NOTHING is grasped yet. Do NOT lift" -
because "NOTHING HELD" read as "the jaws missed" and "HELD" read as "lift", and
neither was true while the pads were still closing.
