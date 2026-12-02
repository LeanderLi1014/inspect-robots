### Fixed: the wrist roll was sized at 4x the speed the arm can actually track

`_EEF_MAX_STEP` capped yaw at 0.05 rad/step, and `move_to` sizes a chunk as
`max over named dims of (delta / max_step)` — so that number *is* the claimed
per-step yaw speed. A 0.25 rad roll was therefore played in 5 steps.

The 2026-12-02 probe (bare hand, pitch -1.25, x=0.62, z=0.225) needed the full
40-step settle before the measured yaw stopped moving, which fits a controller that
eats ~14% of the remaining yaw error per step: 5 steps leave ~48% of the turn on the
table. run17 is that arithmetic happening for real — every "readback + 0.25" command
advanced the wrist 0.12, the model re-issued from the fresh readback six times, and
it reached 1.15 of the 1.35 rad it had asked for.

The cap is now 0.0125 rad/step (20 steps per 0.25 rad), and the pour budget went
1500 -> 1700 to pay for the ~110 extra steps a full pour/right cycle now spends on
yaw travel. `test_the_yaw_step_budget_matches_what_the_wrist_actually_tracks` locks
the arithmetic so the 5-step roll cannot come back.

Related, and deliberately *not* changed here: at this reach the wrist is out of joint
travel before it is out of torque (j5 sits on its +2.897 limit), so a yaw target is
approached asymptotically, never snapped to — the probe measures a residual of
+0.19 rad at pitch -1.25 versus +0.016 at -0.95, with the position error growing from
0.4 mm to 9 mm over the same range. More steps cannot remove that floor; only a
different grasp pitch could, and every candidate trades it for either a cup that is
no longer upright or a larger position error.
