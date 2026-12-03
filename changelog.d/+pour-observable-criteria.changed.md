### Changed: the pour brief asks for observations, not for numbers

The task notes used to hand the model the answers: "a body grip settles at a
43-49 mm gap", "sweep the yaw to 1.35 ~ 64 deg", "park the wrist 50 mm to -y of
the bowl's centre", "aim ~0.1 under the grasp yaw", "IK converges ~4 cm/s".

Every one of those is a measurement of THIS cup at THIS controller speed. Asking
a policy to reproduce them is not a test of whether it can pour - it is a test of
whether it can read. Worse, each one replaces a question the policy could answer
from its sensors with a number it can only trust:

* a grip is now judged by MOTION - the gap stops changing while the hand holds
  still, and the cup comes up when the hand does - instead of by landing in a
  window;
* the pour is judged by what LEAVES THE MOUTH, with one extra 0.15 rad step when
  a settle produces nothing, because a pour that never started and a pour that
  finished are the same still image;
* the stand-off is "put the mouth over the bowl", not a distance in millimetres.

The lag constants are gone too. `~4.2 instead of 4.5` and `aim 0.1 under` were
compensations for this controller's settle time; on a rig that tracks its
setpoint they are a deliberate bias in the wrong direction. The closed loops do
that work now: the raise cap is enforced against the readback, so a short move
simply continues from where it landed.

The angles and windows still exist in `pour_scene.py` and in the governor, where
they are a safety bound and something for the tests to prove - just not a target
the model is told to hit. Prompt 8185/8192, and two tests now fail if any of
those constants reappears in the text.
