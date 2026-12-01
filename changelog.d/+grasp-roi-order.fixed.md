`set_roi` now reaches a `servo_grasp` that comes after it. The grasp skill builds its
object perception lazily, on the first call, from the search window captured when the
tools were bound, and `set_roi` only patched an already-built perception - so narrowing
the window *before* the first grasp left the grasp aiming through the old one. In a pour
run that meant aiming at a merged cup+bowl centroid nine cm short of the cup, spending
359 steps hovering beside it, and then hand-piloting a descent that knocked the cup over.

The window is now held in the tool closure and read at build time, so `set_roi` before
and after the first grasp aim at the same object.
