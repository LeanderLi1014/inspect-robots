**Isaac Sim / Isaac Lab plugin:** the pour layout is mirrored - the cup spawns at
x 0.44 and the bowl at x 0.62, so the receiver now sits on the cup's `+x` side.
The side grasp is unchanged (`grasp_pitch=-1.57`, in along world `+x` from the arm
side, pads separating along `y`), and that is what makes the mirror worth doing: a
cup held upright in this grip points its mouth along `(cos pitch, 0, -sin pitch)`,
so between level and vertical it pours toward `+x`. The old layout had to sweep
past +1.6 rad, up against the tilt cap, to empty toward `-x` into an arm-side
bowl, and whatever left the mouth while crossing level landed behind the pour -
8 of 14 parcels in the 2026-11-26 run. The pour now lives in the first half of the
positive sweep (+0.2..+1.4), which is also where the pinch was measured to hold.
The instruction and the pour notes name the new side, derive the mouth's offsets
from `MOUTH_REACH`, and warn against sweeping past vertical, where the stream
swings back onto the table. The search window, viewport framing, bowl footprint
guard and water spawn all follow the spawn positions, so nothing else was
hand-copied. A literal 0.46/0.64 swap would put the derived window's far edge
exactly on the workspace limit that `set_roi` clamps to, hence 20 mm arm-ward of
it with the pair's 0.18 m separation unchanged.
