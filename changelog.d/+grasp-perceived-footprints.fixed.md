# Grasp: the footprint gates and the width gauge stop reading a pose the cell cannot have

The two rules that keep the pads from raking through the body they mean to grip -
no descending onto its column with open horizontal pads, no rising through it with
either - were judged against `target_cube`'s true pose out of the physics scene.
That is the one input a real cell does not have, so both gates would have gone
silent on hardware at exactly the moment they matter: the last centimetres before
contact, where a 4 cm vertical move tips a cup over.

Two changes, same idea - trade the privileged read for the sensor the cell does
have.

* `GraspGovernor.observe_footprints()` takes `(x, y, half_x, half_y)` boxes from
  the depth foreground, and `_footprint_at()` consults them **before** the pose
  read. Boxes rather than a disc on purpose: one view sees the near half of a body,
  so its centroid sits toward the camera and a radius drawn on that centroid is
  short by the part the camera cannot see, while the bounding box still spans the
  silhouette. The pose read survives as the fallback for a rig whose foreground is
  empty; on a cell the probe is `None`, so the fallback is dead by construction.
* `GeneralEmbodiment._sync_measured_width()` selects the blob by **nearest to the
  wrist** instead of nearest to the target pose. The span itself always came from
  depth - it was only the choice of *which* blob that needed the answer key.
  Nearest-to-the-wrist is the same question answered with a quantity a cell
  reports, and it filters candidates on two things depth can check: a body rests
  on the bench (`bottom_z` near the floor, which also keeps the hand's own
  silhouette out when the camera sees it) and spans more than a parcel.

`GovernedEmbodiment._sync_footprints()` is the hook that feeds the boxes each
frame; the base implementation is a no-op because an embodiment that reasons about
one target already has the pose read for it.

When neither source is present the governor now says so once in the human log -
"the two gates that keep the pads off a body are not armed" - rather than leaving
that to be inferred from the absence of a refusal.

Gates: 222 plugin tests pass (6 new: the run14 rise is refused with the pose read
switched off; boxes beat a stale pose; a box covers the far side the camera cannot
see; the width follows the cup not the bowl; the hand is not measured as the body;
parcels get no footprint), ruff clean.
