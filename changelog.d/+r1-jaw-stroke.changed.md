### Changed: the r1 jaw is wide enough to hold the block it is asked to pick

The vendored r1 gripper could not grasp anything, in any state. Its fingers are
prismatic joints with 20 mm of travel each, and the pad bodies are 45.6 mm wide
along the closing axis, so at full open the two pads were still interpenetrating
by 11.7 mm — the jaws were never apart. The lerobot task this asset ships with
is "flip the white block", which only pushes it, so nobody had noticed.

Each finger now travels 50 mm instead of 20 (two lines in
`assets/robots/r1/usd/r1_sim/payloads/Physics/physics.usda`, marked in place as a local
override), for a 48.3 mm pad gap at full open:

| stroke per side | pad gap |
| --- | --- |
| 0 mm | -39.3 mm (closed, overlapping) |
| 12.5 mm | -26.6 mm |
| 25 mm | -1.7 mm |
| 37.5 mm | +23.3 mm |
| 50 mm | +48.3 mm |

Measured headless in PhysX by `scripts/probe_r1.py`, which now sweeps the stroke
instead of sampling only its two ends — one launch, the whole curve. Above 25 mm
the gap grows 1:1 with the stroke, so the fit `gap = stroke - 51.7 mm` predicts
the upstream behaviour exactly.

Two consequences worth stating: the block has to be at most ~45 mm on the edge
(a 40 mm cube leaves 4 mm per side), and the grasp point sits 2.8 mm off the
gripper base origin along the closing axis — small enough to ignore for a 40 mm
cube, but it belongs in the r1 hand offset when that is parameterised.

`tests/test_r1_asset.py` pins both properties by reading the payload, because
the asset is a copy that gets re-copied: a jaw that cannot open past the block,
or fingers that are not mirror-symmetric about the centreline, now fails
`pytest` instead of a simulator run.
