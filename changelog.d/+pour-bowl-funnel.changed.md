**Isaac Sim / Isaac Lab plugin:** the receiving bowl is now a funnel-shaped bowl
instead of a 150 mm cylinder with a 32 mm vertical wall and a flat 4 mm rim. run12
(2026-12-02) emptied all 13 parcels out of the cup and the census read 0 in the bowl;
the asset was part of why nothing stayed. Its floor collider hung 9 mm below the
visual base, so the body settled with the bowl's base 9 mm off the table and a parcel
arriving low could roll under the rim. Its rim was a flat annulus 4 mm wide, i.e. a
balance beam over a 150 mm drop, and its inner wall was vertical: a parcel that made
it in bounced off it inside a 30 mm well that gives nothing back.

The cavity is now the curve `r(t) = r_floor + (r_rim - r_floor) sin(pi t / 2)`, 44.5 mm
deep over a floor circle of 26 mm radius and a 71 mm inner rim - steepest at the floor,
vertical at the rim, so every point of the inner surface descends toward the axis and
"landed on the wall" and "landed in the bowl" are the same event. The lip is a 4 mm
ramp sloping inward rather than a flat ledge, the base is the asset's own origin so
the bowl rests on the table, and the cavity's floor circle is covered by a slab sized
off that circle instead of the cup's `1.35 * r` rule, which leaves crescent gaps a
5 mm parcel falls straight through. Friction went up (0.8, restitution 0) as the
deliberate mirror of the cup's near-frictionless liner: the cup must let the water
out, the bowl must stop it.

The visual profile and the collider are built from one `_profile_bowl` polyline, so
the parcels touch the surface the cameras see; `_collider_shell` is the new
generalisation of `_collider_cone` that lays one ring of plates per profile segment.
Its plate offset also changed: pushing each band out radially by `t / (2 cos a)`
leaves the inner face on the right plane but slides the band `t * tan(a) / 2` along
the profile, which walks a steep band past its own segment - 1 mm on the cup's 34 deg
liner, 6 mm of phantom lip on the bowl's 58 deg flare, and a notch at every seam of a
multi-band shell. The cup's liner keeps its exact surface planes (regenerated asset,
2 bytes bigger); only its coverage recentred.

The census had to follow the shape: `CENSUS_BOWL_R`/`CENSUS_BOWL_Z` were one disc
around the bowl's centre, which cannot describe a funnel - a parcel on the wall sits
at a smaller radius the lower it is, so the disc called a wall-resting parcel spilled
while it called a parcel under the rim poured. It now reads
`_bowl_inner_radius(z)` (the same curve the asset is lathed and collided from, bound
by a mirror test) and requires the parcel's centre to be above the cavity floor, so a
parcel resting on the table beneath the rim is still a spill. The wrist-band test that
used the disc now sizes itself against the bowl's real inner rim.

The ball proxy itself is untouched: run12's parcels started 131-173 mm from the bowl
centre because a 5 mm sphere leaves the mouth with 5-10 cm of ballistic drift and then
rolls on a 0.1-friction, damping-free material until it hits something. A 75 mm bowl
cannot catch that, and this change does not claim to - see `handoff.md` section 33.
