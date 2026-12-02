**Isaac Sim / Isaac Lab plugin:** the pour scene now has a wider receiver, three
layers of water instead of two, and parcels that stop rolling once they land.

*The bowl is 180 mm across, not 150* (`make_bowl`: `r_out 0.090`, `depth 0.066`,
`r_base 0.034`, `n_facets 24`). run13 put parcels 87-109 mm off the bowl's centre,
and the old 75 mm rim was never in that distribution - the parcels crossed the rim,
not the wall. The cavity is 54.5 mm deep over a 30 mm floor circle (11 parcel
diameters) and holds ~620 ml instead of ~400 ml. The rim starts at x=0.630 against
the cup's outer wall at 0.565, so 65 mm of bare table still separates the two props,
and the derived search window reaches 0.845 - inside the task's 0.85 workspace, which
is why the widening stops at 90 mm.

*The cup carries 34 parcels (2.2 ml) instead of 13 (0.85 ml)*. The bore is 19 mm
deep, so this is simply one more layer: `WaterSpec.layers 2 -> 3`, and the grid pitch
tightened from 5.6 to 5.2 mm (2.5 mm radius, so 0.2 mm of air between neighbours).
The first layer also dropped 0.5 mm (`z0 0.109 -> 0.1085`) because the crown of a
three-layer stack has to stay a whole parcel radius under the rim. The prompt's
"~13 loose 5 mm blue balls" is now "~34" and a test binds that number to the grid, so
the model is not told to look for water that is not in the cup.

*A parcel now stops where it lands.* run13's landing points were fine; the roll after
landing was not - friction 0.1, restitution 0.02 and no damping let 13 parcels spread
over 223 x 583 mm, two of them 30 cm away. `make_ball` defaults are now
`friction 0.35`, `restitution 0.0`, `linear_damping 0.3`, `angular_damping 1.2`.
Friction alone could not have fixed this: USD Physics has no rolling-friction
coefficient, and a sphere with clearance under it rolls no matter how much sliding
friction it has - **angular damping is the only rolling resistance the format
offers**, and it is what decays the roll (to ~30% in a second).

The same numbers are written a second time in `pour_scene`'s `parcel_props`, because
`RigidBodyPropertiesCfg` defaults to 0.0/0.0 and IsaacLab stamps those onto the rigid
body it builds - a parcel damped only in the USD arrives undamped. A test parses both
files and fails if they drift apart. `max_angular_velocity` came down 30 -> 15 rad/s
(75 mm/s for a 5 mm parcel) to cap the outliers.

The parcel friction is deliberately NOT the bowl's 0.8. PhysX averages the two sides
of a contact, and the cup's inner liner is 0.02 so the water can leave: 0.35 averages
0.19 against it (a 10.7 deg slide threshold on a 36 deg cone wall), while 0.8 would put
0.41 there and turn the pour back into an angle problem. This supersedes the "the ball
proxy itself is untouched" note in `+pour-bowl-funnel.changed.md`.
