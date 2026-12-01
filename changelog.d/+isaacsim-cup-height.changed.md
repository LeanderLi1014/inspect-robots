**Isaac Sim / Isaac Lab plugin:** the pour cup is 125 mm tall instead of 135 mm.
The hand sets the floor: the pads reach 44.9 mm above the reported z and the palm's
underside 37.4 mm, so a shorter body puts the lip inside the jaws where a tilt
levers on it. The pour used to set the ceiling - held upright by a side grasp the
mouth rides a radius of `rim - grip` around the wrist, so with the bowl arm-side of
the cup the level crossing spilled that far toward `+x` while the stream that
empties it (mouth down-and--x near pitch +2.2) spilled 0.59 of it toward `-x`, and
the census scores a parcel only within 55 mm of the bowl centre: both landings had
to fit that disc from one wrist x, a band of `2 R - d (1 + |cos 2.2|)` that 135 mm
squeezed to 15 mm and that cost the 2026-11-26 pour 8 of its 14 parcels. Mirroring
the layout leaves the same 125 mm cup a 69 mm band, so the height now stands on the
hand's bound and on being the shorter lever. The pour notes derive the reach from
those constants instead of repeating them, the census radius is named
`CENSUS_BOWL_R`, and a test binds the band width and both lip clearances. The water
stack drops with the rim (`WaterSpec.z0` 0.090 -> 0.080) so the parcels keep the
~19 mm of freeboard under the lip that the pour was validated with.
`scripts/generated_assets/cup_small.usd` is regenerated - the generator only writes
missing files, so a geometry edit needs the old USD deleted first.
