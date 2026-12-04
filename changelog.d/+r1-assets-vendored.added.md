### Added: the whole r1 asset tree, not just the USD, with a checksum manifest

The plugin had been shipping only `usd/r1_sim` - the eight files needed to spawn
the robot. The rest of the vendor tree was still being read from the checkout it
came from: the URDF the USD was converted from, the xacro and `initial_positions`
the dataset was recorded with, `desk.urdf`, and the two camera/TF launches. That
is a hidden dependency on one machine's directory layout.

`assets/robots/r1/` is now a verbatim mirror of `<lerobot>/pi0_deploy/isaac/assets`:
17 files, 7.6 MB, byte-identical to the source **except**
`usd/r1_sim/payloads/Physics/physics.usda`, which carries the jaw-stroke patch
from the previous entry. `diff -r` against the source reports that one file and
nothing else. The one entry left out on purpose is
`r1_robot_description/meshes`, which upstream is not a directory but a symlink
into the recording machine (130 MB of STL/DAE): storing that link would ship a
dead absolute path, and the USD already has the geometry baked into
`payloads/geometries.usd`.

`MANIFEST.md5` is a plain `md5sum -c` file, so the copy is verifiable without the
original checkout, and `PROVENANCE.md` says where it came from, what each part is
for, and what is missing upstream (`Textures/` is empty there, and `meshes/` is
that symlink, so the URDF cannot be re-converted - the USD is the only complete
form of this robot). A test re-checks the manifest, fails on any unlisted file,
and fails on any symlink in the tree.

Two facts fell out of the copy, both recorded in `handoff.md`:

* the block is a **20 mm** cube (the demonstration dataset, `data_square_white_action_from_state`,
  is a 2 cm white square) - so the jaw's 48.3 mm opening leaves 14 mm per side,
  comfortable. The reference *simulation* placed a 45 mm cube instead, which the
  same opening still clears;
* `initial_positions.yaml` is *not* the pose the probe uses: it is the ros2_control
  default (`waist_gyration` **+1.57**), while the dataset episode starts at
  `-1.571`. Different poses, do not swap one for the other.

Vendored assets are now excluded from ruff, since reformatting them would break
the byte-for-byte comparison the manifest is there to protect.
