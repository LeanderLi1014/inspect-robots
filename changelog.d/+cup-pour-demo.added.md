### Added: a recorded cup-pour episode, and a written walkthrough of it

`plugins/inspect-robots-isaacsim/docs/cup-pour-demo.md` documents one full
pick-and-pour cycle in Isaac Sim — side grasp, lift, roll-pour, set down — with
two recordings (the viewport and the wrist-mounted close-up) and a six-frame
contact sheet. It also states the scope plainly: simulation only, parcels in
place of a fluid, a noiseless depth buffer.

The plugin README gains a short Demo section pointing at it. The point of
writing this down is that the recordings alone do not say which parts are the
policy's decisions and which are the skill or the guard; the walkthrough does.
