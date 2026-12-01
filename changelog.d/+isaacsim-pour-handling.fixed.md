**Isaac Sim / Isaac Lab plugin:** the second full LLM pour (2026-11-26) grasped and
lifted the cup correctly but lost it again on the way to pouring: one 57-step move
swept pitch -1.0 -> +1.85 (2.85 rad), the loaded wrist sagged z 0.21 -> 0.056 into
the bowl, the cup snagged the rim and escaped, and the follow-up low moves shoved
the bowl 7 cm across the table (the census prints it at x=0.531 instead of its
0.460 spawn). Three governor rules now break that chain: a held tilt is capped at
0.5 rad per move with a settle between; a held wrist reading more than 4 cm below
its path's setpoint may only raise (staged, z only) until the readback catches up;
and `protect_footprint` lets the runner register the receiving bowl as a fixed
obstacle whose column the wrist - holding or empty - may not enter below z=0.15.
The pour notes' mouth-direction formula is corrected to the measured one (a cup
picked upright by a side grasp pours toward -x only past pitch +1.6, sweeping
POSITIVE in small stages), and the set-down paragraph now sends the cup to a clear
spot beside the bowl instead of back through it.
