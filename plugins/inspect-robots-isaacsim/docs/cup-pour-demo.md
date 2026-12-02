# Cup-pour demo

A language-model policy driving a Franka Panda through a full pick-and-pour
cycle inside Isaac Sim: grasp a cup by its body, lift it clear of the table,
roll the wrist until the cup tips past its own rim angle, pour the contents
into a bowl, then set the cup back down upright.

The recording is one unedited episode. Nothing is scripted per frame — the
policy reads sensor lines and images, and issues one absolute end-effector
pose at a time.

![The full cycle at 2x speed: approach, grasp, lift, tip, pour, set down](media/cup-pour-loop.gif)

*The whole cycle from the wrist camera, played at 2x. Full-speed recordings
below.*

- **[Sequence, wide view](media/cup-pour-sequence.mp4)** — the Isaac viewport,
  42 s, 1280x720.
- **[Close-up](media/cup-pour-closeup.mp4)** — the wrist-mounted near camera,
  the same episode, where the grip and the pour are actually visible.
- **[Six stills](media/cup-pour-stages.jpg)** — the same stages as a contact
  sheet.

> GitHub renders neither of the MP4s inline: the links open the file page, and
> the download button there plays or saves it. The loop above is a GIF for
> exactly that reason.

## What the recording shows

| | |
|---|---|
| **Approach** | The policy reads the cup's centroid from the depth foreground and asks the grasp skill for a side approach. The skill picks the wrist tilt and the grip height itself from the cup's perceived extent. |
| **Grasp** | The jaws close on the cup's body. The gripper is left alone until the finger gap stops changing *and* matches the measured cup width — a gap that is still travelling is a chord, not a diameter. |
| **Lift** | Staged raises, with the tactile line read between them. A stable gap excludes the sloshing inside the cup. |
| **Pour** | Pitch is pinned by a joint limit under load, so the pour is a *roll*: the wrist yaws about +z, which lays the cup over about one-for-one. |
| **Set down** | The roll is unwound at height, the cup descends beside the bowl, and the jaws open only once it is back on the table. |

## How it is put together

- **Perception.** A single RGB-D camera (plus a close-up camera for the policy
  to look at). Object centroids and extents come from the depth foreground —
  connected components over the table plane. The simulator's own object poses
  are *not* passed to the policy; it sees only what a depth camera would
  report.
- **Skill layer.** `servo_grasp` closes the loop on the perceived body: it
  stages hover → rotate → descend → insert → close, and each phase starts from
  a fresh measurement of the wrist rather than from a commanded number. A
  close that lands on a chord is detected and retried with a corrected
  insertion depth instead of being lifted.
- **Execution guard.** Dangerous actions are refused in code before they cost
  a step: opening the jaws above the table while holding, descending into the
  bowl's footprint below its rim, or raising more than the arm tracks in one
  move.
- **Policy.** A hosted chat model is given the sensor lines as text and the
  camera frames as images, and returns the next pose. It never sees a
  simulator-only quantity such as an object's true position or a success flag.

## Scope

- **Simulation only.** This runs in Isaac Sim; no physical arm is involved yet.
  The embodiment is deliberately kept behind the same interface a real cell
  would use, so the policy's inputs are the ones a real cell can supply.
- **The water is a proxy.** The cup holds 34 rigid 5 mm spheres rather than a
  fluid. That keeps the physics stable and makes the result countable, but it
  is not a fluid simulation: surface tension, splashing and flow rate are not
  modelled.
- **The depth buffer is noiseless here.** Real sensors are not, and that is the
  next thing this demo has to survive.
- In this episode most parcels reach the bowl; a handful settle on the table
  around it. The set-down is clean — the cup ends upright on its base.

## Reproduce

```bash
# inside an environment that already has isaaclab + isaacsim
python plugins/inspect-robots-isaacsim/scripts/run_general_task.py \
  --task pour \
  --video-out logs/pour_sequence.mp4 \
  --camera-video-out logs/pour_closeup.mp4
```

Add `--headless` for a machine with no display. The run prints a per-parcel
census at the end; the video is the evidence.
