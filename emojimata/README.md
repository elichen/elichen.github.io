# Growing Swarm

[Growing Swarm](https://elichen.github.io/emojimata/) lets 192 simulated quadcopters self-assemble
from one active cell. To run it locally, serve the repository root with
`python3 -m http.server 8462 --bind 127.0.0.1` and open [the simulator](http://127.0.0.1:8462/emojimata/)
in a WebGL 2 browser. The page loads its five small models, Three.js, fonts and flight physics
from this checkout.

## Try it

- Switch between **Sphere**, **Torus**, **Heart**, **Cube** and the [smiling 💩](https://elichen.github.io/emojimata/#poop) with the buttons or 1–5.
  Each switch changes the shared rule, clears the cells and plants one seed in midair.
- Open [How it works](https://elichen.github.io/emojimata/?explain=1#poop) and drag a neighbor.
  The first experiment uses the simulator’s own sensing code on three cells. The second
  lets you scrub through a separate 16-second emoji flight (seed 2026) and compare actual
  positions with estimates decoded from memory. The main flight pauses while you read.
  The [illustrations and ImageGen prompts](figures/prompts.md) are included here.
- **Inspect** (I) shows a drone's current radio links, speed and 16 channels. Select another
  drone to compare. **Follow** takes the camera close to it.
- **Erase** clears one cell. **Isolate** also disconnects its radio. Watch the life channel
  stay at zero until you choose **Rejoin** or leave that drone.
- Click or tap the swarm outside inspection mode, or press **Gust** (G), to erase a patch
  and blow the vehicles off course. Shift-click plants a seed. A completely blank swarm
  needs a new seed, which you can also place by tapping a drone.
- Drag or use the arrow keys to orbit. Pinch, scroll or use + and − to zoom. C resets
  the camera, R restarts from scattered hover, Space pauses and F toggles full screen.
  Rotor audio is optional.

## From pixels to drones

[The shared cell](cells.js) keeps the recurrent structure of the original. The seed has three
zeros followed by thirteen ones. Velocity requests take the place of RGB. The fourth channel
is life, with threshold 0.1, and the last twelve are learned memory.

Every 96 ms, each drone finds the nearest 24 neighbors within 3.25 m. The old image gradients
become three directional sums of neighbor states weighted by relative displacement and a
radial kernel. Eight channels use a short-range kernel and eight use a broader one. The cell
concatenates its state with the three gradients, giving 64 inputs instead of 48 on the 2D grid.
The same 128-unit ReLU layer and 16-output linear layer run on every drone. Each independently
fires with probability 0.5, adds its update and bounds the channels to ±4. Life in the cell or
its neighborhood is required both before and after the update. All reads use the previous
generation.

The rule assumes a shared compass and ideal range, bearing and radio measurements. It never
receives a global position, swarm center, ID, desired point, shape field or clock. The group
can drift. The camera follows its center and the lights indicate activity and depth.

For the emoji, the fourth memory value (channel index 7) also controls the blend from
amber to white. During training, three other memory values learn to estimate displacement
from the group center. At runtime, the rule still has just the 64 local inputs above.
Which drones draw the eyes and grin, and the exact light pattern, vary between flights.

[Flight](flight.js) uses the [Drone Racing rigid body](../drone-racing/sim.js). A velocity
servo translates the first three channels into tilt and thrust requests every 16 ms.
Four motors, gyro filtering, drag, inflow and attitude integrate at 4 ms. Wind, a conical wake,
a short-range separation guard and spherical contacts are approximations. Erasure affects
cell memory while the airframe keeps flying. This is a simulation, without hardware validation.

## Training

Run the following from the repo root with the Colab CLI signed in. This starts a **billable
GPU session** and stops that session on exit. The script sends [train.py](train/train.py) and
[emoji_target.py](train/emoji_target.py) and saves the new files under `emojimata/train/runs/`,
separate from the demo weights.

```sh
bash emojimata/train/colab.sh
WEIGHTS=emojimata/train/runs/refined STRICT=1 node emojimata/tools/evaluate.mjs
```

The bundled rules were trained via the Colab CLI on a T4 with PyTorch 2.14.1+cu130,
seed 127, batch size 9 and 192 cells per world. The sphere used 450 local warm-up steps
and 4,600 updates with 32-generation unrolls. The torus, cube and heart started from that checkpoint
and trained for 4,400 updates each. Another 2,100 updates per shape used 40 generations,
midair starts and a differentiable approximation of the delay as a quad tilts. Training is
stochastic and a rerun can produce different weights.

The emoji also started from the first sphere checkpoint. It trained for 5,100 updates on
geometry, 4,700 on geometry and light color with tilt lag, then 3,950 with extra penalties
for gaps in the eyes and smile. The target is an unordered 3D cloud of 192 samples, including
22 white lights. Bidirectional nearest-neighbor loss scores both how well each drone fits
the cloud and how well the swarm covers it. The browser never loads the cloud.

All five losses score shape relative to the group center, spacing, life and motion.
A persistent pool mixes random starts with partial erasures and velocity kicks. Each file in
`model/` contains 10,384 little-endian float32 parameters in PyTorch order (first layer weights
and bias, second layer weights and bias). The browser only needs these parameters to run the rule.

## Verification

Use a recent Node.js and Python 3. The emoji evaluation uses just the Python standard library.
The parity test also needs PyTorch, and the browser test uses
Python Playwright with Chrome. The browser test starts a temporary HTTP server and blocks
external network requests.

```sh
node --test emojimata/tools/cells.test.mjs
python3 emojimata/tools/parity.py
python3 emojimata/tools/browser.py
TRIALS=12 STRICT=1 node emojimata/tools/evaluate.mjs
TRIALS=12 STRICT=1 node emojimata/tools/evaluate.mjs --transitions
TRIALS=12 STRICT=1 node emojimata/tools/evaluate.mjs poop --face-gust
TRIALS=12 STRICT=1 node emojimata/tools/evaluate.mjs poop --face-gust --transitions
```

The first two evaluation commands run 60 launches and 240 formation changes with seeds 2026–2037.
At 16 simulated seconds a gust erases 19–55 cells. Across all 300 flights with the bundled
models, every cell was active again three seconds later and there were zero simulated contacts.
For the four geometric shapes, mean absolute distance to the target surface is measured relative
to the swarm center. The test samples 1,024 points on each surface and checks their distance to the closest
drone to detect incomplete coverage.

| Target | Surface error at 16 s | Surface error at 28 s | Mean sample-to-drone distance at 28 s |
| --- | ---: | ---: | ---: |
| Sphere | 2.6 cm | 1.7 cm | 37.8 cm |
| Torus | 4.5 cm | 4.4 cm | 36.3 cm |
| Heart | 5.3 cm | 4.9 cm | 35.7 cm |
| Cube | 5.1 cm | 4.5 cm | 39.0 cm |

The emoji is scored against discrete samples. Mean distance from a drone to its nearest target
was 29.3 cm at 16 s and 26.9 cm at 28 s. The last two commands retest those 60 flights with
a gust aimed at a white light. At 28 s the nearest white light was 21.2 cm from a facial
sample on average. All 192 cells recovered activity by 19 s in every trial, with zero contacts.

Two controls isolate what the four geometric rules use. Repeat the launch command for these shapes with
`--freeze-memory` to reset the hidden channels of live cells to one each generation.
At 16 seconds the mean surface error rose from 4.0 cm to 95.4 cm. With all cells seeded
to begin with, cutting neighbor messages raised it from 4.3 cm (`--seed-all`) to 103.1 cm
(`--ablate`). The flight controller and collision guard stayed active in both tests.
