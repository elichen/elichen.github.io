# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Repository Overview

This is a GitHub Pages website (elichen.github.io) containing interactive browser-based experiments and applications focused on AI/ML demonstrations, games, and visualizations. All applications run client-side without requiring server infrastructure.

## Architecture

The repository follows a simple structure where each project exists in its own directory with:
- `index.html` - Main entry point
- JavaScript files for logic (often `script.js`, `main.js`, or domain-specific names)
- `styles.css` or similar for styling
- Project-specific assets and dependencies

Key project categories:
1. **AI/ML Experiments**: TensorFlow.js-based demos including reinforcement learning agents, neural networks, and language models
2. **Interactive Games**: Browser-based games, many featuring AI opponents or demonstrations
3. **Visualizations**: Data visualizations, simulations, and educational tools
4. **Utilities**: Tools like whiteboard, password cracker, etc.

## Development Commands

### GPT Language Model Project
Located in `/gpt/` directory with Node.js-based training:
```bash
cd gpt
npm install  # Install dependencies
npm run train  # Train model for 100 epochs
npm run train-long  # Train model for 1000 epochs
npm run generate  # Generate text from trained model
npm run interactive  # Interactive text generation
npm run test  # Quick test with 10 epochs
npm run clean  # Clean build artifacts
```

Note: Uses `run_with_node22.sh` wrapper script for Node.js v22 compatibility.

### General Development
Since this is primarily a static site:
1. Projects are self-contained - navigate to any project directory
2. Open `index.html` in a browser or use a local server
3. For local development with hot reload: `python -m http.server 8000` or `npx http-server`

## Key Technical Details

- **TensorFlow.js**: Many AI experiments use TensorFlow.js for browser-based ML
- **WebGL**: Several projects use WebGL for 3D graphics and visualizations
- **Canvas API**: Extensively used for 2D games and visualizations
- **No Build Process**: Most projects don't require compilation or bundling
- **Client-Side Only**: Everything runs in the browser - no backend servers

## Adding New Projects

1. Create a new directory at the root level
2. Add `index.html` as the entry point
3. Include project files (JS, CSS, assets)
4. Add entry to main `index.html` in appropriate section
5. Test locally before committing

## Testing

Since projects are browser-based:
1. Open the project's `index.html` in different browsers
2. Check browser console for errors
3. Test on different screen sizes for responsive design
4. Verify no external dependencies are broken

## Streaming RL Project (`/streaming-rl/`)

CartPole swingup with Stream Q(λ), from "Streaming Deep Reinforcement Learning Finally Works" (arXiv:2410.14606). The pole starts hanging down; a pretrained agent swings it up and keeps learning from every step, and sliders change the pole length and motor force mid-run so viewers can watch it re-adapt.

- `index.html` + `swingup-main.js`: page, controls (physics sliders, learning toggle, reset, speed) and run loop
- `cartpole-swingup.js`: environment (`setPhysics` for the sliders); `return-chart.js`: episode-return chart
- `agent.js`, `network.js`, `optimizer.js`, `normalization.js`: Stream Q(λ), with the per-weight bounded `StreamingOptimizer` from the paper's 2026 revision
- `train_swingup.py`: PyTorch training (2024 ObGD) that produced `trained-weights-swingup.json` / `trained-normalization-swingup.json`

```bash
cd streaming-rl
python3 train_swingup.py --steps 500000
```

**Slider limits are measured:** pole 1.0–1.6 m, motor 8–15 N, gravity 6–12 m/s². Outside them continual learning can collapse (6 N or gravity 13: the agent learns to drive into the wall; 1.8 m and gravity 5 fail in some seeds). Cart friction was tried and left out: below 5 N·s/m the frozen policy doesn't notice, above it learning makes things worse. Re-run a seeded adaptation sweep before widening them or changing optimizer settings. `AddTimeInfo.timeLimit` = 10000 on purpose (see the comment there).

The double pendulum moved to `/double-pendulum/` (an SB3 SAC policy, not streaming).

## Learning on Ice (`/learning-on-ice/`)

Distill-style article plus live demo of continual, streaming RL: a Unitree G1 humanoid (MuJoCo Menagerie) on MuJoCo's official WebAssembly build (`@mujoco/mujoco` 3.14 from jsDelivr), learning with Stream-AC from the 2026 revision of arXiv 2410.14606 while you change its environment.

- `g1-env.js` is shared by the page and the Node tools, so both run identical physics. It is set up like Unitree's own controller so Unitree's walking policy can teach ours: the agent drives only the 12 leg joints on Unitree's PD gains (waist and arms hold the stand pose), and the observation (36) is heading-free with a 0.8 s gait clock. 4 ms physics steps and robot-floor contacts only (~3x faster). `setFriction` changes every geom; `setBackpack` recomputes constants with `mj_setConst` on scratch data (it overwrites the state it is given).
- `robot/` is Menagerie's G1 packed by `tools/pack_g1.py` (decimated visual meshes, convex-hull collision meshes; same masses).
- `worlds.js` defines the environments (normal μ 0.6, ice μ 0.15, right leg at 20% torque, 15 kg backpack); the page, worker and tools all use it. Each changes physics only, never the observation.
- `worker.js` runs physics + learning off the main thread; `main.js` (UI), `render.js` (three.js, z-up; ice mirror, leg tint, backpack), `chart.js`
- `stream-ac.js` is the readable reference learner (also init, save/load); `wasm-learner.js` runs the same math from `stream-ac.wasm`, built from `tools/wasm-learner` (Rust, SIMD): `tools/wasm-learner/build.sh` (needs `rustup target add wasm32-unknown-unknown`)
- **Where the agent comes from:** `tools/distill.py` copies Unitree's policy (unitree_rl_gym `motion.pt`) into the actor with DAgger; its Python `G1` class mirrors `g1-env.js` and must stay in sync. Then the critic is warmed up with the actor fixed (`--lr-policy 0`), then 3M steps of streaming RL on the normal floor give `model/agent.{json,bin}`. RL with the full body (29 joints) or without the tilt penalty drifted into a hunched gait. RL from scratch walks too but with an odd gait, and only some seeds.
- Streaming RL dips before it improves on a freshly copied policy (the optimizer takes full-size steps even when TD errors are just noise); after a few million steps on the normal floor it is stable. `data/tour.json` is the article's recorded run.

```bash
cd learning-on-ice && npm install         # MuJoCo for Node (tools only)
node tools/check-wasm.mjs                 # wasm learner must match stream-ac.js; prints speeds
python3 tools/distill.py <unitree_rl_gym checkout> tools/runs/student.json   # needs mujoco, torch
node tools/pretrain.mjs --wasm --student tools/runs/student.json --lr-policy 0 --steps 300000 --out warm
node tools/pretrain.mjs --wasm --load warm --lr-policy 1e-4 --steps 2000000 --seed 1 --out g1-2m
node tools/pretrain.mjs --wasm --load g1-2m --steps 1000000 --seed 1 --out g1   # shipped as model/agent
node tools/pretrain.mjs --wasm --load g1 --steps 4000000 --worlds ice@0,normal@800000,hurt@1600000,normal@2400000,backpack@3200000 --out tour
node tools/export-run.mjs tour             # CSV -> data/tour.json for the article
```

Testing: a hidden or background Chrome tab runs the worker ~6x slower and pauses requestAnimationFrame, so measure speed in a visible tab.

## Robot Arm (`/robotarm/`)

A Franka Panda (MuJoCo Menagerie, as set up in MuJoCo Playground's PandaPickCube) picks up a box and throws it, simulated by MuJoCo's WebAssembly build (`@mujoco/mujoco` 3.14 from jsDelivr) on the main thread. Two Brax PPO policies trained on Nitro with MJX-Warp (see `../mjx-rl-experiments/NITRO_MJX_TRAINING_PLAYBOOK.md`): pick lifts the box; once it has stayed within 5 cm of the gripper, 10 cm up, for 0.2 s, throw takes over and throws along a random heading (an input).

- `panda-env.js` is shared by the page and `tools/eval.mjs`: env, both observations (pick 66, throw 59), and the `Throws` loop (handover and landing rules). `policy.js` is the MLP (swish, tanh of the mean). `main.js` page + mouse grab (spring via `xfrc_applied`), `render.js` three.js.
- `robot/` is packed by `tools/pack_panda.py` (decimated visual STLs, convex hulls for the never-colliding collision meshes; physics bitwise identical to the original).
- `training/`: `panda_live.py` (pick task: random faces/drops, target jumps, mid-episode respawns), `panda_throw.py` (starts from `collect_grasps.py` handover states; reward = progress along heading − sideways), `train.py`, `export.py` (→ `model/{pick,throw}/policy.{json,bin}` + `test.json`), `eval_mjx.py`, `job.sh`. The handover rule in `collect_grasps.py` must match `HANDOVER` in `panda-env.js`.

```bash
cd robotarm && npm install                  # MuJoCo for Node (tools only)
node tools/eval.mjs --throws 400            # wasm: handovers, throw distances, angle off the arrow
```

Training on Nitro (code in `~/play/robotarm`, venv `.venv-jax011-cu13-braxmain-mj311`, outputs `/mnt/c/w/robotarm`): write the settings to `jobs/current.env` and start `job.sh` with `C:\w\gns\launch.ps1 -Job ../robotarm/job.sh -TaskName RobotArm`. Shipped: pick = `live1` (`TASK=live POLICY=256,256,128`, 131M steps) at 124.5M; grasps from `collect_grasps.py` on it; throw = `throw1` (`TASK=throw DISCOUNTING=0.99`, 123M) → `throw2` (`LATERAL=5 LEARNING_RATE=0.0003`, restored, 66M) → `throw3` (same, 5 cm grasps) at 24.6M. Pick checkpoints by `tools/eval.mjs` on 1,200 rounds, not by the training reward. On wasm the final pair throws 1.90 m on average (MJX: 2.05 m); most of the gap is fumbles right after the handover.

## Air Hockey (`/airhockey/`)

Human vs a policy trained on Nitro with JAX (~600k steps/s): DAgger clone of a scripted expert, then PPO league self-play (PFSP snapshot pool, exploiters, scripted bots with human reaction delays). Details, commands and findings are in `airhockey/CLAUDE.md`.

- Physics in `environment.js` was rewritten 2026-10-08 to be physical (puck reflects off paddles, low friction, substeps, fixed 60 Hz in `game.js`); `training/hockey.py` mirrors it and `training/parity.mjs` + `parity.py` must print PASS after any physics change.
- `ppo_agent.js` is a pure-JS MLP reading `model/policy.bin` (no ONNX runtime).

## Army Ant Bridge (`/ant-bridge/`)

*Eciton hamatum* cross a forked twig and build a living bridge that slides into the gap (Reid et al. 2015 PNAS, Garnier et al. 2013, Lutz et al. 2021). No bridge logic anywhere: three per-ant rules in `sim.js` (walk the shortest way over footing; hold when footing is poor and lock if walked over, less on sagging footing; leave when traffic over you drops, never while others hang from you).

- `sim.js` is shared by the page and the Node tools: 1.25 mm footing grid, Dijkstra path fields every 0.4 s, bridge ants as two-particle PBD bodies with leg constraints. `render.js` (instanced ants, leg IK, half-res gather DOF + ACES), `ant-model.js` (procedural worker), `main.js`.
- Calibrated against Reid's Fig. 2 (distance moved vs angle and traffic) by sweeps; the article's "Measured" table is `node tools/sweep.mjs --angles 12,20,40,60 --traffics 50,100,200,300 --seeds 4 --minutes 30`. Re-run it after changing any parameter in `PARAMS` and update the table.
- Joining must only come from walking off the bridge's edge (tail on bridge ants, centre ≥ `barkMargin` from bark) or spanning a bark gap; any looser rule grows ribbons of ants along the tines. `tools/snap.mjs` draws top-down PNGs for checking this by eye.
- Testing: a background Chrome tab pauses requestAnimationFrame; `antBridge.advance(seconds)` in the console steps the sim and renders. Python's http.server lets Chrome cache modules, so serve with no-cache headers.

```bash
cd ant-bridge
node tools/run.mjs --angle 20 --traffic 200 --minutes 30 [--stop 10]   # one run; --stop times how long the bridge takes to come apart
node tools/sweep.mjs --angles 12,20,40,60 --traffics 100,200 --seeds 3 --minutes 20 [--params '{"lockChance":0.5}']
node tools/snap.mjs --angle 40 --at 60,300,900 --out /tmp/snap
```

## Copper Dreams (`/copper/`)

Amiga-style demo, 104 s loop: 13 parts (intro, logo, copper bars + sine scroller + meters, plasma, rotozoomer, tunnel, moiré, vector balls, twister, glenz over a checker floor, Kefrens bars, dot tunnel + greetings, outro) on a 320 x 256 software frame buffer cut to 12-bit colour. No assets, no libraries.

- `music.js`: a small tracker. Instruments are synthesized as 8-bit samples, the song is written with helpers (`buildSong`: 60 bars, 7 voices, 138 BPM), and `renderSong` mixes it once into a stereo buffer and returns every note start as an event.
- `effects.js` (no DOM, shared with the tool): each part is a function of song time; `PARTS` maps parts to 4-bar patterns. `sync` turns the note events into `kick`, `snare` and the meters. `main.js`: canvas at whole device pixels, audio, keys; time is the audio clock.
- Nobody has listened to the tune in a check: levels are measured, the notes are not judged.

```bash
cd copper && node tools/sheet.mjs /tmp/sheet.bmp 3.2   # one frame per pattern + the title, and the tune's levels
```

Testing: `copper.show(seconds)` in the console draws one frame without music.

## Path Tracer (`/pathtracer/`)

WebGPU path tracer: one WGSL megakernel (`trace.wgsl`) over per-mesh BVHs built in a worker (`bvh.js`, `mesh.js`), placed by instances (`assemble.js`).

**GPU safety:** a shader loop that never ends hangs the whole Mac, not just the tab. On 2026-10-02 a bad BVH froze WindowServer and caused a kernel panic. Before testing any change to `trace.wgsl`, `bvh.js`, `assemble.js` or scene geometry in a browser:
```bash
node pathtracer/tools/check_scenes.mjs   # builds every scene, validates buffers, measures worst traversal
```
`validateScene` in `assemble.js` must keep rejecting trees where an inner child doesn't come after its parent. Keep every shader loop bounded (traversal has a 2048-step cap; real rays need < 300).

- `denoise.wgsl`: edge-aware à-trous filter (normal, depth, material, brightness vs noise) on the first-hit guide that `trace.wgsl` stores next to each pixel's sum; it only shows while there are few samples (dragging) and fades out by 256. The trace pass is at WebGPU's default 8 storage buffers, which is why the guide shares the accumulation buffer.
- Meshes: `tools/pack_mesh.py` packs Stanford PLY scans into gzipped `model/*.mesh`
- `tools/compare.html`: benchmark against three-gpu-pathtracer (dev only, loads it from a CDN)
- In the console, `pathtracer.run(n)` renders n frames even when the tab is in the background

## Drone Racing (`/drone-racing/`)

The pure-RL racing quad from `../mjx-rl-experiments/drone/racing` (RealFlight Tempest v7 plant, checkpoint `gen-all5-seg3` 159M, which flew 20/20 on RealFlight's Flight School) laps five UZH courses on a photographed airfield, with a RealFlight-style radio overlay, telemetry and synthesized motor sound. RealFlight's own assets are proprietary, so the field (Poly Haven `derelict_airfield_01`, CC0), radio and sound are recreations.

- `sim.js` is a JS port of `RingRace` in qualification mode (shared by page and tools): MuJoCo Euler free body at 4 ms, rate loop on a filtered gyro, attitude-priority mixer, motor lag, inflow/airspeed thrust loss, swept-sphere ring strikes, the 204-value observation with the detector dropout model. The MJX body uses the MJCF inertia (0.0025, 0.0021, 0.0043); the config's fitted `nominal_inertia_diag_kg_m2` never reaches the rigid body, so the port doesn't use it either.
- `flight.js`: scripted ferry (takeoff from a pad under the staging point, launch to the trained handoff 2.5 m before gate 0 at 2.7 m/s), then the policy laps until a crash (`course.laps = Infinity`; the policy sees no lap counter). Open Multistory is closed from its finish plane back to gate 0 (extrapolation, 0 crashes in 100 laps). Split-S is Multistory's geometry and isn't exported.
- `render.js`: the panorama is projected from the pilot's eye (`EYE_HEIGHT` in `layout.js`) onto the ground, walls and a sky dome, so the pilot view is exactly the photo and the other cameras get parallax. The walls stand where hedges, reeds and tree lines meet the ground (`PHOTO_WALLS`, distances read off the panorama by column), pushed back behind the course; their sky is cut out by color. The free camera stays inside the walls and below 6 m (above that the photo's grass smears), and far ground is blurred sideways when the camera is away from the pilot; sun light placed at the photo's sun (u 0.6035, 18.6°); a second near-zero-intensity sun carries a tight shadow map that follows the drone. `layout.js` puts the pilot behind the pad.
- The view fills the window; `controls.js` turns drags, pinches, the wheel and WASD/QE into camera moves. Grabbing the view from Pilot or FPV switches to the free camera from the current view; in Chase, dragging circles the drone. The article is in the "How it works" panel.
- `audio.js`: one oscillator per motor at its rotation rate (rpm from thrust, k = 1.682e-8 N/rpm²) with blade-pass/electrical harmonics; band levels were tuned against an onboard recording (Commons "The Sound of Drone Racing", CC BY 3.0) with an OfflineAudioContext.
- `tools/export.py` (needs a JAX/MJX/Brax venv and the mjx-rl-experiments checkout) writes `model/policy.{json,bin}`, `model/track.json` and `model/test.json` (MJX reference episodes).

```bash
cd drone-racing
python tools/export.py ../../mjx-rl-experiments <params_step_000158597120> model   # checkpoint + .contract.json from Nitro
node tools/parity.mjs        # JS vs MJX: teacher-forced ticks + closed loop; must print PASS after any sim.js change
node tools/eval.mjs --flights 10 --laps 10   # takeoff → handoff → laps; numbers in the article's "Measured"
```

Testing: a background Chrome tab pauses requestAnimationFrame; `droneRacing.run(seconds)` in the console steps and draws.

## Concept Dictionary (`/concepts/`)

Distill-style article around an explorer of 6,132 concepts that a TopK sparse autoencoder found in the last block (`layer4.2`) of Lucid's robust ResNet-50 (`../lucid/robust-resnet.js`, `../lucid/robust-resnet50/`). A photo's concepts, their exact contributions to the top class and to its lead over any other top-5 class (layer4.2 feeds average pooling and the classifier, so contribution = mean activation × decoder row · classifier column × scale; for a lead, the difference of two columns), examples, renders, and painting a concept into the photo. The picked concept is shown without darkening the photo: a contour at half its peak, color fading outside.

- `sae.js`: the dictionary. Only the encoder's matrix product runs on the GPU; top-k, contributions, class weights and neighbours are sparse/CPU (`model/`: int8 weights with one scale per concept). `painter.js`: painting = Adam on a Lucid-style Fourier delta added under the brush (raw-pixel steps leave rainbow fringes), ~40 ms/step on WebGPU. `app.js`: the explorer.
- `data/concepts.json` (frequency, best activation, top-20 classes, example pool images at full/half/a fifth of best), `data/names.json` (names written by Claude subagents from contact sheets of render + 6 spotlighted examples, graded clear/mixed/unclear), `data/pool.json` + `pool/` (6,106 ImageNet val crops picked so 98.6% of concepts get 6 examples at ≥ half their best; Eli confirmed ImageNet crops may be hosted), `renders/` (direction × cos³, 128 steps).
- `training/` runs on Nitro (`~/play/sae`, venv `~/play/torch-venv`, `job.sh` via `launch.ps1 -Job ../sae/job.sh -TaskName SAE`): `prep.py` (HF ImageNet parquet → 256 crops), `train.py` (run2: `--data train --layers layer4.1:16384,layer4.2:16384 --epochs 10 --lr 2.8e-4`, k 32), `mine.py`, `render.py run2 all:layer4.2:1e-4 0 dircos`, `codes.py`, `pool_stats.py` + `pool_cover.py`, `export_app.py` (CPU only; writes `model/`, `data/`, `pool/`, `renders/`, `tools/test/`), `pool_codes.py` + `tools/make_sheets.py` for naming sheets.
- Half of run2's 16,384 latents died; keeping those with validation frequency > 1e-4 loses nothing (`subset.py`). layer4.2: FVU 0.252, spliced top-1 61.4% vs 64.1%, int8 changes 1.25% of top-k picks.

```bash
cd concepts/tools && npm install && node parity.js ../.. 2   # tfjs CPU vs PyTorch references; must match top-5 and top-10 concepts
```

Testing: open `tools/parity.html` for the WebGPU check. Keep the tab in front: in a background Chrome tab WebGPU work never runs and pages hang with nothing on the GPU. `window.conceptsApp` exposes state; `analyze()`, `select(j)`, `drawPhoto()` are globals.

## Brownian Motion (`/brownian/`)

Distill-style article around a 2D molecular dynamics liquid on WebGPU: ~14,000 WCA discs (density 0.7, T = 1, dt = 0.005 τ) and five beads (radius 4σ, mass 35 = the liquid they displace). No random numbers after the initial state; the beads' jiggle comes only from collisions. Draggable beads, Perrin-style trails, live mean squared displacement chart, equipartition readouts.

- `sim.js` is shared by the page and the Node tools: two dispatches per step (molecules: cell-grid forces, leapfrog, insert into the next grid; beads: one workgroup each + the thermostat sums). Positions/state double-buffered, grid triple-buffered (count + 7 slots per cell). Weak Berendsen thermostat (τ_T = 20) relative to the liquid's mean flow; any force on a bead (drag spring, `pull`) is pushed back on the liquid so momentum stays zero. Bead records go to a GPU ring buffer that the page reads back each frame.
- `render.js` draws discs straight from the GPU buffers (4 periodic images per disc); `main.js` page, readback, trails, dragging, adaptive steps per frame; `analysis.js` multiple-tau MSD; `chart.js`.
- Bead size matters: radius 10σ beads in 2D keep their velocity for hundreds of τ (2D long-time tail), paths look like smooth drifting. Radius 3–5σ gives step correlation ~0.1 at 300 τ.
- GPU safety: every shader loop has a fixed bound (see `pathtracer` note); run `node tools/check.mjs` after any change to `sim.js`.

```bash
cd brownian && npm install                # Dawn WebGPU for Node (tools only; keep the GPU object referenced or Dawn segfaults)
node tools/check.mjs                       # GPU vs double-precision CPU step, energy, momentum, grid overflow; speed
node tools/measure.mjs --a 4 --L 160,100 --beads 5 --time 4000    # MSD, VACF, step correlation of Perrin paths
node tools/einstein.mjs --free 50000 --pulls 20 --force 0.5        # D from jiggling, γ from pulling: D·γ vs kT (article numbers)
```

Testing: a hidden Chrome tab pauses requestAnimationFrame; `brownian.advance(τ)` steps and draws, `brownian.colors({...})` tries a palette.

## Concept Steering (`/concept-steering/`)

Gemma 3 270M (base) reads a passage; the Gemma Scope 2 layer-12 16k sparse autoencoder lists the concepts it lights up (ranked by mean act/best over the passage, 1e-6 < freq < 1e-2); pinned concepts are added at layer 12 (every position but `<bos>`) to write a new completion, next to the same random draw unsteered. Everything runs in the browser on WebGPU.

- `gemma.js`: own forward pass (int8 weights with one scale per row, fp32 activations: the residual reaches ~15,000, past fp16), steered + unsteered rows batched, sequences capped at 512 tokens so sliding windows never slide. Every shader loop is bounded (see the `pathtracer` note). `tokenizer.js`: Gemma's BPE from `data/vocab.json` + `data/merges.bin`. `worker.js`: loading (Cache Storage), reading, exact top-p sampling on shared uniforms; markup tokens are never sampled; after each write it re-reads both continuations unsteered (`scored`) so the page can color where the pinned concepts fire. `app.js`: the page (Distill-style article around one figure).
- Weights live on Hugging Face (`elichen77/gemma-3-270m-scope-steering-int8`, public, pinned to a commit in `worker.js`), not on Pages; `model/` is gitignored. Labels in `data/names.json` are Neuronpedia's automatic explanations (S3 export `v1/gemma-3-270m/12-gemmascope-2-res-16k/explanations/`).
- Strength: measured on Nitro for all 14,983 live concepts at 0.5-4x best on 4 prompts (two seeds pooled). The slider multiplies each concept's own 1x: the smallest strength where it clearly shows up in the output (presence on re-read +0.08) with judge PPL <= 3x unsteered and distinct-3 >= 0.8 (`tools/defaults.py`). Only 1,095 concepts (7%) get there; the rest recognize a topic but steering them never writes about it (tested to 13x: junk repetition), so the page fades them and gives them no pin. `data/stats.bin` = best, freq, strength (x best; 0 = dead), presence lift at 1x (0 = not pinnable). The fluency-limit table (largest strength with PPL <= 1.5x, distinct-3 >= 0.9) is the input; 1x there was too weak (cats appear only above it).
- A PyTorch steering hook must also add to the generated tokens: with the KV cache they arrive one at a time, so `h[:, 1:]` only steers the prompt.

```bash
cd concept-steering
python3 tools/export.py <strength table.json> <texts.json>   # model/, data/, tools/test/ref.json
python3 tools/defaults.py <strength table.json> <calib dirs...>  # 1x per concept into data/stats.bin
cd tools && npm install && node check-tokenizer.mjs && node parity.mjs   # must print PASS (Dawn WebGPU vs PyTorch)
```

Testing: a hidden Chrome tab throttles the worker (~10x slower sampling); time it in a visible tab. `window.steeringApp` exposes state and the worker.

## Grand Prix (`/grand-prix/`)

Race a neural network around 22 TUM circuits (the 22 training tracks of `../mjx-rl-experiments/racecar`), same car and physics for both; ghost cars (the policy has never seen another car), rolling start, 1/3/5 laps; "Watch the AI" runs the race with your car hidden (`Race` option `watch`). Full-window three.js scene. Palette A: sampled from a Commons photo of a Lotus 72 (JPS) beside a McLaren M19. The old `/racer/` demo is separate and stays.

- `sim.js` (shared by page and tools): JS port of the repo's `MultiTrackRaceCar` (track state, the 73-input observation, failure rules) on the **load-sensitive plant** of `training/plant.py`, plus the policy MLP. `race.js` race logic and your input aids, `input.js` keyboard/gamepad/touch, `scene.js` circuit builder (TUM centerline + widths), `render.js` cameras, `car-model.js`, `audio.js`, `main.js` (picker, HUD, palettes `PALETTES` + `grandPrix.colors('B')`).
- **The plant was changed on purpose (2026-10-22).** The repo's tires had grip and cornering stiffness exactly proportional to load, so braking at speed made the car unstable (0.002 rad steer spun it at 300 km/h). `training/plant.py`: load-sensitive grip, Pacejka-saturating stiffness, ~5-6° peak slip, brake force limited by tire capacity, 60% front bias. `plant.use()` patches `racecar.env.integrate` so the repo env runs on it. `python training/check_plant.py` compares old vs new figures.
- **Policy:** DAgger (`training/dagger.py`) from a path-following teacher (`training/teacher.py`: curvature feedforward + heading/Stanley/yaw-damping steering, gains grid-searched; pedal tracking `training/speed_profile.py`'s minimum-time profile at 0.9 corner speed, throttle capped by `plant.throttle_limit`). Started from the repo's `fastest_racer.params`; 16 rounds, ~20 min on Nitro: 22/22, 1,887 s (teacher 1,886 s; repo policy on this plant 2,211 s; full-limit QSS 1,736 s nominal / 1,740.3 s drag-corrected on IMS). Then **ES** (`training/es.py`: antithetic, 64 pairs, σ 0.002, Adam 5e-4, centered ranks; 44 laps = rolling + one perturbed start per circuit) for 300 gens → 1,792 s, then 600 more with σ shrinking 0.002 → 0.0008 (es2): 1,774.12 s at gen 450 (`es2/es_gen_0450`, sha256 `ee01ee8b...`), 660/660 random starts, but high 25 Hz steering chatter (mean `|Δsteer|` 0.1322), tight margin (`-0.120 m` at Nürburgring, 3 cm from DNF), and 70/88 mid-track 18 m/s rejoins. **2026-11-28 Colab refinement** (`training/f1_sim.py` bit-exact AD-safe JAX sim): first **truncated-decay BPTT** (`training/bptt.py` on TPU v5e-1: custom-VJP per-step carry gradient decay γ=0.988, local time-equivalent progress `ds/(u_ref·DT)`, soft-hinge safety barriers summed over time, hard-mined corners + trail-braking oversteer + 18 m/s rejoins) smoothed the brittle basin (`jit` 0.070, 88/88 rejoins, `+0.07 m` margin), then **multi-lap turbo ES** (`training/es_turbo.py` on L4 GPU: 128 pairs × 88 packed trajectories/cand = 22 rolling + 22 flying-entry + 22 random + 22 rejoins in one 5,500-tick scan, TF32 screen + FP32 full gating) for 90 gens (~30 min) pushed every metric simultaneously: **1,769.78 s** rolling Lap 1 (**faster on 22/22 circuits**, -4.34 s), **1,758.24 s** flying Lap 2 (-4.72 s), **0 crashes in 5 laps**, **660/660** random starts (mean 80.44 s), **88/88** 18 m/s rejoins, worst 5-lap margin **`+0.082 m`** (Oschersleben; +20 cm safer), mean `|Δsteer|` **`0.0845`** (-36%, below actuator limit), and completes unseen held-out Brands Hatch (2/2 laps, 62.2/61.9 s). Shipped: `bptt_es_gen_0090` (sha256 `9cc1a5cc...`), hosted on Hugging Face `elichen77/personal-site-models` (pinned in `main.js`; `policy.bin`, `policy.json`, `tracks.json`, `tracks/*.bin` are gitignored).
- What failed (don't retry blindly): PPO with progress reward from the repo policy (old and new plant), PPO with reference starts on the repo's CEM laps, BC on CEM laps (never brakes), DAgger around CEM laps (jittery at-the-limit labels), a geometric teacher with untuned gains (oscillates; also NaN from `sqrt` of a fused negative), running ES directly from brittle `es2_gen_0450` without BPTT smoothing first (Gaussian smoothing retreats from cliff edges), and unshared-weight ES on TPU v5e-1 (stalls; use TPU v5e-1 for shared-weight BPTT and L4 GPU for ES).
- Your car only gets input aids: a full key = 95% of the steering for the most steady cornering at that speed (`CORNERING` in sim.js, from `node tools/corner-table.mjs`; re-run after plant changes), a brake that leaves the grip the steering asks for (`brakeLimit`, friction circle: trail braking; a steering cut under braking blocked it), traction control, counter-steer beyond 0.1 rad of slip (`COUNTER`). `node tools/turning.mjs` compares key vs AI cornering g by speed (keys now match); `node tools/keyboard.mjs` counts spins for a scripted key driver (7 with aids, 861 without).

```bash
cd grand-prix
python tools/export.py ../../mjx-rl-experiments <params> model   # needs a JAX/Brax venv; weights, tracks, reference laps
node tools/parity.mjs        # JS vs JAX on all 22: must print PASS after any sim.js / plant change
node tools/eval.mjs --laps 3 # lap times, top speed, crashes in JS
node tools/robust.mjs        # laps from unseen random starts
node tools/keyboard.mjs      # scripted keyboard driver, aids on/off
```

Training on Nitro (code in `~/play/grand-prix`, outputs `/mnt/c/w/grand_prix/<run>`, `base.params` = repo policy): `python training/speed_profile.py --scale 0.9` (slow, pure Python) → `teacher_job.sh` (gain search) → `dagger_job.sh` → `es_job.sh`.

## Two Hours of Atari (`/atari/`)

BBF (Schwarzer et al. 2023, `configs/BBF.gin`: replay ratio 64 = 2 updates per move) trained on Atari 100k (100,000 moves = 1 h 51 min of play, about the 2 hours of practice behind DQN's human scores) for Space Invaders, Ms. Pac-Man, Q*bert and Kung-Fu Master, one seed each; Ms. Pac-Man trained on to 400k moves (the curve marks where the tester's practice ends). The page is an arcade cabinet: the wasm ALE (`@farama/ale-wasm` 0.12.0 in `vendor/`, with its ROMs) plays each game with the policy at any 10k-move snapshot (practice lever); the article is in the Menu dialog, in Simplified Technical English.

- `game.js` (ALE + Dopamine's preprocessing: frame skip 4, max-pool, INTER_AREA 84×84 in `preprocess.js`, 4-frame stack, life loss clears the stack, 0-29 no-ops), `policy.js` (BBF's network in tfjs from int8 dense / f16 conv weights), `app.js` (page, curve, sound, `atari.evaluate(n, seed)`).
- Weights live on Hugging Face (`elichen77/bbf-atari100k-tfjs`, pinned to a commit in `MODEL` in `app.js`; re-pin after each `hf upload`), not on Pages; `model/` is gitignored. int4 lost 1.5-4k points late in training, so it is int8.
- `data/manifest.json`: per game the paper's 14-seed RR2 numbers, human/random, our run's final (BBF's own 100-game evaluation), and each snapshot's score over 20 games (`eval_ref.py` on Nitro's CPU). The page opens each game on its best-scoring snapshot.
- Sound: ALE's SDL audio through WebAudio. SDL asks for a 64-sample ScriptProcessor (browsers need ≥ 256) and ~3% of slices come back as garbage, so `app.js` shims `createScriptProcessor`. SDL opens audio once per wasm module, so each game on screen gets a new module (~6 ms); dispose the old `Game` first. Sound does not change emulation.

```bash
cd atari/tools && npm install
node parity.mjs            # wasm ALE vs native ale-py (parity_ref.py): every frame's screen, RAM, reward, lives
node game_check.mjs        # game.js vs Dopamine's AtariPreprocessing (game_ref.py)
node resize_check.mjs      # preprocess.js vs cv2 INTER_AREA (test data from resize_ref.py, gitignored)
node policy_check.mjs ../model/<game>/<step>   # tfjs vs JAX on the exported weights: must print PASS
```

Training on Nitro (BBF checkout + shims in `~/play/bbf/work`, venv `~/play/bbf/.venv`, outputs `/mnt/c/w/bbf/<run>`): add `<run> <Game> <seed> 100000` to `~/play/bbf/queue.txt` (runs: spaceinvaders, mspacman2, qbert, kungfu; `mspacman400k` = seed 1 for 400k moves) and start `job2.sh` with `C:\w\gns\launch.ps1 -Job ../bbf/job2.sh -TaskName BBF`. One run at a time (two at once run ~4x slower each); ~6 h per game on the RTX 5050. `tools/follow.sh` fetches snapshots as they appear (`fetch.sh` exports on Nitro, then copies), `evals.sh`/`evalq.sh` score them on Nitro. Results: Space Invaders 842 (paper 944, 435-1,497), Ms. Pac-Man: the page shows `mspacman400k` (seed 1 again, 400k moves, replay capacity 400k; 2,000 in 20 games at 100k, 2,527 in 100 games at 400k; snapshots every 10k to 100k, then every 50k). Other 100k runs: seed 1 1,258, seed 2 2,053; the same seed does not repeat on the GPU, Q*bert 4,711 (451-4,719), Kung-Fu Master 14,770 (10,532-26,806).

## BAAIWorm, live (`/worm-sim/`)

BAAIWorm (Zhao et al. 2024, github.com/Jessie940611/BAAIWorm) running in the browser: its 136-neuron multicompartment circuit and its SoftCon FEM body, both re-implemented in Rust (`engine/`, compiled to `engine.wasm`) and checked against the original's recorded data. Rebuilt 2026-10-29; it replaced a replay of recorded WetNet output on a fake body.

- `engine/src/brain.rs`: NEURON's fixed-step backward Euler (secondorder 0) on 24,496 nodes (23,848 segments + zero-area section ends), Hines solve per cell, 5/3 ms. Channels transcribed from `eworm/components/mechanism/modfile` with NEURON's reading of their units (gbar in S/cm², ek = -77 only for kqt3, the rest hard-coded). Nodes are re-ordered by depth so cells interleave (2x faster); zero-gbar channels are skipped.
- `engine/src/body.rs`: SoftCon projective dynamics (`Metaworm/sim/fem`): corotated tets (μ vol, plus ν μ vol volume term), 4,558 fiber constraints (target stretch 1 - a), per-triangle drag + lift, 1/240 s, ≤ 50 iterations, stops at ‖Δx‖/3n < 5e-7 keeping the previous iterate. One scalar 984×984 envelope Cholesky (vertices sorted along the body) solved for x, y, z.
- `engine/src/worm.rs`: the loop of `worm_in_env.py` ("fc"): 60 neural steps, mean of 80 motor somas @ 80×96 readout, muscle = clip((x+80)/100, 0, 0.8), 8 body steps. The page plays the recorded 2 s sensory cycle ("offline", BAAIWorm's own demo), input k = cycle[(k-1) % 20] as in `worm_in_env.py`. No warm-up: like BAAIWorm, it starts at v = -65 and the head swings round in the first half second.
- **The page crawls on agar and seeks food (ours, 2026-10-29), not BAAIWorm's swimming.** `Worm::body_steps` = 24 (100 ms of body per 100 ms of brain; BAAIWorm's 8 runs the body 3x too fast and its 1.5 Hz gait is the 2 s input cycle at that speed), `Body::set_agar` (resistive-force drag inside the PD solve, c_t 0.003 / c_n 0.09, plus a pull onto the plate plane), `Body::balance_muscles` (SoftCon's quadrants differ by up to 20% per segment → circling). The page and `seek` use `model/body_sym.bin` from `tools/make_body.py` (one quadrant of a structured tube mirrored twice: exactly D-V and L-R symmetric, 1,008 vertices, section radii envelope SoftCon's outline +5% so the skin fits; its muscles at ±45°/±135° on BAAIWorm's segment ends); `model/body.bin` stays SoftCon's for the parity tools. Regenerate neurons.bin and skin.bin after changing it (export_neurons on body_sym; export_skin body_sym.bin skin.bin body.bin). `behavior.rs` sits between the brain's muscles and the body: pirouettes at Iino & Yoshida's fitted rate (dC/dt in mM, 2-6 mM Gaussian hill σ 1 cm), reversal = gait mirrored head-to-tail, omega = ventral bias; weathervane gain fit to 12.7 °/mm per mM/mm in a planar gradient (`P_PLANE=±0.2`, turns and wander off, first 60 s, half the difference of the two sides; regressions on hill trials are biased by where the worm goes) and OU wander to SD 32 °/mm (`seek_stats.py`); `straighten` = 0 on body_sym (SoftCon's mesh needed 0.015; check with `tools/turning.py` after any body change). `GAIT_TRIM` must match the brain (`seek` asserts it). The brain worker warms up 30 steps (the start from -65 mV swings the head 130° and makes trials diverge); the body fades muscles in over 1 s. Validation = Pierce-Shimomura 1999's assay: start 22 mm from the peak, 20 min, share reaching the 5 mm zone (`seek` + `seek_stats.py`, runs on the office Mac mini via ssh `macmini`, ~/worm, tmux).
- The page draws `model/skin.bin` (`tools/export_skin.py`: smooth cuticle tube + pharynx, grinder, intestine, eggs; each vertex embedded in a rest tet like the neurons, extrapolated a little), brightfield shading in `main.js` (`SKIN` colors); the Neurons button switches to the old see-through body with the circuit. Re-export it after any change to body_sym.bin. Python's http.server lets Chrome cache model/*.bin: use a fresh headless profile after regenerating them.
- `worker.js` runs the body paced to real time and starts `brain-worker.js`, which runs the brain up to 8 control steps ahead (the recorded input never depends on the body, so results equal the serial loop); `main.js` draws the body, every compartment as a line (embedded in the rest mesh by `tools/export_neurons.py`), muscles, raster; palettes A-D sampled from Commons photos, `wormSim.colors('A')`, `?palette=`.
- **Checked against BAAIWorm's own code** (Eli allowed running it on 2026-10-29): `tools/original/` builds its SoftCon body (`Metaworm/sim`, Eigen only) into a headless pybind11 `interact` module (same functions as `Metaworm/interact/interact.cpp`, plus `tick()` = the MC_C302 branch of `SimulationWindow::Timer`), and `run.py` drives its unmodified `WormInEnv` (NEURON 9, `nrnivmodl` on its modfiles; numpy-1.x aliases shimmed in run.py). Offline, 20 s from the same start, every step: muscles within 6e-5, body within 1.4e-7 (any vertex) when fed its muscles, whole loop within 0.02 units (any vertex; body is 0.63 long) for 10 s, then the brain differences grow. Input cycle = BAAIWorm's float32 values, not rounded.
- Online chemotaxis (head concentration → current clamp, `Worm::set_food`; first smell is taken at the body origin, as BAAIWorm does) matches BAAIWorm's loop for ~0.7 s, then diverges (the 11-step min/max normalization amplifies 1e-6 differences). It is not on the page because it does not seek food, in BAAIWorm's own code either. "Farther in 10/10" was a biased metric (any straight swimmer ends far away); the control is own food vs other runs' food: original 9.43 vs 9.25 (10 runs), ours 9.02 vs 8.66 over 100 runs (slight drift away after 40 s, none before). Root cause: the min/max-of-11 normalization is exactly invariant to the sign and size of the approach rate (checked with their function: toward vs away identical to 3e-14), all 15 sensors get the same current, and both readouts are ridge fits to one forward gait (`pre_interaction.py`). Their teaching start (`step_init` + `output/test.npy`, unused as shipped; `step()` crashes after it, fixed in run.py) for 10 or 33 s changes nothing. A sign-keeping input (`-0.03 + 2.5Δ`) degrades the gait (2-3 units in 60 s) and steers at most weakly. The paper shows one closed-loop run, no trials (Fig. 5, Supp. Videos 1-2); the six-worm script hand-places a target per worm. Lesion sliders scale all synapses / gap junctions (0% = all of that kind gone; the paper's `abstract2detailed_remove` is referenced in a comment but not in the published repo). Over 60 s: intact 0.19 units/s forward; GJ 50% 0.01; SYN 0% drifts backward at 0.03.
- **Circuit crawl research (offline, not on the page; started 2026-10-30):** `circuit.rs` replaces the fitted readout with the anatomy: each motor neuron drives only its NMJ muscles (`model/nmj.bin` from `tools/export_nmj.py`, BAAIWorm's own unused spreadsheets; D class inhibitory) and proprioceptive neurons get a current from the bend (Wen et al. 2012). `bin/es.rs` tunes its per-class parameters by ES (doc comment lists the switches: `V3=1` score, `SHUFFLE=rewire|sign` wiring controls, `ABLATE=`/`AGAR=`/`WATER=` held-out tests, `INSPECT=` dumps). `Worm::circuit` is `None` on the page, so engine.wasm behaves as before. On Nitro (bash) use `env GROUPS=0`: `GROUPS` is a bash special variable and is silently dropped. Results and run notes are kept outside the repo until the preprint (Claude memory `worm-food-seeking-research`, `~/code/tmp/wormwork/research-2026-11`).
- The site's own exports still read BAAIWorm's `.pkl` files with `tools/safe_pickle.py` (classes stubbed). NEURON (pip) computes segment areas/axial resistances in `tools/extract_geom.py` from hoc text parsed there.

```bash
# regenerate model/ from a BAAIWorm checkout (pip install neuron numpy scipy)
python tools/extract_geom.py <BAAIWorm> geom.json && python tools/export_brain.py geom.json model
python tools/export_body.py <BAAIWorm> model/body.bin && python tools/export_neurons.py geom.json model/body.bin model/neurons.bin
python tools/make_body.py model model/body_sym.bin           # the page's symmetric body (+ body_sym_muscles.bin)
python tools/export_neurons.py geom.json model/body_sym.bin model/neurons.bin && python tools/export_skin.py model/body_sym.bin model/skin.bin model/body.bin
python tools/export_refs.py <BAAIWorm> model <ref dir>       # readouts + reference data (ref dir not committed)
cd engine && ./build.sh                                     # engine.wasm (rustup target add wasm32-unknown-unknown)
cargo run --release --bin brain_parity ../model <ref>      # vs NEURON's recorded motor neurons: must print PASS
cargo run --release --bin body_check ../model <ref>        # SoftCon's recorded muscles → speed vs its recorded states
cargo run --release --bin loop_run ../model offline 20     # closed loop; GJ=0.5 / SYN=0 for lesions
node tools/bench.mjs 5 [agar]                               # wasm speed (agar: ~3.7x real time body, 6x brain on M4)
cargo run --release --bin seek ../model 1200 13.86 <angle> <seed> out.csv   # one food-seeking trial on agar (P_* = behavior params, P_C_PEAK=0 control)
python tools/seek_stats.py 13.86 out_*.csv                  # reach %, weathervane slope, curving SD, turn rate by dC/dt
python tools/tracks.py tracks.png out_*.csv --food=13.86,<angle>  # FPS=10 python tools/kinematics.py <CENTER file> for gait
# BAAIWorm's own loop (venv: neuron numpy scipy xlrd==1.2.0 pymp-pypi networkx tqdm torch pybind11 pandas seaborn; brew eigen)
(cd <BAAIWorm>/eworm/components/mechanism && nrnivmodl modfile)
cmake -S tools/original -B <build> -DBAAIWORM=<BAAIWorm> -DPython_EXECUTABLE=<venv python> && cmake --build <build>
BAAIWORM=<BAAIWorm> INTERACT=<build> python tools/original/run.py offline 600 ref.npz   # ~6x slower than real time
DUMP=m.txt DUMPX=x.bin cargo run --release --bin loop_run ../model offline 20 && python tools/original/compare.py ref.npz x.bin m.txt
BAAIWORM=<BAAIWorm> PY=<venv python> python tools/original/sweep.py out && python tools/original/summary.py out   # chemotaxis, both (INIT=300: teaching start; ONLY_REF=1)
```

Testing: a tab under the Chrome extension's debugger runs wasm slowly; measure speed in a normal tab or in headless Chrome (`puppeteer-core`, own profile, `--use-angle=metal`). On 2026-10-29 the automated tab lost its WebGL context twice after many reloads + screenshots and Chrome then blocked WebGL for that origin until restart; the same Restart sequence never lost context in headless Metal or SwiftShader. `?report` makes the page GET `/report?...` with its speed for a local test server.

## A Fly's Day (`/fly-brain/`)

**Look (2026-11-01):** should feel like attending an exhibit, not imitate one (no glass cases or labels), and bright, no dark rooms (Eli). The world is fixed full-window; `.room` sections of the article scroll over it with open floor between; `body[data-room]` makes the brain step forward; the fly shifts aside via `FlyView.shift`; the wheel scrolls, zoom is buttons or ctrl + wheel. Ink is neutral; the wood is the only brown. Connectome (Eli: should look like FlyWire): real BANC skeletons drawn as instanced quads in `main.js` (`buildWires`), each neuron its own hue from its index; about 4% visible at rest (`uShow`), the rest appear when they fire; spike times are in a texture so all branches read them. `flyWorld.wire` holds the uniforms. 10,071 cells in `model/skeletons.bin` (4.7 MB, 790k segments): `tools/pick_skeletons.py`, download `urls.txt` from `gs://lee-lab_brain-and-nerve-cord-fly-connectome/compiled_data/banc_888/banc_banc_space_swc` (public over https; 5.6 GB; use this folder, `neuron_skeletons.zip` is older and lacks the giant fiber), then `tools/export_skeletons.py picked.json <dir> model/skeletons.bin 12 2`. Cells with no skeleton (P9 right, oDN1 left, DNp03 right) flash as dots.

**One page only (Eli, 2026-10-30).** The Whole Fly Brain and The Fly That Dodges pages were merged into this one and deleted; new fly work extends this page, it does not add a page. Last commit with the old pages: `80772509` (`forage.js`, `dodge.js`, `tools/forage.mjs`, `tools/dodge.mjs`, buttons for the paper's experiments). Layout: `index.html main.js worker.js day.js eye.js figures.js life.js things.js scene.js flyer.js walker.js cord.js fly-view.js`, `body/` (the one body), `policy/{walk,fly}.{bin,json}` (flybody's two policies), `model/` (BANC: `banc.gz`, `neurons.json`, `retina.gz`, `cord.{bin,json}`), `engine.wasm`. `flywire/` is gitignored local data for the evidence tools (`experiments.mjs`, `bench.mjs`, parity); the page never loads it; regenerate with `export_brain.py`, `export_neurons.py`. `pack_walker.py` and `pack_flyer.py` write a directory of their own: copy `meta.json` and `policy.bin` into `policy/`. Notes below keep older names where they describe that history: `model/connectome.gz` etc. are now under `flywire/`, `flight/model` = `model/`, `flight/flyer.js` = `flyer.js`, `world/*` = top level, `walker/` and `flight/body/` = pack output plus `policy/`. Sections on the old pages describe measurements, not pages that exist.

**The nerve cord moves the legs (2026-12-22, `cord.js`, `engine/src/cord.rs`, `training/cord/`).** It replaced flybody's walking policy. Since 2026-12-23 (cord `h1`) the teacher is the recorded steps of real flies; the policy only teaches standing and recovering.
- 15,313 rate neurons on BANC's leg circuits (with the eight grooming DNs), 363,813 connections (at least MIN synapses, `extract.py`) fixed in wiring, count and sign; 391 leg MNs pull the muscles BANC names, with directions from Azevedo 2024. Input: each leg's own sensors, speed -> DNg97 + DNg100, turn -> DNa01/DNa02/DNg13 of that side. Fitted: 38,028 numbers (threshold, time constant, gain and strength per cell type, sensor tuning, force per MN) by DAgger. It runs beside the spiking model (2 ms steps) and gets only a speed and a turn from the page. Flight, hunger and compass are unchanged. It also wipes the eyes (`dust.js`; teacher = a wiping move searched in the physics, `training/cord/groom.py`).
- **Teacher (2026-12-23):** `steps.py` averages the steps of flybody's 16,252 walking recordings per speed and turn (`~/play/fly/steps_real.json`); `targets.py` learns muscle targets by repetition through the 10 ms muscle filter (`walk_real.npz`, ~13 min on 8 cores, run it on Colab); `recorded.py` plays them back; `env.Legs.level` = posture reflex (ours; playback alone falls in ~40% of runs). `teacher_test.py` checks the teacher without a cord. `h1` = `g1` trained on, iterations 1000 -> 2000 with `--recorded`, the last 300 at the page's 0.2 ms physics (`FINE_FROM=1700`).
- **Score against the recordings, same measure (`MOVES=25 node tools/fidelity.mjs walk`: a foot swings while it moves > 25 mm/s; `LEGS=1` per leg):** at 21.7 mm/s ours / real (20-25 mm/s): 12.3 / 10.8 steps/s, swing 30 / 28 ms, stance 56 / 54, 1.0 / 1.1 mm, overlap 0.25 / 0.32. Known: at 28 mm/s the front feet slip in each step (counted twice, 17 steps/s; by touch 11.8, real 11.8) and the hind feet slide 23-29% of their table time. The walk is fitted to these recordings, so a match is no test.
- **Control: scrambled wiring walks as well** (`h1rewired`, `--rewire`: every connection keeps target, count and sign, takes another source of the same kind; same schedule, one training run each): overlap 0.28 vs 0.25, hand days 1 put-back vs 0 (the older pair's 9 vs 0 did not repeat), cleaning and getting up the same. Never claim that the connectome walks.
- **With steady sensory drive the real wiring makes more rhythm (2026-12-24, `training/cord/numb.py`, cord alone, no body):** 4 seeds each trained from scratch on the recordings. Across 16–20 s (`PHYS_STEPS=5`), sustained periodic movement (`moves * max(ac, 0)`) at frozen mean walking sensory rates (`1.0x`): real 18/25/43/58% (`s3`/`s4` keep left-right alternation -0.73/-0.84 and tripod antiphase -0.58/-0.74 without a body), `--rewire near` (same segment, side and kind) 8/13/0/2% (`4/4` real > `4/4` near also at `0.75x` and uniform scalar drive), full `--rewire` 26/1/11/4% (`s1r` overlaps `s1`/`s2`; not separated at zero/mean readings). Acute degree/weight/sign-preserving `T1-T3` intrasegmental `inter->inter` swaps on frozen `s1..s4` collapse rhythm to 0.3/1.4/14.4/3.6% (note independent L/R swaps cut bilateral group overlap 58.5% -> 13.3%). `NUMB=1 node tools/gait.mjs` is a poor test: all starts share one cord run.
- Page tables: re-run 2026-12-23 with `h1`. `JOBS=<list> ~/play/fly/checks/colab.sh <cord dir> <out dir> <session>` runs the checks (`jobs_h1.txt`, 71) on a Colab CPU machine, `sum2.py <out dir>` totals them.
- An untrained cord also "stays up", so judge walking by steps, never by uprightness.
- Page: cord cells show their rate above their own ~0.5 s average (`cordGlow`), and the spiking model's spikes for those cells are hidden while walking. ~0.74-0.8x real time on the table.
- `model/cord.{bin,json}` and `model/retina.gz` (`1.5 MB` from `python tools/retina_geometry.py && python tools/export_retina.py`) are gitignored; they are on Hugging Face (`elichen77/personal-site-models`); after regenerating, upload them and re-pin `MODEL_FILES` in `worker.js` and `main.js`.

```bash
cd fly-brain    # venv ~/play/fly/.venv (torch, mujoco), data ~/play/fly/cord/cord.npz, runs ~/play/fly/runs/{a1 = shipped, rewired}
python training/cord/extract.py <banc dir> ~/play/fly/cord
training/cord/colab.sh <session> <run> 200 --replay 10 --help_iters 300 [--rewire]                          # Colab T4, resumes by itself
training/cord/colab.sh <session> <run> 1200 --replay 10 --help_iters 300 --rough 0.25 --push 1 [--rewire]   # ~90 min
(cd training/cord && python export.py <run>/last.pt ~/play/fly/cord/cord.npz <dir>)    # cord.bin, cord.json, cord_ref.json
node tools/cord_parity.mjs <dir>             # wasm vs PyTorch: must print PASS
node tools/gait.mjs <dir | policy> 12        # speed, turn, steps, tripod
python tools/retina_geometry.py && python tools/export_retina.py   # 3D EM synapse centroids + CT1 -> model/retina.gz
node tools/vision_controls.mjs 8             # looming vs early rewire, output/CT1 shuffles, self-motion & distractors
CORD=<dir | policy> node tools/day.mjs body 300 <seed> [hand every s]     # takeoff, right, hop, life, things, speed take CORD too
CORD=<dir> node tools/chrome.mjs <shots dir> 25    # the page in headless Chrome with the local model files
```

**Known problems, to come back to** (all stated on the page or measured; don't tune them away silently):
- **Full-kitchen 3D optics + BANC graded optic-lobe connectome (2026-12-25, `engine/src/optics.rs`, `engine/src/retina.rs`, `eye.js`, `figures.js`, `tools/retina_geometry.py`, `tools/export_retina.py`, `tools/vision_controls.mjs`):** Retired all JS motion/surround/flow-subtraction formulas and the hand-only white background. `optics.rs` continuously raycasts the 3D kitchen (wood planks/grain, towel, coffee ring, hollow bowl + apples, mug, plate, knife, jar, sugar drops, hand) from MuJoCo's 3D `walker/head` pose across `2 x 691` directions at `2 ms` (`500 Hz`, ~5.8 deg lens acceptance, multi-exposure integration > 2.2 deg/step during flight saccades); `#fig-eye` in `#hand` draws live post-optical brightness and measured `T4/T5` activity on a fixed scale. `retina.rs` steps `61,270` subtype-blind non-spiking compartments (`306,439` exc + `149,573` inh = `439,530` BANC chemical edges + `16,482` internal dendrite-to-terminal couplings; `41,398` modeled BANC neurons + `17,919` unmodeled optic-lobe cells (`12,114` `optic_lobe_intrinsic` + `5,303` unclassified optic-lobe fragments/cells + `466` `LT`/`Li` `visual_projection` + `36` `visual_centrifugal`; leaving those `502` unmodeled `LT`/centrifugal cells in uniform-weight LIF without their local `<65`-partner `Li` inhibitors makes sideways `55/120 deg/s` hands fire GF in `16/16` runs and grooming jump in `7/10`) = `59,317` marked `graded_owned` so `Brain` never spikes them via LIF): `L1-L3` (`6/200 ms` adaptation, `97%` same-sign whole-eye contrast-step discount; L1/L2 get identical histamine input; `T4/T5` pooled before template recovery and untyped L3 recovered subtype-blind) -> `Mi1, L5, Tm3, Mi4, Mi9, Tm1, Tm2, Tm4, Tm9` + `<3 um` 3D-EM-compartmentalized `CT1_ME` (`742-897` cols) & `CT1_LO` (`845-908` cols) + `TmY15` -> two-compartment `T4/T5` <-> `LPi_loc/LPi_wf/Y_lop` + second-order `T2/T2a/TmY3/Y3/Tm2_term/Tm4_term` + `Li_wf` (`65..239` partners) & whole-eye `Li_giant` (`Li22/Li26`, `>=240` partners) -> Poisson release above `0.08` (`23,270` outputs) -> `LPLC2/LC4/LPLC1/LPLC4`. Right `PVLP011` (`118608`, missing NT on GABA homolog) stays silenced. Subtype-blind 8-direction moving bars scored strictly on independently annotated held-out `T4a-d/T5a-d` cells (`T_gt`): Right `T4` (`3,304`) med vDSI `0.79` (`0.90` term), signed `vDSI*cos` `+0.38`, `56%` <=45 deg (`20` rewires `0.00, 25%`); Right `T5` (`3,298`) med vDSI `0.35` (`0.48` term), `+0.27`, `44%` (`whole_ct1` 1 ME + 1 LO voltage `+0.03, 28%`; `20` `ct1_shuf` `0.00, 25%`; `ct1_ablate` `0.00, 23%`; `20` rewires `0.00, 25%`); Left `T4` (`2,780`) `+0.10, 32%`; Left `T5` (`3,092`) `+0.14, 35%` (`rewire` `0.00, 25%`). Apparent motion reproduces `Mi9`-dependent `T4` supralinearity (`1.12x -> 0.86x`) and `CT1`-dependent `T5` null suppression (`+0.06/+0.08 -> 0.00`, while `T4` shifts `+0.19 -> +0.14` right and `+0.15 -> +0.03` left). Controls (`vision_controls.mjs`, 8 seeds): `22/24` hand looms (`17` fast) vs `0/24` early rewire, `0/24` class-preserving output shuffle, `23/24` `CT1`-only shuffle (broadens inhibitory-deprived `T5` while keeping `LPLC2` retinotopy), and `1/80` (`0` fast) across receding, sideways `55/120 deg/s`, dimming, yaw `115/230 deg/s`, `2,464 deg/s` flight saccade, and walking head rock. `WAVETEST=5`: `418/480` left (`339/360` at `30-60 cm/s`), `0` touched, nearest center `5.1 cm`; right `30 cm/s` GF fires at `43 deg` vertical height (`43-59 deg` across `15-60 cm/s`) and lifts off at `12.5 cm` (`~40 deg` tall x `77 deg` wide, `61 deg` equal-area disk). `36 x 5 min` (`3 h`) no-hand days: `0` put-backs, `0` get-ups, `26` false jumps (`17/36` runs had `0`; mostly turns right on top of opaque bright sugar drops or finished-drop snap disappearance), flight `~394k` spikes/s.
- **The jump (2026-12-22..24): one GF spike = one jump, no rear-up.** `LINKS` in day.js = electrical synapses (`Brain::link` in the engine: GF<->GF, GF->TTMn 0.8 ms, GF->PSI->DLMn); BANC has the chemical contact only. A TTMn spike -> `Life.takeOff(ESCAPE)`: torque on the middle femur + tibia (`MUSCLE`: 8.2 ms rise, Zumstein 2004), joint friction of those legs cut to 0.1x during the push (flybody's normal friction makes a 4 ms extension impossible). `DNp04 > 38 Hz` (front gradient, Dombrovski 2023) or `DNp11 > 60 Hz` (back gradient + direct `Tm4`/`T2`) -> `TAKEOFF` (wings up 35 ms first). Only the torque was fitted, to Card & Dickinson 2008's lift-off speeds. For 0.1 s after lift-off the path follows the body, or the flight policy throws the fly over going back to a fixed path (1 of 8 caught, now 300/300, `tools/takeoff.mjs`). `tools/fidelity.mjs takeoff|walk` = the article's scorecard. Known: escape pitch 2x real, voluntary roll 2.3x real.
- Left and front eyes: right hand starts fast takeoff in `158/158` escapes (`38/40` at 15 cm/s, `40/40` at 30-60); front `46/145` fast (`145/160` total); left `7/115` fast (`115/160` total, misses more at 15 cm/s). Left `PVLP010 -> GF` has 132 inh syn vs right 41 (FlyWire 113/137), and left optic lobe has ~20% fewer reconstructed `T4/T5 -> LPLC2` syn/cell. Eye cleaning (`cw_d*` vs `cw_n*`): `3,500 deg/s` grooming head shakes across the 3D kitchen activate whole-eye `Li22/Li26/LPi12-15/Am1` inhibition, preventing self-triggered grooming jumps (`19/20` clean in `groom.mjs`) while cutting hand-wave escapes during the wipe (`52/60` clean -> `2/60` wiping, `0` touches). Don't tune this away.
- **Adaptation (2026-11-01, `ADAPT` in day.js, `set_adaptation` in the engine, off by default so FlyWire parity stays exact):** each spike raises the neuron's threshold 0.05 mV, tau 200 ms. Removed `Day.calm()` from the day (now only Reset and tools): with it the model rests in 192/192 runs; without, looms stick in 5/6 and last seconds. Neither change alone suffices (original serotonin + adaptation sticks 3/4). 0.1 mV costs MN9 a quarter, 0.5 mV three quarters. Does not fix FlyWire odor/LB3b ignition (~400k spikes/s). Native `spikes`/`screen` take `ADAPT=0.05,200`.
- **Serotonin neurons have no synapses on BANC (2026-11-01, for realism; `tools/export_banc.py`).** Fly 5-HT receptors found are slow G-protein types, and as fast excitation a 7-neuron loop (LAL122, LAL120b, LAL017, LAL165) held ~31k spikes/s after any walk. Labels unverified (BANC's LAL120b call is in its reliable tier; FlyWire says glutamate at 0.47 but misses most known 5-HT cells, and has LAL125/LAL108 at glutamate 0.52-0.56 though they are known serotonergic, the same pattern). Why FlyWire does not ring, solved 2026-11-01: LAL120a is a brake, 451 inhibitory synapses onto one LAL122 in FlyWire; BANC labels it serotonin too. FlyWire with LAL120a, LAL120b, LAL122 all excitatory rings at ~13k spikes/s in 5/5 seeds; with only b and LAL122 it dies (4/5; one seed ran away to 8,400 cells); BANC with LAL120a inhibitory stops within 2 s of P9 ending in 5/5. If these neurons are really glutamatergic they brake; if serotonergic they are slow: the fast loop is wrong either way. Only staining (Trh or 5-HT on a split-GAL4 line) can settle the label. Dopamine stays excitatory because BANC's calls on big neurons are mostly wrong. Walk thresholds retuned for both changes: oDN1 filtered median ~15 Hz under P9, ~5 with sugar (WALK_FROM 13, STAND_BELOW 7). New data in `~/play/fly/banc_no5ht` (`~/play/fly/banc` keeps the old wiring); Python BANC tools re-run on it 2026-11-01 (`NO_5HT=1` for `rate_vnc.py`, `ADAPT=0.05,200` for the spiking ones; output in `~/play/fly/rerun`): conclusions hold, walking still fails, but inter-leg phases are now consistent across runs (R ~0.95) and still no tripod. Older numbers in the notes below are from the old wiring.
- **Gets up by itself (`righting.js`, `Life.getUp`, `Day.tries`):** gather for 0.15 s (wings folded, legs in), then one open-loop move of legs and wings (0.18 s, random search, new 2026-12-23 from poses of real falls), then the cord stands it up. `tools/right.mjs`: 245/300 at the first try, 295/300 within three; then the put-back (counted). 14 five-minute days with `h1`: 0 put-backs, 2 get-ups. Never compared with how a real fly rights itself.
- **Food search (2026-12-23, `search.js`, `Day.choose`/`seen`/`wander`):** the fly no longer knows where sugar is. It sees a drop wider than 5 deg (~10 cm), tastes one its mouth touches, wanders when hungry; when a drop runs out while it is hungry it loops out and back (5 -> 15 body lengths by the fifth loop, 30-300 cm, Corfas 2019, Behbahani 2021). A rule with recorded sizes, not the connectome. `CORD=<dir> node tools/search.mjs [trials] [seed]`: 40 searches, 0 falls, back within 10 mm of the remembered place in 86%.
- **Sugar does not reach reward (2026-12-24, `tools/reward.mjs`):** 0 of 281 PAM neurons fire; OA->PAM has 34 chemical syn total, and Christie 2026's Fox (`CB0525`) relays supply <=11 net syn/PAM on BANC (<=15 on FlyWire). Raising `w_syn` to 0.38-0.39 mV on FlyWire fires >200 PAMs via a non-selective KC ignition (14/16 PPL1 also fire; blocking KC output cuts PAMs to ~10). Stated on the page; never add a sugar->reward rule.
- Slow: ~1x on the table, ~0.34x in the air (headless M4, 2026-11-09, the speed the clock shows; 0.59x in the air with the wing and haltere neurons silent). Measure on a quiet machine: with other jobs running the same page showed 0.2-0.3x. 20 kHz physics with all leg joints free is ~1.1 s CPU per sim s, the brain with wing and haltere input ~0.7. `tools/speed.mjs` gives CPU per sim s by mode. Not tried: the brain in its own worker (needs a 1 ms pipeline delay between brain and body, and the tools would no longer run the page's exact loop). `mjDSBL_EULERDAMP` in flight saves 10% and was not adopted (changes the physics the policy was trained on).
- Things on the table are solid (2026-11-09, `things.js`: one list for `scene.js` and for the physics; `addThings(xml)` adds hulls, spheres, cylinders to the model in `worker.js` and `tools/day.mjs`). Contacts stay on in the air inside `BOUNDS` (+1 cm); `KEEP_OUT` = `BOUNDS` + 1.5 cm; over a thing the fly keeps cruise height and does not start down. On a flat top (`Life.floor` > 0, the walker's height is measured from it) it stands and leaves by air. `tools/things.mjs`: 0 of 30 low flights went through; 30 of 30 perches stood, left, came down. The walking policy still knows only flat ground. `tools/life.mjs`, `rear.mjs`, `hop.mjs` use the empty table (their fly starts at the origin, inside the bowl).
- Takeoff and landing are rules, never compared with recordings; landing settings were tuned on a test like the one reported, so those numbers are optimistic. PPO takeoff failed (`training/`).
- Not from the connectome: hunger and boredom (two numbers), compass navigation (it knows where the things on the table are, not the sugar), 5.8 deg lens + photoreceptor adaptation equations before L1-L3, chosen per-class graded time/conductance constants, `<3 um` `CT1` compartmentalization, Poisson graded-to-spiking release (`optics.rs`, `retina.rs`), sugar-drop visibility distance `SEEN_AT` (localized `LC10/LC11-18` stimulation in the uniform-weight LIF brain failed to steer `DNa01/DNa02/DNg13` reliably), wing motion (the legs: wiring yes, walk no, see the control above), firing-to-muscle rules. Smell ignites the model.
- **Body feedback (2026-11-09, `Day.feel`, `feel` in `model/neurons.json` from `tools/export_flight.py`):** BANC's annotated sensory neurons fire by rule from MuJoCo: per leg claw (tibia angle), hook (tibia speed), hair plates (coxa near a limit), campaniform (foot force), taste-bristle touch neurons (contact), up to 50 Hz (30 for touch), every 10 ms in steps of 10 Hz; haltere + wing-base campaniforms at the wingbeat frequency (220 Hz, Poisson, not phase-locked) while the wings beat. `tools/feel.mjs`: leg sensors make 63 of 391 leg MNs fire and leave oDN1/MN9/sugar-stop alone; halteres drive b1 (79/93 Hz; one haltere only its own side, as Fayyazuddin & Dickinson 1996), b2, b3, i1 and half the neck MNs; the model rests when the input stops. Halteres raise oDN1 to ~30 Hz in flight (read only on the table). In the spiking model motor neurons still move nothing (the legs are moved by the cord model). Cost: walking brain 5k -> 25k spikes/s, flight 7k -> 200k (+0.2 and +0.7 s CPU per sim s). At 100 Hz for the legs it was 47k. `brain.reset()` keeps `set_rate` rates: `calm()` must re-send every one (a stale cache left the halteres on after a reset in flight). `NUMB=1` in the tools turns it off.
- BANC never checked against Brian (only FlyWire was). b1 fires only with haltere or wing-base input; DNp03 does not change it, where Croke et al. predict it does.
- Not re-run after the single-page merge: FlyWire tools at `flywire/`. Click-to-drop, pause and reset were run in headless Chrome on 2026-10-31; FlyWire tools were re-run then too (fine). `tools/flight_parity.mjs`, `walk_parity.mjs` need `pack_*` output first.

### Earlier: the FlyWire page

Shiu et al. 2024's whole-brain leaky integrate-and-fire model (Nature 634:210, code `philshiu/Drosophila_brain_model`, MIT) on the FlyWire v783 connectome (138,639 neurons, 15.1M connections, 54.5M synapses, CC BY 4.0), run in a worker in real time. Distill-style article in Simplified Technical English; the buttons in it set up the paper's experiments (sugar → MN9, + bitter, water, JO-CE/JO-F → aBN1, one silencing, and a runaway).

- `engine/src/brain.rs` (Rust → `engine.wasm` via `engine/build.sh`) steps the model exactly as Brian 2 does (dt 0.1 ms, Brian's hoisted update constants, delay 18 steps, refractory 22 steps, and **synaptic input to a refractory neuron is dropped**: Brian ignores updates to variables marked "unless refractory"). Neurons that cannot reach threshold without new input (bound: max(v−v0,0) + max(g,0)·h_max) are skipped and caught up in closed form when input arrives; still spike-exact. ~50x real time for the paper's experiments in V8; the runaway (~440k spikes/s) runs at ~0.5-0.7x and the clock shows it.
- **Body (2026-10-30, rebuilt the same day):** `forage.js` (shared by `worker.js` and `tools/forage.mjs`): a free-walking flybody fly (Vaxenburg et al. 2025) goes to a drop. **Stated on the page: the legs and the turn are not the connectome.** Legs = flybody's trained walking policy (`walker.js`, weights from figshare 10.25378/janelia.25309105, GPL-3 there; `engine/src/policy.rs` = SIMD, 0.1 ms vs 1.2 ms in JS). Turn = a rule (antenna L vs R of exp(-d/1 cm)), because odor input ignites the brain model. Connectome: P9 (DNp09, input ours, 100 Hz) -> oDN1 (DNg97) -> speed (<6 Hz stand, >=12 Hz 2 cm/s, our choice); sugar cuts oDN1 (Sapkal 2024) so it stops; sugar -> MN9 etc -> mouth joints via McKellar 2020's muscles (activation 1 - exp(-r/40 Hz), 30 ms, our choice). `walker/` from `tools/pack_walker.py` (flybody's walk_imitation exported with the mouth kept, ghost removed, meshes decimated; mass within ~1%). Needs mujoco 3.1.6 + dm-control 1.0.20 in Python (newer MuJoCo silently drops the adhesion filters: 53 activations, the policy wants 59). The policy's limits: falls if turned at low speed (hence no turn below 0.8 cm/s, max 4 rad/s). oDN1 is two cells: one spike moves a 50 ms-filtered rate by 10 Hz and walks the fly off the drop, so 100 ms filter and P9 at 100 Hz (not 150). The touch has a 0.3 mm release margin. Turn gain is high enough to saturate, and a saturated turn caps speed at 1 cm/s, or drops inside the turning circle get orbited forever (test off-axis: `ANGLE=1.57 node tools/forage.mjs 3 sugar 0.8`). Table in the article: `T=8 node tools/forage.mjs 10 sugar,bitter,water,sugar+bitter 2.5`; standing fly: `ANGLE=0 T=1.5 node tools/forage.mjs 10 sugar 0.15 0 150`. Page ~0.9x real time.
- `model/connectome.gz` (31 MB, `tools/export_brain.py`), `model/neurons.json` (positions = soma or a point on the neuron, names/classes from `flyconnectome/flywire_annotations`, Shiu's stimulus sets from the paper's `figures.ipynb`, named neurons), `model/neuropils.json` (Ito 2014 JFRC2 neuropils in FlyWire space from fafbseg's `JFRC2NP.surf.fw.zip`; fafbseg is GPL-3).
- Shiu's "right hemisphere" sets are the fly's **left** in the annotations (`side`). The paper used v630; 1 sugar, 1 bitter and 1 JO-CE neuron changed IDs in v783.
- Runaway: LB3b on the fly's right (not a paper set) spreads through excitatory antennal-lobe LNs (lLN1_bc etc.; known cholinergic, Shang 2007) into ~550 PNs and ~3,400 Kenyon cells; Brian does the same. Cause unknown; don't claim a wrong transmitter sign.

```bash
cd fly-brain    # data: ~/play/fly/shiu (Shiu repo clone), ~/play/fly/ann (flywire_annotations), venv ~/play/fly/.venv (brian2)
python tools/export_brain.py <Completeness_783.csv> <Connectivity_783.parquet> model/connectome.gz
python tools/export_neurons.py <Completeness_783.csv> <Supplemental_file1_neuron_annotations.tsv> <figures.ipynb> <banc_888_meta.feather> model/neurons.json
python tools/export_neuropils.py <dir of fafbseg .ply> model/neuropils.json
(cd engine && ./build.sh)
python tools/parity_ref.py <Completeness> <Connectivity> <annotations.tsv> model/neurons.json <ref dir>   # Brian 2 with recorded Poisson kicks
(cd engine && cargo run --release --bin parity ../model/connectome.gz <ref dir>)   # must print PASS (every spike, same step)
python tools/stats_ref.py ... && cargo run --release --bin rates ...   # Brian's own PoissonInput vs ours over trials
node tools/experiments.mjs 20       # the article's table, with engine.wasm
node tools/bench.mjs                # wasm speed
# venv ~/play/fly/tfvenv (py3.11: tensorflow 2.16, mujoco 3.1.6, dm-control 1.0.20, flybody, fast-simplification)
python tools/walk_check.py <policies>/walking                # does the rebuilt policy walk on flybody's own task?
python tools/walk_ref.py <policies>/walking <ref dir>        # reference rollouts, meta.json, policy.bin
python tools/pack_walker.py <policies>/walking <ref dir> walker
npm install && node tools/walk_parity.mjs walker <ref dir>   # policy vs Python (~4e-6), closed-loop tracking, speed
node tools/forage.mjs 10                                      # the loop per drop (the article's table)
```

Testing: headless Chrome (puppeteer-core) with a no-cache static server; `flyBrain.experiment(name)` runs an article experiment.

**Brain + nerve cord (BANC, 2026-10-29, offline only, not on the page):** the same model on BANC v888 (Bates et al. 2026, Dataverse doi:10.7910/DVN/7WTH1N: `banc_888_edgelist_simple_v3.feather`, `banc_888_meta.feather`, `banc_888_neurotransmitter_prediction_v2.csv`; in `~/play/fly/banc`). 162,733 neurons, 42.2M synapses; GABA/Glu/histamine inhibitory. Shiu's w_syn unchanged: BANC brain neurons have ~0.55x FlyWire's synapses, but scaling w_syn up (`W_SCALE`) makes sugar run away. The fly's left labellar GRNs are thin in BANC (LB3b median 32 output synapses vs 180 on the right), so taste sets come from BANC's right side. Control: right sugar GRNs -> MN9 26 Hz, + bitter 7 Hz. Result: no leg rhythm. DNg100 (50-200 Hz) drives ~60-100 leg MNs tonically, flexors and extensors co-fire (r +0.2-0.4); a screen of all 473 DN types: best leg spectral peak 2.3x a Poisson null, never flexor/extensor alternation.

```bash
python tools/export_banc.py <edgelist_simple_v3.feather> <meta.feather> <nt_v2.csv> <dir>   # banc.gz + banc_neurons.parquet
(cd engine && cargo build --release) && engine/target/release/spikes <dir>/banc.gz <index file> 150 5 1 run.bin && python tools/banc_rhythm.py <dir>/banc_neurons.parquet run.bin
engine/target/release/screen <dir>/banc.gz <sets file> 150 2.2 <leg MN index file> screen.bin && python tools/banc_screen.py <dir>/banc_neurons.parquet <sets file> screen.bin 2.2
```

Pugliese et al.'s rate model (rewritten from their Methods, `tools/rate_vnc.py`, scipy sparse): on BANC, DNg100 makes a 9-10 Hz rhythm in the front-leg network (input 150) and 8-10 Hz in all six legs at input 90 (8/8; >=105 mostly not). `tools/leg_drive.py` sends it to flybody's legs (tethered, open loop, joint directions measured from the foot): feet move < 0.1 mm, middle legs ~still, inter-leg phase varies by run: not walking. DNb08 (their other walking DN) on six legs: silent at input 12, floods the network (>500 active) from 16, no robust rhythm. Escape: LC4/LPLC2 drive the giant fiber (DNp01) but it drives nothing (its real outputs are electrical). Leg sugar GRNs never reach MN9 in BANC (also with w_syn x1.4). Brain-only FlyWire: no sensory set drives neck/antenna/eye MNs; pharyngeal pump MNs fire tonically (no 6-8 Hz rhythm).

```bash
python tools/rate_vnc.py ~/play/fly/banc DNg100 90 8 legs [out.npz]      # rhythmicity per replicate (their score)
python tools/leg_drive.py <flybody>/fruitfly.xml out.npz <frames dir> 0.7  # foot paths, loop direction, phase between legs
```

Phase check (2026-10-30, `tools/phase.py` on `rate_vnc.py ... out_%d.npz`): real decapitated flies air-stepping on DNg100 alternate left-right and keep a tripod with no leg feedback (Sapkal et al. 2026, bioRxiv 10.64898/2026.04.29.721658; they credit 19B commissural -> 19A inhibitory paths and a 5-neuron per-leg CPG motif, all present in BANC). The model doesn't: within the front leg promotor vs remotor sit ~45-60 deg apart (not 180), front legs near in phase (-24 to 0 deg); `legs2` (adds cord interneurons onto premotor, 14,331 neurons, gets the 19A layer) makes cleaner rhythms (input 90: 12/12) but legs drift to different frequencies above 90 and no tripod at any input. Pugliese report the same (no left-right coupling). Left legs recruit far more MNs than right in BANC.

**The Fly That Dodges (`fly-brain/flight/`, built 2026-10-30):** BANC (`flight/model/banc.gz`, 29 MB, ~0.1-0.45 s CPU per sim s; `tools/export_flight.py` for neurons.json) + flybody's flying fly (`flight/body/` from `tools/pack_flyer.py`, contacts off, a mocap `looming` sphere). `flight/flyer.js` = flight policy (`engine/src/policy.rs`, generic shapes) + wing pattern played by phase (flybody's discrete frequency tables replaced by a continuous phase) + path from speed and yaw, banked. `flight/dodge.js`: eye rule (object's expansion -> LC4/LPLC1/LPLC4 input on its side, steps of 10 Hz because setting rates on hundreds of cells every ms is slow); DNp03 L-R past 60 Hz (rate filter 50 ms: one spike = 20 Hz, it's one cell per side) fires a fixed saccade (43 rad/s, FWHM 40 ms, 27 deg roll into the turn: medians of the 44 real saccades in flybody's data), refractory 0.3 s. b3/i1 fire but don't move the wings. **Speed 14 cm/s, on purpose:** the recordings' median; at 30 cm/s body pitch wobbles and a saccade tumbles it (at 14 it holds even 80 rad/s, tested with flybody's 47.5 deg pose). **Upright is correct, don't flatten it:** thorax ~45 deg (as trained), abdomen ~72 deg; photos of free flight (van Breugel composite) look this upright. A 34 deg thorax was tried and reverted. Legs: `LEG_SCALE` 0.6 in pack_flyer.py (tucked springrefs scaled toward zero, by eye from photos; 0 reads as unset in flybody). Page: wings = 12 real poses over the last beat drawn faintly (a screen can't show 218 Hz; `blur` in worker.js), Slow motion = 1/50. `node tools/flight_parity.mjs flight/body <ref>`; `node tools/dodge.mjs 10` = the article's table (~15 min; no turn is hit 80/80). Turning away wins only from the side/behind: from 30-45 deg at 45 cm/s it's hit 10/10 while the turn-toward control misses. Don't tune this away. ~0.6-0.9x real time.

Flight notes. Policy: flybody's flight weights (104 inputs, 12 outputs, 5 kHz control, 20 kHz physics; needs their `wing_pattern_fmech.npy` and a path pitched -47.5 deg; `tools/flight_check.py`, `tools/flight_turns.py`). Hover to 30 cm/s stable for 2 s; 45 cm/s crashes. Turns must bank: a left turn banks left. Wasm: about 1.3 s of CPU per sim s for physics with contacts off, 0.25 brain, ~0.07 policy (sum, not measured together). Brain: one-sided looms (LC4, LPLC1, LPLC4, 100 Hz, `tools/loom.py`) drive same-side DNp03 in BANC (169/0, 0/175, both 165/170) with no ignition, as Croke et al. 2026 recorded; DNp03 alone drives only contralateral b3, i1, iv1 (`tools/wing_turn.py`), and Croke list b3, i1 as lowering amplitude. In FlyWire the right DNp03 has only 192 excitatory input synapses (left 3,589), so it barely fires; DNp26, DNp57 do flip there. `tools/banc_wing.py`: 149/473 DN types drive a wing or haltere MN.

Food cues and walking DNs (`tools/intent.py`, brain-only FlyWire, 2026-10-30). Sugar stops walking: reproduces Sapkal et al. 2024 (Nature 634:191, Fig. 5c, same model): P9 100 Hz -> oDN1 13.4 Hz, + sugar 50/100/150 Hz 9.5/2.8/1.0 Hz, + bitter 150 Hz 13.8 Hz (6 seeds). An unbiased search for inhibitors of DNg100+DNg97 firing under sugar puts CB0890 first (1,141 synapses, 3x the next type; silent under bitter); silencing it releases oDN1 about 2-3x. CB0890 = their Foxglove is our guess, not checked against their ID table. Driving the DNs directly shows little (~10%, water similar): drive P9. Odor is unusable: any ORN set at >= 10 Hz ignites the brain all-or-none (~470k spikes/s, same state for every glomerulus, DNa02 L 52 / R 0 whichever side); silencing the 80 cholinergic ALLNs doesn't stop it (~350k). So Rayshubskiy 2025's lateralized steering can't be tested as is. Steering gate failed (`intent.py steer`): ORNs at 1-5 Hz and 1-2 cells' worth of PNs at 10 Hz still ignite or stay silent; silencing KCs, or 8,316 neuromodulator-predicted cells (keeps MN9 58 Hz, brain ~140k spikes/s), or w_syn x0.5-0.9 (MN9 gone by x0.7) gives no side flip: DNa01/DNa02 fire on the fly's left whichever side gets the odor. `set_silenced` removes output only: a silenced cell still counts spikes.

**Wing sound (`audio.js`, 2026-10-31):** off until the Sound button (browsers need a click). A WebAudio oscillator whose wave is one beat of the policy's pattern (d/dt of ω² + ω|ω| of the stroke angle; equal shares our choice), pitch = `F.freq`, volume by camera distance, silent in slow motion. Never compared with a recording.

**Sink rate:** `LANDING.rate` is 4 cm/s. At 8 the flight policy lost control in 7 of 9 descents from 11 cm (low descents never showed it); at 3-5, 0 of 28. Climb stays 8.

**A Fly's Day (built and shipped 2026-10-30):** one body (`world/body` = `FULL=1 tools/pack_flyer.py`: legs, wings, mouth free), one brain (BANC, `flight/model/`), on a kitchen table. `world/life.js`: walk <-> raise/push <-> launch <-> fly <-> descend <-> touch with both flybody policies unchanged. `world/day.js` (shared by `worker.js` and `tools/day.mjs`): hunger and boredom (rules) pick goals; P9 -> oDN1 walk/stand, sugar cuts it, sugar -> mouth MNs, looms -> giant fiber -> jump, DNp03 -> saccade. `scene.js`: pictures only, physics is the flat plane, so `KEEP_OUT` keeps goals clear and `way()` in `day.js` steers paths around it (flying over was not enough: a descent takes ~40 cm, so it came down through the bowl). `tools/day.mjs` prints `insidePictures_s`: 3.6 s per 15 min before, about 2 s per 30 min after.
- **Takeoff needs no training.** PPO (`training/`, Brax + MJX-Warp on Nitro) was flat after 10.6M steps (0 flying, episodes end at 0.11 s when the fly flips). `tools/catch.mjs`: the flight policy catches from >= 10 deg nose-up at zero speed, not from level. (That was the rear-up takeoff, replaced by the jump on 2026-12-22.) Landing: brake to hover at 35 deg, wait until < 0.5 cm/s, sink over 0.6 s, shut wings on first foot touch; walker takes over. `tools/life.mjs`: 40 launch, 38 fly, 37 upright and walk, 34 fly again.
- **q vs -q:** policies read quaternion numbers; past 180 deg of heading the sign can disagree with the path and the policy throws the fly over. `Life.alignQuat` at every handover. This one fix took put-backs from dozens to a few. Watch for it whenever setting a body's heading by hand.
- Don't call `d.contact.get` every step (embind copies; 2 GB in minutes): `touching()` reads the touch sensors. Walker limits (`tools/walk_turns.mjs`): 1 cm/s at 4 rad/s falls; 1.5 at 3 and 2 at 4 hold; ramp speed.
- BANC (`tools/life_brain.mjs`): P9 150 -> oDN1 12.8, + sugar 150 -> 5.2 (MN9 9.4), looms both eyes -> GF 24, left eye 9.6. Older: after looms the model stayed at ~20-32k spikes/s (`tools/life_after.mjs`), and in some runs GF keeps firing: `Day.calm()` clears state 1 s after an object goes (stated, counted on the page). `set_rate` state must be re-applied after reset; `applyEye` early-returns when unchanged, so never overwrite `input` without zeroing the neurons.
- Hand table: `WAVETEST=5 node tools/day.mjs body 1 <seed>`. From the left the fast takeoff is rare (BANC annotation, likely not biology). Don't tune away. Eye `LOOM_FULL` is 2 rad/s here (6 on the old flight page).

## Grokking, Live (`/grokking/`)

Distill-style article plus live in-browser trainer for modular arithmetic (`(a + b) mod 59` and `(a − b) mod 59`), following Nanda et al. (ICLR 2023). Trains a real 1-layer causal ReLU transformer from scratch in a Web Worker using Rust WebAssembly SIMD128 (~165 epochs/s on an Apple M4 Pro; full grokking in ~12–20 s).

- **Architecture (`grok.wasm` from `tools/wasm-trainer/src/lib.rs`):** `p = 59`, vocab 60 (`0..58` plus `=`), `d_model = 64`, 4 heads (`d_head = 16`), `d_mlp = 192`, no LayerNorm, untied `W_U` (49,024 params). Full-batch decoupled AdamW (`lr = 3e-3`, `beta1 = 0.9`, `beta2 = 0.98`). Attention at position 2 (`=`) is algebraically factored over the 59 distinct residues (exact, not an approximation), leaving 3 forward + 6 backward dense GEMMs per epoch (~0.21 GFLOPs).
- **Live progress measures & ablations:** At each evaluation, picks the top 5 frequencies from current `W_E` and projects the `59 × 59 × 59` logit table onto the 2D `{cos, sin}(ω_k a) × {cos, sin}(ω_k b)` subspace (plus DC) for restricted test loss and excluded train loss. Clicking frequency bars (or *Solo top 5* / *Mute top 5*) projects frequencies out of `W_E` and re-evaluates all 3,481 pairs in ~2 ms.
- **Defaults & recorded runs (`data/experiments.json`):** Default `a + b` uses 35% train (1,218 pairs), `wd = 2.2`, `seed = 1` (memorizes ~150 at 2.6% test, weight norm peaks 37.7 at ~800, groks to 100% by 1,800, `solo_top5 = 99.9%`, `mute_top5 = 1.4%`). Subtraction button switches to 40% train, `wd = 2.0`, `seed = 42` (<1% until ~1,500, <10% until ~2,500, 100% near 2,900).
- **Files:** `index.html`, `styles.css`, `main.js`, `worker.js` (keeps up to 121 checkpoints every 50 epochs for time-travel scrubbing), `charts.js`, `grok.wasm`, `data/experiments.json`.

```bash
grokking/tools/wasm-trainer/build.sh       # rebuild grok.wasm (needs wasm32-unknown-unknown)
python3 grokking/tools/verify_parity.py    # PyTorch full-seq parity (grads ~2.3e-8, 2D FFT ~1.0e-6) + speed
node grokking/tools/record_experiments.mjs # regenerate data/experiments.json (4 controlled runs)
```

## Rotating Language Into Robot Control (`/world-model/`)

Client-side **Open-Vocabulary English → Single Orthogonal Rotation `R` → Language-Free Compositional 6-DOF UR5e Robot Control** demo (v5). A frozen pretrained English sentence encoder (`thenlper/gte-small`, 33.5 MB int8, zero robot data) and a 100% language-free compositional UR5e + Robotiq 2F-85 policy (`BehaviorPolicy`, 4.37M params, zero text) connect solely through **one single square orthogonal Procrustes rotation matrix `R ∈ O(112, 112)` (`RRᵀ = I` to `3.1e-8`)**. Runs MuJoCo WebAssembly (`@mujoco/mujoco@3.14.0`, 20 Hz native 7D joint-space delta + gripper control), Three.js dual-pass rendering (studio view + offscreen `224×224` `front_pixels` camera), and TensorFlow.js (WebGPU with WebGL fallback). Cube coordinates come purely from frozen `ViT-tiny + Readout2` on the `224×224` front camera (zero privileged cube state).

- **Strict Zero-Overfitting Protocol (`training/sim_compositional.py`):**
  - Generates 26,003 physically verified UR5e clips densely spanning factorized physical axes (`height ∈ {low, mid, high, overhead} × lateral × gripper ∈ {open, closed, pulsing} × 10 kinematic axes {still, osc_z, osc_y, osc_x, circle_xy, circle_vert, base_revolve, wrist_pitch, wrist_roll, multi_sway} × speed` + 6 cube primitives).
  - Enforces `assert_zero_leakage()` on every training caption, banning 80+ user/metaphor test words (`fist`, `pump`, `punch`, `throw`, `yeet`, `toss`, `fling`, `spin`, `360`, `rotate around your base`, `windshield`, `wiper`, `wave`, `hi`, `bow`, `nod`, `clap`, `claw`, `wiggle`, `boop`, `dance`, `party`, `point`, `ceiling`, `sky`, etc.) so prompts like `"pump your hand like fists"`, `"throw cube"`, `"rotate around your base"`, and `"slowly circle down low with your claw closed"` are true zero-shot compositional generalizations.
- **Weights hosting:** `model/` (`minilm.{json,bin}` 33.5 MB, `arena_policy.{json,bin}` 5.4 MB, `weights.{json,bin}` 11.3 MB) lives on Hugging Face (`elichen77/ur5e-language-rotation-tfjs`, public, pinned to a commit in `MODEL` in `main.js`; re-pin after each upload), not on GitHub Pages; `world-model/model/` is gitignored (kept locally for `parity_arena.mjs`).
- **Pretrained English Encoder (`minilm.js`, `model/minilm.{json,bin}` = 33.53 MB):**
  - Exact WordPiece tokenizer + 12-layer BERT (`thenlper/gte-small`, `d=384`, 12 heads, `eps=1e-12`, mean pooling + L2 norm) with CPU-resident per-row int8 word table (~6–14 ms/prompt on WebGPU).
- **Single Orthogonal Rotation & Language-Free Behavior Policy (`behavior-policy.js`, `latent-viz.js`, `model/arena_policy.{json,bin}` = 5.36 MB):**
  - Unsupervised compositional dynamics manifold (`dyn_feats_comp`, post-startup `t=28..80` kinematic features with cube-moved masking so untouched `c0` never leaks, `112D` gently regularized PCA `reg_t=4.0, reg_v=0.2`).
  - Ships 6 FP32 orthogonal rotation matrices `R_N` (`N ∈ {30, 100, 300, 1000, 23503, shuffled}`), a 1,600-clip unlabeled manifold cloud for 2D PCA visualization & Nadaraya-Watson denoising (`top-10, beta=18`, zero text/labels), and `BehaviorPolicy` (`GRU(512)` + 3 FiLM-SwiGLU ResBlocks, 33D foveated obs `tanh((cube−eff)/0.04)`, top-4 unsupervised neighbor swapping + 2,200 language-free DAgger rollouts).
- **Visual Cube Perception (`model.js`, `render.js`, `model/weights.{json,bin}` = 11.35 MB):**
  - Frozen LeWM `ViT-tiny` (5.50M) + photometric-robust `Readout2` (1.65M, 0.51 cm median Three.js-to-MuJoCo parity) reading live 3D cube pose strictly from the `224×224` offscreen front camera.
- **Measured (quantized int8 browser weights, strict 80-word zero-leakage ban):**
  - Held-out alignment (`2,500` val clips + `37` strictly zero-shot prompts): `N=23,503` **95.5% val family / 83.3% gripper / FOSCTTM 0.030 / 25/37 fam (22/37 full multi-factor)** vs `Random-LM` 16/37 (12 full) and `shuffled` **7.8% / FOSCTTM 0.497 / 1/37**.
  - Closed-loop MuJoCo physics across 24 strictly zero-shot commands (3 random-start trials each): **19/24 (79.2%)** succeeded physically (`pump your hand like fists` 3/3 `z_span=55cm grip=0.98`, `throw cube` 3/3 `3.3 m/s`, `rotate around your base` 3/3 `272°`, `slowly circle down low with your claw closed` 3/3, `twist your wrist fast up high with closed hand` 3/3, `wiggle your claws open and closed` 3/3, `boop the red square` 3/3, `lift & hold` 3/3, `lift & drop` 3/3) vs **3/24 (12.5%)** for `shuffled`.

```bash
node world-model/tools/parity_arena.mjs           # gte-small (1.3e-4), R orthogonality (3.1e-8), GRU policy (1.8e-3)
node world-model/tools/chrome_test.mjs comp       # Live Chrome WebGPU physics verification (throw/fist-pump/spin/circle/place)
```

## Shadow Hand Rubik's Cube (`/rubiks-hand/`)

A 20-actuator Shadow Dexterous Hand (MuJoCo Menagerie) solving a physically articulated 26-cubelet 3×3×3 Rubik's cube (free core + 6 center hinges + 20 ball-joint beveled cubelets, zero cube motors) live in the browser via `@mujoco/mujoco@3.14.0` WebAssembly, Three.js, pure-JS PPO MLP policies, and a zero-dependency pure-JS Two-Phase Kociemba solver.

- **Physics & Full Cube State:** `robot/shadow_rubik.xml` (`nq=117, nv=96, nu=20, dt=0.004, SUBSTEPS=5`, 50 Hz EMA-filtered joint control `alpha=0.4`, `condim=3, priority=1` on hand vs `condim=1, priority=0` on beveled cubelets; ~15× real-time in WASM). `cube-state.js` / `training/cube_state.py` apply exact Singmaster moves to `qpos[31:117]` and decode the live 54-sticker state directly from the 20 physical cubelet quaternions. `kociemba.js` runs a **6-coset (3 $SO(3)$ axes × forward/inverse) drop-risk-aware Kociemba search** with commuting opposite-face reordering (cutting 180° flips in half to `0.67`/solve and 12-move plans from `20.8 → 15.5 QTM`).
- **Two-Policy Canonical-Manifold + DAgger DR Architecture (`rubik-env.js`, `policy.js`, `training/train_dagger.py`, `training/cpu_eval.py`):**
  - Weights live on Hugging Face (`elichen77/personal-site-models/rubiks-hand/model/`, pinned to commit `96825dcc4909c4b799e75a77e71050857c5b15e6` in `MODEL_FILES` in `main.js`; local `policy.{json,bin}` are gitignored and used by `tools/eval.mjs`).
  - `Reorient` (`140D`, MLP `512-256-128` ELU+tanh, 934 KB `model/reorient/policy.{json,bin}`): rotates any target face normal to `+Z` with a 90°-periodic yaw harmonic while locking all 6 faces (`wrap90 = 0`).
  - `Twist` (`143D`, MLP `512-256-128` ELU+tanh, 940 KB `model/twist/policy.{json,bin}`): clamps the bottom two layers and turns the top face ±90° (or snaps skewed slices back to `round90`).
  - **Controller recovery (`CubeSolverController` in `rubik-env.js`):** (1) early palm-drift + tilt bailout (`dotZ < 0.62 || posDist > 0.075`), (2) live center-angle state-sync verification after every move (instant replan on accidental slice slips), and (3) **Twist-to-Straighten recovery** (when a slice is skewed `> 0.22 rad`, orient that face to `+Z` and invoke `Twist` with `goalAngle = round90` instead of asking `Reorient` to flip a 45°-jammed cube).
  - **Training findings (`mujoco-warp` on Colab L4, `N=2048`, `~11–14.5k fps`):** (1) MuJoCo-Warp `nconmax=200, njmax=450` are *per-world* (smaller values silently drop contacts and cause ghost cubelets); (2) long-horizon semi-MDP fine-tuning either speed-hacked Warp contacts (sim-to-WASM regression) or stalled under heavy drop penalties; (3) **DAgger Episodic Specialist PPO (`train_dagger.py`)** harvesting real post-twist exits, bailout catches, `X2` double turns, pre-drop hard negatives, and physically exact 26-cubelet skewed-slice straightening starts (`±15°–44°`) under Sim-to-WASM physics DR (`EMA ∈ [0.30, 0.50]`, `act_scale ∈ [0.92, 1.08]`, lateral/rotational slip micro-impulses, obs noise) with live native C-MuJoCo gating (`cpu_eval.py`) doubled native 25-move solve rate (`35.4% → 79.2%`) and pushed full 20-move WASM solves from `45% → 81%`.
- **Measured Performance (MuJoCo WASM, `model/metrics.json`):**
  - Weight/obs parity: `reorient` `1.11e-6` PASS, `twist` `1.49e-6` PASS.
  - Standalone: Reorient **40/40 (100.0%, 0.35s)**, Twist from Reorient handover **40/40 (100.0%, 0 drops, 0.77s)**.
  - End-to-end closed-loop solves: 5-move **46/50 (92.0%, 7.1s)**, 12-move **27/30 (90.0%, 20.6s)**, Full 20-move **81/100 (81.0%, 32.4s across 4 seeds; 17/20 = 85.0% on v1's seed 320)**.

```bash
node rubiks-hand/tools/eval.mjs --parity --reorient 40 --twist 40   # parity + standalone benchmarks
node rubiks-hand/tools/eval.mjs --solve 20 --scramble 5             # end-to-end multi-move WASM solves
node rubiks-hand/tools/chrome_test.mjs                              # headless Metal Chrome render & solve test
```

## Magic Piano (`/ai-piano/`)

Piano Genie–style discrete-bottleneck autoencoder (Donahue, Simon, & Dieleman, IUI 2019, arXiv:1810.05246) trained from scratch on **MAESTRO v3.0.0** (962 train / 137 val / 177 sealed test performances, 7.04M notes) on Colab T4, running purely client-side in zero-dependency JS (`decoder.js`) with a polyphonic Salamander Grand Piano Web Audio engine (`audio.js`) and minimalist 88-key frosted-glass instrument UI (`index.html`, `styles.css`, `app.js`).

- **Architecture & Training (`training/{common,data,model,eval_suite,train,export}.py`):**
  - Training-only 2-layer BiLSTM encoder (`hidden=192`/dir) → **1D IQAE** 8-button straight-through bottleneck (`[-1, 1]` scalar preserving reconstruction gradient into the encoder, range penalty `max(|z| - 1, 0)^2`, button-scale contour hinge `relu(0.5 - sign(dp)*(u_t - u_{t-1}))^2` excluding within-chord pairs and fading across `0.5–1.0s` rests, plus a `0.1` same-pitch repeat penalty).
  - **Counterfactual CDF ordering loss:** clones exact detached pre-keypress `(h1, c1, h2, c2)` states via segmented cuDNN scans, evaluates all 8 buttons in parallel, and penalizes first-order stochastic dominance inversions `sum_k relu(F_{b+1}(k) - F_b(k))` plus a gentle mid-register separation floor.
  - **Causal timing & chords (`common.py` mirrored bit-for-bit in `decoder.js`):** measured onset order (no ascending sort window; exact ties shuffled per crop in train, fixed seed in val/test), anchored 20 ms near-onset chord-continuation flag + 32 log-spaced `Δt` buckets (`timing_vocab=64`), legal full-crop transposition within MIDI `21..108`, and `0.95–1.05×` tempo jitter.
  - **Exported browser model (`model/decoder.{json,bin}`, 7.3 MiB fp32):** causal `LSTM(384) → LSTM(384) → Linear(88)` + detached `VelocityHead` `p(vel_bin | h2_t, emitted_pitch_t)` (val MAE `11.85` MIDI units). Also ships `model/examples.json` (6 held-out validation excerpts for live Original-vs-8-Button A/B playback) and `model/golden_traces.json`.
- **Measured Results (MAESTRO v3.0.0, `T = 0.25`):**
  - 2×2 controlled ablation (`LSTM-192`, 137 val pieces): IQAE beat Tanh-FSQ (`1.731` vs `1.850` bits/note; `H_btn 2.997` vs `2.984`); counterfactual CDF dropped mid-register sweep wrong-direction rate from `0.07% → 0.00%` and cut 4-button motif edit distance (`1.01 → 0.92`) with zero perplexity penalty (`3.32`).
  - Scale-up (`L=256`, 14k steps, IQAE + CDF): `LSTM-256` reached val NLL `1.574` bits (`ppl 2.98`, top-1 `62.7%`); shipped `LSTM-384` reached val NLL `1.513` bits (`ppl 2.85`, top-1 `64.2%`, top-5 `95.7%`).
  - **Sealed test split (177 unseen pieces, `model/sealed_test_eval.json`):** NLL **`1.395` bits/note (`ppl 2.63`)**, top-1 **`67.2%`**, top-5 **`96.2%`**, encoder reversals `0.05%`, button entropy `2.997 / 3.000` bits, Tier-2 counterfactual adjacent inversions `0.00%` (`1W = 0.0000 st`), Tier-3 mid-register sweeps `0.00%` wrong / `99.1%` strict, adjacent trills `95.2%`, 3-button chords (all 6 arrival orders `≤ 20 ms`) `0.00%` duplicates.
  - **Export parity & latency:** `max_logits_err = 3.815e-6`, `max_state_err = 1.192e-6`, `max_vel_err = 1.763e-5` across 182 golden steps (`0` mismatches); Node p50 `1.14 ms` / p99 `1.25 ms`; headless Chrome p50 `1.2 ms` / p99 `1.3 ms`.

```bash
node ai-piano/tools/parity.mjs ai-piano/model      # Python<->JS parity + Node latency gate
node ai-piano/tools/chrome_test.mjs                # Headless Chrome runtime, audio & contour check
```

## Snake Transformer (`/snake-transformer/`)

A 4-layer transformer policy (565k parameters, trained in `~/code/perfect_snake/transformer_snake`, checkpoint `p12m_opening_cycle_pressure_v1/cy_5m/final.pt`) plays 20x20 Snake. The page explains its moves with tests on the board, not with attention (rebuilt 2026-12-21).

- **What it learned (101 games, `tools/measure.py`):** a one-way lap (along the walls, comb teeth toward the centre), the same in every game. Moves match the lap from *other* games 26% of the time below 20 cells and 87-90% above 200. Moving the food changes 62% of moves below 20 cells, 19% at 60-120, 0.4% above 360. The length input works as a switch (snakes below 20 cells that are told 360 change 58% of moves).
- **What it ignores:** body ages (<= 1% of moves), stall timer, position inputs (one-cell shift <= 5%).
- **What did not hold up, don't put it back:** the attention heatmap (rank correlation with causal effect 0.28, distance to head 0.35); a linear probe for the future route (no better than nearness within 16 moves); "the body steers it": erasing the body changes ~70% of long-snake moves, but that board is unnatural, and a real body from another game at the same spot changes only 2-9%.
- **The board shows what this move depends on, right now (Eli, 2026-12-21: a user who pauses must be able to make sense of it).** `boardTests` in `app.js` changes one place at a time: food to 8 other cells, each empty cell blocked, each body cell erased with 3 on each side (~405 boards). Brightness = share of the move's lead over the runner-up that is lost; 1 = another move. The map shows only while paused (food first, then nearest to the head; ~0.7 s for the whole board). Static lap arrows and a body colored by reason were tried first and dropped: they read as fixed moves per tile. The lap is now only a figure under "How I know".
- **Full speed (2026-12-21):** playing runs one board per move, ~650 moves/s at 60 fps (Max, the default); `run()` in `app.js` is the one loop (plays, or tests the board when paused) and `paint()` draws once per frame. In `transformer-agent.js` one workgroup handles one cell and splits its rows over threads: one board 10 ms -> 1.5 ms. The older layout (one thread per cell) was faster per board only in batches of 16-32 (1.0 vs 1.7 ms). Every shader loop is bounded; JS fallback ~0.2 s per board. Clicking the chart jumps into the recorded game in `data/explain.json`.

```bash
cd snake-transformer
node tools/parity.mjs            # JS vs PyTorch (tools/ref.json): must print PASS
node tools/chrome.mjs shot.png   # WebGPU vs PyTorch, all jumps, full map, food drag, speed, end of a game
# tools/measure.py: header lists the commands that regenerate data/explain.json and the article's numbers
```
