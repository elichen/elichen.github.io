# Portals

Open [Neon District](https://elichen.github.io/portals/#neon-district) or [North Pole](https://elichen.github.io/portals/#north-pole). Choose **Enable camera**, face the screen for a moment, then lean sideways, up, down, forward or back. Press **R** to set a new center. Fullscreen hides the controls after a few seconds. Move the pointer or tap to bring them back.

The camera is optional. Move a mouse or drag on a touchscreen to look around. Use the scroll wheel or pinch to change the viewing distance.

| Keys | Action |
| --- | --- |
| C, M, F | Toggle the camera, sound or fullscreen |
| R | Recenter |
| 1–9 | Jump to a scene |
| [ and ] | Previous and next scene |
| Arrow keys, + and − | Move sideways, vertically or in depth with the camera off |

The app loads the tracking model from this site only after camera access is granted. It processes one viewer locally, sends no frames to a server and saves no video. Switching tabs or turning off tracking releases the camera and terminates the worker. Sound starts muted. View settings control movement sensitivity, ambient animation and the scene's weather.

## Local development

Run these commands from the repository root. The browser app needs no build step. Use a recent Node.js release for the tests.

```sh
node --test portals/tests/*.mjs
python3 -m http.server 8000 --bind 127.0.0.1
```

Open [the local app](http://127.0.0.1:8000/portals/). Camera access needs HTTPS or a loopback address. Without WebGL 2 the gallery displays still previews.

## Adding a scene

Create a module in [scenes](scenes) and add a corresponding object to the `scenes` array in [scenes/index.js](scenes/index.js). The first entry is the default. Keep IDs stable because the URL hash selects a scene. The picker, shortcuts, deep links and scene cache all use this array.

```js
{
    id: 'observatory',
    name: 'Observatory',
    preview: 'assets/observatory-preview.webp',
    load: () => import('./observatory.js'),
}
```

Use a landscape preview of the rendered scene, around 8∶5. Optional fields are `accent` for the UI color, `weather` for the effect switch label and `audio` for a looping sound file. Asset URLs are relative to the page. The module import is relative to the registry.

A scene factory can be synchronous or asynchronous. Only a Three.js scene named `world` is required. For example, this small `scenes/observatory.js` module places three rings at different depths.

```js
import * as T from '../vendor/three/three.module.min.js';

export default function observatory() {
    const world = new T.Scene();
    world.background = new T.Color(0x060c20);
    const rings = [-3.5, -7, -14].map((z, i) => {
        const ring = new T.Mesh(
            new T.TorusGeometry(1 + i, .05, 12, 96),
            new T.MeshBasicMaterial({ color: [0x67edff, 0xffba43, 0xe35cff][i] }),
        );
        ring.position.set(0, 1.6, z);
        world.add(ring);
        return ring;
    });
    return {
        world,
        update({ time }) {
            rings.forEach((ring, i) => { ring.rotation.y = Math.sin(time + i) * .55; });
        },
    };
}
```

- The camera looks along negative Z from `(0, elevation, 0)` with Y up. The fixed window is at Z = −4.5. Objects closer than the window appear to come forward. Leave room at the edges for off-center views.
- The optional `elevation`, `horizon` and `bloom` values default to 1.6, 0.55 and 0.45. Horizon is the fraction of window height above the straight-ahead ray.
- The renderer calls `update({ time, weather, shape, pixels, camera })` before drawing. Time is in seconds and pauses with ambient motion. Shape includes width, height and a `narrow` factor from 0 to 1 for portrait compositions. Pixels is the render height. The shared renderer owns projection, lighting effects and the render loop.
- For planar reflections, see the `floor` mesh in [Neon District](scenes/city.js) and its shader in [weather.js](weather.js). For an example with a single render pass before postprocessing, see [North Pole](scenes/pole.js).
- The cache keeps two scenes. On eviction the gallery releases unused geometry, materials, textures and instanced meshes. Supply `dispose()` for anything else the scene owns.

## Tracking and latency

[view.js](view.js) estimates the eye midpoint and uses cheek and eye widths to estimate relative depth. It builds an asymmetric frustum through a fixed screen rectangle for every frame. Leaning closer exposes more of the world behind the window.

[MediaPipe smooths single-face video landmarks](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Web). [motion.js](motion.js) adapts the response to speed and briefly extrapolates between camera samples. It limits prediction to 36 ms and reduces it during stops. This approach draws on [speed-adaptive filtering](https://github.com/casiez/OneEuroFilter) and [head-tracked window implementations](https://github.com/VintagePhebe/head-tracked-3d-display).

[tracking.js](tracking.js) transfers only one frame at a time to [face-worker.js](face-worker.js). It reads [video frames directly from the camera track](https://developer.mozilla.org/en-US/docs/Web/API/MediaStreamTrackProcessor) where available and falls back to video callbacks and transferable bitmaps. The render loop stays independent of detection.

While the camera is active, View settings shows detection frequency, average worker round-trip time and rendered frames per second. The worker timer excludes camera capture, display scanout and prediction. To compare motion response across versions, replay the same video with known periodic movement, align its frame timestamps with the view used on each draw, and compare phase shifts. Check stillness, reversal and tracking loss separately.

## Bundled resources

- [Three.js r170](https://github.com/mrdoob/three.js/tree/r170) and its [license](vendor/three/LICENSE).
- [MediaPipe Tasks Vision 0.10.35](https://www.npmjs.com/package/@mediapipe/tasks-vision/v/0.10.35), [Face Landmarker float16 v1](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) and [notices](vendor/vision/LICENSE).
- [Manrope](vendor/fonts/manrope-license.txt), [IBM Plex Mono](vendor/fonts/ibm-plex-mono-license.txt) and a [Noto Sans JP](vendor/fonts/noto-sans-jp-license.txt) subset for signs.
- [Original artwork and generation prompts](assets/README.md). The two 30-second ambience loops were generated with Sound and crossfaded for seamless playback.
