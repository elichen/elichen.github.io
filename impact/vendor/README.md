Impact serves its rendering and physics runtimes from the same origin as the
page. The files below are unmodified extracts from the published npm packages.
No bundler or install step is needed to serve the demo.

- [three@0.170.0](https://www.npmjs.com/package/three/v/0.170.0) supplies
  `build/three.module.min.js`, `examples/jsm/controls/OrbitControls.js`,
  `examples/jsm/environments/RoomEnvironment.js` and the MIT license.
  The import map in `../index.html` points to these local modules.
- [@mujoco/mujoco@3.14.0](https://www.npmjs.com/package/@mujoco/mujoco/v/3.14.0)
  supplies the single-threaded `mujoco.js` and `mujoco.wasm`. Keep the two
  files together. The Apache license is from the
  [3.14.0 source](https://github.com/google-deepmind/mujoco/blob/3.14.0/LICENSE)
  and the third-party notices are from the
  [3.14.0 release](https://github.com/google-deepmind/mujoco/releases/tag/3.14.0).

When updating MuJoCo, change both the import in `../physics.js` and the
WebAssembly preload in `../index.html`. Run `node impact/tools/chrome_test.mjs`
from the repository root to verify startup with jsDelivr blocked.
