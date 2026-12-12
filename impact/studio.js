// Display surfaces for the acoustic bench. The solver and the mode view still
// use the original finite element meshes and their vertex ordering.
import * as THREE from 'three';

export function lightStudio(scene, renderer) {
  // Large softboxes, two narrow strips and a low bounce card. Reflections
  // in the metal and glass pick up their shape even when the camera turns.
  const studio = new THREE.Scene();
  studio.background = new THREE.Color(0x16171b);
  const plane = new THREE.PlaneGeometry();
  function softbox(x, y, z, w, h, power, color = 0xffffff) {
    const panel = new THREE.Mesh(plane, new THREE.MeshBasicMaterial({ color }));
    panel.material.color.multiplyScalar(power);
    panel.position.set(x, y, z);
    panel.scale.set(w, h, 1);
    panel.lookAt(0, 0, 0);
    studio.add(panel);
  }
  softbox(-4, 2.1, 1.5, 2.6, 5.5, 6, 0xfff5eb);
  softbox(-4, 1, -0.65, 0.22, 5, 16);
  softbox(-1.4, 3, -3.7, 4.5, 3, 3.2, 0xe7ebff);
  softbox(-1, 0.3, -4, 0.25, 4, 6, 0xe0f6ff);
  softbox(2.8, -1.25, -3.1, 1.2, 0.28, 4, 0xd6ebff);
  softbox(3.6, 1.3, -2.8, 1.05, 5.4, 9, 0xfff0da);
  softbox(4, 0.6, 0, 0.35, 5, 5);
  softbox(2.5, 2, 3.5, 2.5, 4.2, 1.1, 0xe9f1ff);
  softbox(-0.6, 5, 0, 5, 3.8, 2.4);
  softbox(-2.2, 0, 3.8, 0.22, 3.8, 0.7, 0xd2e3f7);
  softbox(0, -4, 0, 10, 10, 0.26, 0xd4b192);
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(studio, 0.01).texture;
  pmrem.dispose();
  plane.dispose();
  for (const panel of studio.children) panel.material.dispose();

  // Draw the sweep inside WebGL so the same light falls behind refractive
  // surfaces. A trace of dither keeps dark gradients free of color bands.
  const sweep = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
    depthWrite: false,
    depthTest: false,
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 1., 1.);
      }`,
    fragmentShader: `
      varying vec2 vUv;
      void main() {
        vec2 p = (vUv - vec2(.452, .553)) * vec2(1., 1.18);
        float light = exp(-dot(p,p) * 11.);
        float grain = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584))));
        vec3 color = mix(vec3(.056,.057,.062), vec3(.29,.29,.304), light);
        gl_FragColor = sRGBTransferEOTF(vec4(color + (grain - .5) * .006, 1.));
        #include <colorspace_fragment>
      }`,
  }));
  sweep.frustumCulled = false;
  sweep.renderOrder = -100;
  scene.add(sweep);

  // A soft shadow anchors the slab to the sweep from every viewing angle.
  const shadow = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.5), new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    vertexShader: `
      varying vec2 p;
      void main() {
        p = position.xy;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      varying vec2 p;
      void main() {
        float d = length(max(abs(p - vec2(.006,.003)) - vec2(.272,.211), 0.));
        gl_FragColor = vec4(0., 0., 0., .54 * exp(-d * 75.) + .46 * exp(-d * 20.));
      }`,
  }));
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = -0.0321;
  shadow.renderOrder = -1;
  scene.add(shadow);

  const key = new THREE.DirectionalLight(0xfff5e9, 2.5);
  key.position.set(-0.72, 1.25, 0.35);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  Object.assign(key.shadow.camera, { left: -0.45, right: 0.45, top: 0.45, bottom: -0.45, near: 0.1, far: 3 });
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.bias = -0.00035;
  key.shadow.normalBias = 0.0006;
  key.shadow.radius = 6;
  scene.add(key);

  const rim = new THREE.DirectionalLight(0xffecd5, 0.85);
  rim.position.set(0.9, 0.65, -0.9);
  scene.add(rim);
}

// Deterministic value noise shared by the surface textures.
const noiseGrid = new Float32Array(256 * 256);
let seed = 7301;
for (let i = 0; i < noiseGrid.length; i++) {
  seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
  noiseGrid[i] = seed / 4294967296 - 0.5;
}
function noise(x, y) {
  const ix = Math.floor(x), iy = Math.floor(y);
  const a = ix & 255, b = (ix + 1) & 255, c = (iy & 255) * 256, d = ((iy + 1) & 255) * 256;
  const u = x - ix, v = y - iy;
  const tx = u * u * (3 - 2 * u), ty = v * v * (3 - 2 * v);
  return (noiseGrid[a + c] * (1 - tx) + noiseGrid[b + c] * tx) * (1 - ty)
       + (noiseGrid[a + d] * (1 - tx) + noiseGrid[b + d] * tx) * ty;
}

function texture(size, paint) {
  const pixels = new Uint8ClampedArray(size * size * 4);
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      paint(pixels, i, x / size, y / size);
      pixels[i + 3] = 255;
    }
  }
  const map = new THREE.DataTexture(new Uint8Array(pixels.buffer), size, size);
  map.wrapS = map.wrapT = THREE.RepeatWrapping;
  map.generateMipmaps = true;
  map.magFilter = THREE.LinearFilter;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  map.needsUpdate = true;
  return map;
}

function woodTexture() {
  return texture(1024, (p, i, u, v) => {
    const grainBend = (v - 0.5) * Math.exp(-((u - 0.28) ** 2) * 11 - (v - 0.5) ** 2 * 24);
    const y = v + 0.27 * grainBend + 0.058 * noise(u * 3, v * 4) + 0.004 * noise(u * 8, v * 16)
              + 0.00045 * noise(u * 40, v * 80);
    const ring = y * 26 + 0.8 * noise(u * 2, y * 13);
    const grain = Math.pow(0.5 + 0.5 * Math.cos(ring * Math.PI * 2), 6);
    const pores = Math.max(0, noise(u * 68, y * 670) + noise(u * 8, y * 440) - 0.28);
    const value = 28 * noise(u * 3, y * 11) + 34 * noise(u * 4, y * 108)
      + 29 * noise(u * 15, y * 520) + 13 * noise(u * 510, v * 1000) - 15 * grain - 88 * pores;
    p[i] = 185 + value;
    p[i + 1] = 127 + value;
    p[i + 2] = 79 + value * 0.87;
  });
}

function marbleTexture() {
  return texture(512, (p, i, u, v) => {
    const bend = noise(u * 6, v * 7) + noise(u * 16, v * 16) * 0.28 + noise(u * 60, v * 60) * 0.06;
    const vein = Math.abs(Math.sin((u * 2.6 + v * 3.2 + bend) * Math.PI));
    const l = 201 + Math.pow(vein, 0.25) * 37 + 12 * bend - 24 * Math.exp(-vein * 45);
    p[i] = l;
    p[i + 1] = l - 1;
    p[i + 2] = l + 1;
  });
}

// Small radiused edges catch light on the block and tabletop. Position the
// grain continuously on the top, front and sides using the unrounded faces.
export function roundedBox(width, height, depth, radius) {
  const geo = new THREE.BoxGeometry(width, height, depth, 7, 7, 7);
  const { position, normal, uv } = geo.attributes;
  const point = new THREE.Vector3(), inner = new THREE.Vector3(), n = new THREE.Vector3();
  const dir = new THREE.Vector3();
  const half = new THREE.Vector3(width, height, depth).multiplyScalar(0.5).subScalar(radius);
  for (let i = 0; i < position.count; i++) {
    point.fromBufferAttribute(position, i);
    n.fromBufferAttribute(normal, i);
    for (const k of ['x', 'y', 'z']) {
      const extent = half[k] + radius;
      const ratio = point[k] / extent;
      const s = Math.sign(ratio);
      inner[k] = s * half[k];
      point[k] = inner[k] + s * (Math.abs(ratio) - 1/7) * 7/6 * radius;
    }
    dir.subVectors(point, inner).normalize();
    point.copy(inner).addScaledVector(dir, radius);
    const { x, y, z } = point;
    const u = n.x ? z / width : x / width;
    const v = n.y ? z / depth : (y - height / 2) / depth;
    const scale = width < 0.3 ? 0.62 : 1;
    uv.setXY(i, scale * u + 0.5, scale * v + 0.5);
    position.setXYZ(i, x, y, z);
    normal.setXYZ(i, dir.x, dir.y, dir.z);
  }
  return geo;
}

// Fillet the corners of the measured profile, keeping the lip and foot crisp.
function vessel(data, key) {
  const profile = data.profile_rz.map(([r, z]) => new THREE.Vector2(r, z - data.com[2]));
  if (key === 'brass_bell') {
    // Turned bands at the shoulder and flared mouth, within 1 mm of the FEM profile.
    const at = (r, h) => new THREE.Vector2(r * .001, h * .001 - data.com[2]);
    profile.splice(7, 0, at(61, 11.2), at(62.2, 10.7), at(62.6, 9.6), at(62, 9.1),
      at(63, 6.5), at(64.5, 5), at(65, 3.1));
    profile.splice(3, 0, at(29.1, 116.2), at(30, 116), at(30.2, 115), at(29.7, 114.5));
  }
  const points = [profile[0]];
  for (let i = 1; i < profile.length - 1; i++) {
    const p = profile[i], prev = profile[i - 1], next = profile[i + 1];
    const length = Math.min(p.distanceTo(prev), p.distanceTo(next));
    const inset = Math.min(length * 0.48, 0.025);
    const start = p.clone().lerp(prev, inset / p.distanceTo(prev));
    const end = p.clone().lerp(next, inset / p.distanceTo(next));
    points.push(...new THREE.QuadraticBezierCurve(start, p, end).getPoints(7));
  }
  points.push(profile.at(-1));
  if (key === 'brass_bell') points.reverse();
  const geo = new THREE.LatheGeometry(points, 112);
  if (key === 'composite_goblet') {
    const split = points.findIndex(p => p.y + data.com[2] > 0.095);
    // Pack all brass faces first and crystal second for two draw calls.
    const old = geo.index.array;
    const indices = new old.constructor(old.length);
    const row = 6 * (points.length - 1);
    const baseCount = 6 * split;
    let foot = 0, bowl = 112 * baseCount;
    for (let i = 0; i < old.length; i += row) {
      indices.set(old.subarray(i, i + baseCount), foot);
      indices.set(old.subarray(i + baseCount, i + row), bowl);
      foot += baseCount;
      bowl += row - baseCount;
    }
    geo.index.array = indices;
    geo.addGroup(0, foot, 0);
    geo.addGroup(foot, bowl - foot, 1);
  }
  return geo;
}

export function displayGeometry(data, key) {
  if (data.profile_rz) return vessel(data, key);
  if (key === 'oak_block') return roundedBox(0.145, 0.042, 0.068, 0.002);
  if (key === 'composite_hammer') {
    const handle = roundedBox(0.202, 0.022, 0.018, 0.004).translate(-0.029 - data.com[0], 0, 0);
    const head = roundedBox(0.030, 0.028, 0.088, 0.0016).translate(0.087 - data.com[0], 0, 0);
    const geo = new THREE.BufferGeometry();
    for (const [name, attr] of Object.entries(handle.attributes)) {
      const values = new Float32Array([...attr.array, ...head.attributes[name].array]);
      geo.setAttribute(name, new THREE.BufferAttribute(values, attr.itemSize));
    }
    const offset = handle.attributes.position.count;
    geo.setIndex([...handle.index.array, ...head.index.array.map(i => i + offset)]);
    geo.addGroup(0, handle.index.count, 0);
    geo.addGroup(handle.index.count, head.index.count, 1);
    return geo;
  }
  if (key === 'steel_ball' || key === 'glass_marble') {
    return new THREE.SphereGeometry(key === 'steel_ball' ? 0.014 : 0.012, 40, 28);
  }
  return null;
}

export function studioMaterials() {
  const wood = woodTexture();
  const brushed = texture(256, (p, i, u, v) => {
    p[i] = p[i + 1] = p[i + 2] = 175 + noise(u * 6, v * 256) * 48 + noise(u * 236, v * 256) * 30;
  });
  brushed.colorSpace = THREE.NoColorSpace;
  brushed.repeat.set(1, 3);
  const glass = new THREE.MeshPhysicalMaterial({
    color: 0xf6fcff, transmission: 1, roughness: 0.008, ior: 1.52, thickness: 0.0038,
    attenuationColor: new THREE.Color(0xa1d5ed), attenuationDistance: 0.13,
    envMapIntensity: 1.65, clearcoat: 0.18, clearcoatRoughness: 0.02, side: THREE.DoubleSide,
    transparent: true, opacity: 0.58, toneMapped: false,
  });
  // A cool grazing reflection catches the edges of both thin glass walls.
  glass.onBeforeCompile = shader => {
    shader.fragmentShader = shader.fragmentShader.replace('#include <opaque_fragment>', `
      float edge = pow(max(0., 1. - abs(dot(normal, geometryViewDir))), 4.);
      outgoingLight += vec3(.40, .53, .66) * edge;
      diffuseColor.a = .27 + .66 * clamp(1.25 * length(totalSpecular) + edge, 0., 1.);
      #include <opaque_fragment>
    `);
  };
  const glassMarble = glass.clone();
  glassMarble.setValues({ transparent: false, opacity: 1, toneMapped: true, color: 0x45a3cf, thickness: 0.029, ior: 1.58, envMapIntensity: 3, side: THREE.FrontSide });
  const glassTable = glass.clone();
  glassTable.setValues({ transparent: false, opacity: 1, toneMapped: true, color: 0xdcebf4, thickness: 0.028, transmission: 0.86 });
  return {
    glass,
    glass_marble: glassMarble,
    ceramic: new THREE.MeshPhysicalMaterial({
      color: 0xe4dbcb, envMapIntensity: 0.51, roughness: 0.21, clearcoat: 0.65, clearcoatRoughness: 0.11,
    }),
    brass: new THREE.MeshStandardMaterial({
      color: 0xeab763, metalness: 0.97, envMapIntensity: 0.52, roughness: 0.44, roughnessMap: brushed,
    }),
    steel: new THREE.MeshStandardMaterial({
      color: 0xd7dfe9, metalness: 1, roughness: 0.155, roughnessMap: brushed,
    }),
    oak: new THREE.MeshStandardMaterial({
      map: wood, envMapIntensity: 0.38, roughness: 0.5, bumpMap: wood, bumpScale: 0.00012,
    }),
    table_oak: new THREE.MeshStandardMaterial({
      map: wood, color: 0x999999, envMapIntensity: 0.27, roughness: 0.55, bumpMap: wood, bumpScale: 0.00025,
    }),
    table_marble: new THREE.MeshStandardMaterial({
      map: marbleTexture(), roughness: 0.32, metalness: 0.02,
    }),
    table_steel: new THREE.MeshStandardMaterial({
      color: 0xb9bfc7, metalness: 0.88, roughness: 0.54, roughnessMap: brushed,
    }),
    table_glass: glassTable,
    heatmap: new THREE.MeshStandardMaterial({
      vertexColors: true, roughness: 0.48, envMapIntensity: 0.45, side: THREE.DoubleSide,
    }),
  };
}

// Render distance above the worktop from underneath. Sampling several
// mip levels gives a tight contact edge and a much softer ambient shadow.
export function contactShadows(renderer, scene, materials) {
  const camera = new THREE.OrthographicCamera(-0.28, 0.28, 0.22, -0.22, 0.002, 0.402);
  camera.position.y = -0.002;
  camera.up.set(0, 0, 1);
  camera.lookAt(0, 0, 0);
  camera.layers.set(1);
  const target = new THREE.WebGLRenderTarget(512, 400, {
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
  });
  const depth = new THREE.ShaderMaterial({
    side: THREE.DoubleSide,
    vertexShader: `
      void main() {
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.);
      }`,
    fragmentShader: `
      void main() {
        float h = gl_FragCoord.z * .4;
        gl_FragColor = vec4(exp(-h * 60.), exp(-h * 13.), 0., 1.);
      }`,
  });
  for (const [name, mat] of Object.entries(materials)) {
    if (!name.startsWith('table_')) continue;
    mat.onBeforeCompile = shader => {
      shader.uniforms.occlusion = { value: target.texture };
      shader.vertexShader = 'varying vec3 surface;\n' + shader.vertexShader.replace(
        '#include <begin_vertex>', '#include <begin_vertex>\n surface = position;'
      );
      shader.fragmentShader = 'uniform sampler2D occlusion; varying vec3 surface;\n' +
        shader.fragmentShader.replace('#include <opaque_fragment>', `
          vec2 st = surface.xz / vec2(.56,.44) + .5;
          float contact = textureLod(occlusion, st, 1.5).r * .55
                        + textureLod(occlusion, st, 3.5).r * .49
                        + textureLod(occlusion, st, 5.).g * .47;
          float top = smoothstep(.012, .016, surface.y);
          float edge = smoothstep(.15, .69, length((st - .5) * vec2(.95,1.2)));
          outgoingLight *= mix(.52, (1. - edge * .64) * max(.04, 1. - contact), top);
          #include <opaque_fragment>
        `);
    };
  }

  return () => {
    renderer.setRenderTarget(target);
    scene.overrideMaterial = depth;
    renderer.render(scene, camera);
    scene.overrideMaterial = null;
    renderer.setRenderTarget(null);
  };
}
