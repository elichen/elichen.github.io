// The grid and the ink share the linkage's drawing plane. A straight-down
// pass records the distance to the underside of each part, in linkage units.
import * as THREE from 'three';

export class DrawingBoard {
  constructor(renderer, scene) {
    this.renderer = renderer;
    this.scene = scene;
    this.camera = new THREE.OrthographicCamera();
    this.camera.up.set(0, 0, 1);
    this.camera.layers.set(1);
    this.target = new THREE.WebGLRenderTarget(1024, 1024, {
      generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter,
    });
    this.height = new THREE.ShaderMaterial({
      uniforms: { unit: { value: 1 } },
      side: THREE.DoubleSide,
      vertexShader: `
        varying float h;
        uniform float unit;
        void main() {
          vec4 world = modelMatrix * vec4(position, 1.);
          h = world.y / unit;
          gl_Position = projectionMatrix * viewMatrix * world;
        }`,
      fragmentShader: `
        varying float h;
        void main() {
          // Weights for the mounting feet, belt drives and elevated bars.
          float mid = smoothstep(.02, .17, h);
          float high = smoothstep(.2, .55, h);
          gl_FragColor = vec4(1. - mid, mid - high, high, 1.);
        }`,
    });
    this.uniforms = {
      spacing: { value: 1 },
      occlusion: { value: this.target.texture },
      center: { value: new THREE.Vector2() },
      span: { value: 1 },
      unit: { value: 1 },
      shadows: { value: false },
    };
    this.surface = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShaderMaterial({
      uniforms: this.uniforms,
      depthWrite: false,
      vertexShader: `
        varying vec2 surface;
        void main() {
          vec4 world = modelMatrix * vec4(position, 1.);
          surface = world.xz;
          gl_Position = projectionMatrix * viewMatrix * world;
        }`,
      fragmentShader: `
        varying vec2 surface;
        uniform float spacing, span, unit;
        uniform bool shadows;
        uniform vec2 center;
        uniform sampler2D occlusion;
        float grid(vec2 p, float width) {
          vec2 d = abs(fract(p + .5) - .5) / fwidth(p);
          return 1. - smoothstep(width - .5, width + .5, min(d.x, d.y));
        }
        void main() {
          vec2 q = surface / spacing;
          float small = grid(q, .52);
          float large = grid(q / 5., .64);
          float grain = fract(52.982 * fract(dot(gl_FragCoord.xy, vec2(.06711, .00584))));
          vec3 paper = vec3(.977, .979, .961) + (grain - .5) * .016;
          vec3 color = mix(paper, vec3(.40, .54, .72), .12 * small + .13 * large);
          if (shadows) {
            vec2 uv = (surface - center) / span + .5;
            vec2 offset = vec2(.50, .68) * unit / span;
            float contact = textureLod(occlusion, uv, 1.3).r;
            float ambient = dot(textureLod(occlusion, uv, 3.6).rgb, vec3(.4,.25,.13));
            float shade = textureLod(occlusion, uv - .05 * offset, 2.1).r * .21
                        + textureLod(occlusion, uv - .19 * offset, 2.5).g * .30
                        + textureLod(occlusion, uv - .43 * offset, 3.4).b * .25;
            color = mix(color, vec3(.09, .14, .22), min(.72, ambient + .40 * contact + shade));
          }
          gl_FragColor = vec4(color, 1.);
        }`,
    }));
    this.surface.rotation.x = -Math.PI / 2;
    this.surface.renderOrder = -10;
    this.surface.frustumCulled = false;
    scene.add(this.surface);
  }

  frame(x, y, radius, unit) {
    const c = this.camera;
    const side = 1.25 * radius;
    c.left = c.bottom = -side;
    c.right = c.top = side;
    c.near = radius * 0.05;
    c.far = radius * 4;
    c.position.set(x, -radius, -y);
    c.lookAt(x, 0, -y);
    c.updateProjectionMatrix();
    this.uniforms.center.value.set(x, -y);
    this.uniforms.span.value = side * 2;
    this.uniforms.unit.value = this.height.uniforms.unit.value = unit;
    this.surface.position.set(x, 0, -y);
    this.surface.scale.setScalar(200 * radius);
  }

  shade(visible) {
    this.uniforms.shadows.value = visible;
    if (!visible) return;
    const { renderer, scene } = this;
    renderer.setRenderTarget(this.target);
    scene.overrideMaterial = this.height;
    renderer.render(scene, this.camera);
    scene.overrideMaterial = null;
    renderer.setRenderTarget(null);
  }
}
