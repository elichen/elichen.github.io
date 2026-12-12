// Display geometry. All bar lengths and joint locations come from Machine.
import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export function illuminate(scene, renderer) {
  const room = new RoomEnvironment();
  const env = new THREE.PMREMGenerator(renderer);
  scene.environment = env.fromScene(room, .04).texture;
  env.dispose();
  room.dispose();
  scene.environmentIntensity = .67;
  scene.add(new THREE.HemisphereLight(0xfffefa, 0xc4cbdc, .88));
  const sun = new THREE.DirectionalLight(0xfffcf6, 2.45);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  sun.shadow.bias = -.00025;
  sun.shadow.radius = 3;
  const strip = new THREE.DirectionalLight(0xdfeaff, 1.2);
  strip.position.set(2.1, .6, -.8);
  scene.add(sun, sun.target, strip);
  return sun;
}

function turned(points, sides = 48) {
  return new THREE.LatheGeometry(points.map(([r, y]) => new THREE.Vector2(r, y)), sides);
}

// A machined bar with rounded ends, a small rolled edge and, on longer
// parts, a cut-through slot. Stretch only the straight portion as it tunes.
function barBlank(slot) {
  const outer = new THREE.Shape();
  outer.moveTo(0, -.44);
  outer.lineTo(4, -.44);
  outer.absarc(4, 0, .44, -Math.PI / 2, Math.PI / 2, false);
  outer.lineTo(0, .44);
  outer.absarc(0, 0, .44, Math.PI / 2, 1.5 * Math.PI, false);
  if (slot) {
    const hole = new THREE.Path();
    hole.moveTo(.88, .205);
    hole.lineTo(3.12, .205);
    hole.absarc(3.12, 0, .205, Math.PI / 2, -Math.PI / 2, true);
    hole.lineTo(.88, -.205);
    hole.absarc(.88, 0, .205, -Math.PI / 2, -1.5 * Math.PI, true);
    outer.holes.push(hole);
  }
  return new THREE.ExtrudeGeometry(outer, {
    depth: .23, bevelThickness: .06, bevelSize: .06,
    bevelSegments: 3, steps: 1, curveSegments: 12,
  }).translate(0, 0, -.115).rotateX(-Math.PI / 2);
}

// Concentric tool marks and a pair of broad highlights on the fastener faces.
function spunMetal() {
  const size = 128;
  const pixels = new Uint8ClampedArray(size * size * 4);
  for (let i = 0; i < size * size; i++) {
    const x = i % size - 63.5, y = Math.floor(i / size) - 63.5;
    const r = Math.hypot(x, y), a = Math.atan2(y, x);
    const l = 195 + 46 * Math.cos(2 * a + .65) + 25 * Math.cos(6 * a + 1.3) + 9 * Math.sin(r * 2.1);
    pixels.set([l - 2, l + 1, l + 5, 255], i * 4);
  }
  const map = new THREE.DataTexture(new Uint8Array(pixels.buffer), size, size);
  map.colorSpace = THREE.SRGBColorSpace;
  map.magFilter = THREE.LinearFilter;
  map.minFilter = THREE.LinearMipmapLinearFilter;
  map.generateMipmaps = true;
  map.needsUpdate = true;
  return new THREE.MeshBasicMaterial({ map, toneMapped: false });
}

export class Hardware {
  constructor() {
    const metal = (color, metalness, roughness) =>
      new THREE.MeshStandardMaterial({ color, metalness, roughness, toneMapped: false });
    this.blue = metal(0x204de4, .20, .31);
    this.crank = metal(0x163aba, .26, .33);
    this.edge = metal(0x1638bd, .32, .31);
    this.chrome = metal(0xd8e0ec, .87, .26);
    this.graphite = metal(0x242c41, .54, .41);
    this.red = metal(0xff3822, .15, .25);
    this.black = metal(0x0b1121, .3, .64);
    this.white = new THREE.MeshBasicMaterial({ color: 0xfffef9 });
    this.rubber = metal(0x161e31, .04, .8);
    this.rubber.side = THREE.DoubleSide;
    this.brushed = spunMetal();
    this.blanks = [barBlank(false), barBlank(true)];
    this.cyl = new THREE.CylinderGeometry(.5, .5, 1, 40);
    this.cone = new THREE.CylinderGeometry(.5, .06, 1, 28);
    this.head = turned([[0, 0], [.315, 0], [.35, .024], [.35, .10], [.31, .145], [0, .145]]);
    this.face = new THREE.CircleGeometry(.305, 48).rotateX(-Math.PI / 2);
    this.socket = new THREE.CylinderGeometry(.14, .14, .015, 6);
    this.ring = new THREE.TorusGeometry(.5, .032, 8, 48).rotateX(Math.PI / 2);
    this.foot = turned([[0, 0], [.73, 0], [.75, .03], [.75, .14], [.67, .20], [.49, .20], [.42, .25], [0, .25]]);
    this.nib = turned([[0, 0], [.49, 0], [.53, .06], [.53, .61], [.46, .69], [0, .69]]);
  }

  part(group, geo, material, y = 0, shadow = true) {
    const mesh = new THREE.Mesh(geo, material);
    mesh.position.y = y;
    if (shadow) mesh.layers.enable(1);
    mesh.castShadow = shadow;
    mesh.receiveShadow = true;
    group.add(mesh);
    return mesh;
  }

  disc(group, diameter, height, y, material, shadow = true) {
    const mesh = this.part(group, this.cyl, material, y, shadow);
    mesh.scale.set(diameter, height, diameter);
    return mesh;
  }

  bar(group, crank, layer) {
    const body = this.part(group, undefined, [crank ? this.crank : this.blue, this.edge]);
    body.position.y = layer;
    return body;
  }

  resizeBar(mesh, length, width) {
    const size = length / width;
    const blank = this.blanks[Number(size > 3.4)];
    if (mesh.userData.blank !== blank) {
      mesh.geometry?.dispose();
      mesh.geometry = blank.clone();
      mesh.userData.blank = blank;
    }
    const pos = mesh.geometry.attributes.position;
    const source = blank.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = source.getX(i);
      pos.setX(i, x > 2 ? x + size - 4 : x);
    }
    pos.needsUpdate = true;
    mesh.geometry.computeBoundingSphere();
    mesh.scale.setScalar(width);
  }

  // Parts in a pin assembly are dimensioned in bar widths.
  joint(parent, index, width, low, high, ground, pen) {
    const joint = new THREE.Group();
    parent.add(joint);
    joint.scale.setScalar(width);
    const top = high / width, bottom = low / width;
    if (ground) {
      this.part(joint, this.foot, this.graphite);
      this.part(joint, this.ring, this.chrome, .18, false).scale.setScalar(1.32);
    }
    this.disc(joint, .38, top - bottom, (top + bottom) / 2, this.chrome);
    this.disc(joint, .85, .085, top + .04, this.graphite);
    if (pen) {
      this.disc(joint, .4, bottom - .3, (bottom + .3) / 2, this.red);
      this.part(joint, this.cone, this.red, .16).scale.set(.4, .32, .4);
      this.part(joint, this.nib, this.red, top + .08);
      this.part(joint, this.ring, this.chrome, top + .26, false).scale.setScalar(1.065);
      this.disc(joint, .32, .014, top + .773, this.white, false);
    } else {
      this.part(joint, this.head, this.chrome, top + .07);
      this.part(joint, this.face, this.brushed, top + .219, false);
      this.part(joint, this.socket, this.black, top + .23, false).rotation.y = index;
    }
    return joint;
  }

  pulley(parent, radius, height, y) {
    const pulley = new THREE.Group();
    parent.add(pulley);
    pulley.scale.set(radius, height, radius);
    pulley.position.y = y;
    this.disc(pulley, 2, 1, 0, this.chrome);
    this.disc(pulley, 1.75, .1, .5, this.graphite, false);
    this.disc(pulley, 1.38, .12, .53, this.chrome, false);
    this.disc(pulley, .21, .07, .6, this.graphite, false).position.x = .53;
    return pulley;
  }
}
