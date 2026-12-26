import * as T from '../../vendor/three/three.module.min.js';
import { mesh, v3, TAU } from '../../geometry.js';

// Batch each material as a single indexed surface. All vertex positions and
// normals are in world space. RGB is a linear multiplier for the albedo.
export class Surface {
    positions = [];
    uvs = [];
    colors = [];
    indices = [];

    get count() { return this.positions.length / 3; }

    point(x, y, z, u, v, r, g = r, b = r) {
        this.positions.push(x, y, z);
        this.uvs.push(u, v);
        this.colors.push(r, g, b);
    }

    quad(a, b, c, d) {
        this.indices.push(a, b, d, b, c, d);
    }

    build(group, material) {
        const geometry = new T.BufferGeometry();
        geometry.setAttribute('position', new T.Float32BufferAttribute(this.positions, 3));
        geometry.setAttribute('uv', new T.Float32BufferAttribute(this.uvs, 2));
        geometry.setAttribute('color', new T.Float32BufferAttribute(this.colors, 3));
        geometry.setIndex(this.indices);
        geometry.computeVertexNormals();
        return mesh(group, geometry, material);
    }
}

// A tapered tube along a polyline, used for roots, saplings and fallen wood.
// Radii at the individual knots let a branch end in a ragged, slender tip.
export function limb(surface, knots, sides, tint = 1, seed = 0) {
    const start = surface.count;
    const points = knots.map(([x, y, z]) => v3(x, y, z));
    let length = 0;
    const normal = v3(.1, 1, .04);
    if (Math.abs(points[1].clone().sub(points[0]).normalize().y) > .8) normal.set(1, .1, 0);
    for (let i = 0; i < points.length; i++) {
        const p = points[i], r = knots[i][3];
        if (i) length += p.distanceTo(points[i - 1]);
        const axis = (points[i + 1] ?? p).clone().sub(points[i - 1] ?? p).normalize();
        const binormal = axis.clone().cross(normal).normalize();
        normal.crossVectors(binormal, axis);
        for (let j = 0; j <= sides; j++) {
            const a = j * TAU / sides;
            const radius = r * (1 + .1 * Math.sin(seed + 3 * a) + .06 * Math.sin(a * 7 + i));
            const v = p.clone().addScaledVector(normal, radius * Math.cos(a)).addScaledVector(binormal, radius * Math.sin(a));
            const k = surface.count;
            surface.point(v.x, v.y, v.z, seed + j / sides * Math.max(.32, 4 * knots[0][3]), length * .46, tint);
            if (i && j) surface.quad(k - sides - 2, k - sides - 1, k, k - 1);
        }
    }
    for (let j = 1; j < sides - 1; ++j) {
        const end = surface.count - sides - 1;
        surface.indices.push(start, start + j + 1, start + j, end, end + j, end + j + 1);
    }
}
