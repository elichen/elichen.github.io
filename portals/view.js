// Coordinates in the scene are in meters. The camera always faces -Z, with a
// fixed rectangular window in front of it. Moving the eye changes the four
// slopes of the view frustum independently. Nothing on the window itself moves.
const windowDistance = 4.5;
export const clamp = (x, min, max) => Math.min(max, Math.max(min, x));

export function windowShape(aspect) {
    const height = Math.min(2.45 / aspect, clamp(1.74 / aspect, 1.02, 1.51));
    const width = height * aspect;
    return { height, width, narrow: clamp((1.6 - width) / 1.0, 0, 1) };
}

export function project(camera, shape, eye, { elevation = 1.6, horizon = .55 }) {
    const d = windowDistance;
    const h = shape.height * d;
    const w = shape.width * d;
    const x = eye.x * Math.min(w * .159, d * .26);
    const y = eye.y * h * .148;
    const z = -eye.z * d * .21;
    const scale = camera.near / (d + z);
    camera.position.set(x, elevation + y, z);
    camera.projectionMatrix.makePerspective(
        (-w / 2 - x) * scale, (w / 2 - x) * scale,
        (h * horizon - y) * scale, (h * (horizon - 1) - y) * scale,
        camera.near, camera.far,
    );
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

// Use the two corners of each eye so blinks and glances have little effect.
// MediaPipe normalizes Z to image width. Including it in the baseline reduces
// spurious zoom when the viewer turns their head.
export function measureEyes(points, aspect) {
    const corner = (a, b, key) => (points[a][key] + points[b][key]) / 2;
    const ax = corner(33, 133, 'x'), bx = corner(263, 362, 'x');
    const ay = corner(33, 133, 'y'), by = corner(263, 362, 'y');
    const az = corner(33, 133, 'z'), bz = corner(263, 362, 'z');
    const spacing = Math.hypot(ax - bx, (ay - by) / aspect, az - bz);
    if (!(spacing > .025 && spacing < .65)) return null;
    // A wider baseline makes small changes in distance easier to detect.
    // Blend cheekbone width and outer eye corners. Only ratios of this
    // measurement matter, so each viewer supplies their own reference.
    const distance = (a, b) => Math.hypot(a.x - b.x, (a.y - b.y) / aspect, a.z - b.z);
    const span = distance(points[234], points[454]) + .5 * distance(points[33], points[263]);
    if (!(span > spacing && span < spacing * 6)) return null;
    // Front camera pixels are unmirrored. Express the eye midpoint relative
    // to the optical axis, in units of the viewer's own eye spacing.
    return { x: (.5 - (ax + bx) / 2) / spacing, y: (.5 - (ay + by) / 2) / (spacing * aspect), span };
}

export function headOffset(eyes, neutral) {
    return {
        x: (eyes.x - neutral.x) / 2.15,
        y: (eyes.y - neutral.y) / 1.35,
        z: (1 - neutral.span / eyes.span) / .31,
    };
}
