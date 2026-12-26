// Coordinates in the scene are in meters. The camera always faces -Z, with a
// fixed rectangular window in front of it. Moving the eye changes the four
// slopes of the view frustum independently. Nothing on the window itself moves.
const windowDistance = 4.5;
// One unit of the normalized controller, in eye spacings (X/Y) and as a
// fraction of the distance at recentering (Z). Shared by both projections.
const travel = { x: 2.15, y: 1.35, z: .31 };
export const clamp = (x, min, max) => Math.min(max, Math.max(min, x));

export function windowShape(aspect) {
    const height = Math.min(2.45 / aspect, clamp(1.74 / aspect, 1.02, 1.51));
    const width = height * aspect;
    return { height, width, narrow: clamp((1.6 - width) / 1.0, 0, 1) };
}

export function project(camera, shape, eye, { elevation = 1.6, horizon = .55, eyeFloor }, calibration) {
    const d = windowDistance;
    let h = shape.height * d;
    let w = shape.width * d;
    let x = eye.x * Math.min(w * .159, d * .26);
    let y = eye.y * h * .148;
    let z = -eye.z * d * .21;
    if (calibration) {
        // Express the real eye and display in the same units as the virtual
        // window. At rest the eyes line up with the middle of the display.
        const { width, distance, spacing } = calibration;
        // At unusually long distances, scale the rectangle and viewer
        // together so the scenery stays inside the far clipping plane.
        const units = Math.min(w / width, 44 / distance);
        w = units * width;
        h = w * shape.height / shape.width;
        x = clamp(eye.x * travel.x * spacing * units, -3, 3);
        y = h * (horizon - .5) + eye.y * travel.y * spacing * units;
        // On a small screen a few centimeters can represent several meters
        // in the scene. Keep the observer above the ground and near props.
        y = clamp(y, (eyeFloor?.(x) ?? .62) - elevation, 2.2);
        z = distance * (1 - eye.z * travel.z) * units - d;
    }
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
        x: (eyes.x - neutral.x) / travel.x,
        y: (eyes.y - neutral.y) / travel.y,
        z: (1 - neutral.span / eyes.span) / travel.z,
    };
}
