// Coordinates in the scene are in meters; physical viewer and viewport
// dimensions are in centimeters. The screen itself is a fixed portal plane at
// Z = windowZ. Every rendered object sits behind that plane (camera.near sits
// on the portal glass), eliminating bezel occlusion conflicts ("window
// violations") and coupling head motion 1:1 to the physical display.
export const IPD_CM = 6.3;
export const DEFAULT_WINDOW_Z = -2.2;
// Short-edge webcam focal length (~45° short-edge FOV -> ~72° horizontal FOV
// on native 16:9 laptop webcams, ~57° on 4:3 crops, ~72° vertical on portrait
// phones). Lateral X/Y in cm are independent of focal length; only Z uses it.
const FOCAL_SHORT = 1.22;
export const clamp = (x, min, max) => Math.min(max, Math.max(min, x));

// Estimate the visible viewport's physical size in centimeters from logical
// CSS pixels, devicePixelRatio, and display class. Matches Retina MacBooks
// (~50.5 CSS px/cm), HiDPI desktop monitors (~43), 1x monitors (~38), tablets
// (~52), and phones (~60) within a few percent without manual calibration.
export function estimateViewportCm(viewW, viewH, {
    screenW = viewW, screenH = viewH, dpr = 1, coarse = false,
} = {}) {
    const shortSide = Math.min(screenW, screenH);
    const longSide = Math.max(screenW, screenH);
    let pxPerCm;
    if (coarse && shortSide < 500) pxPerCm = 60;
    else if (coarse) pxPerCm = 52;
    else if (dpr >= 1.5 && longSide <= 1920) pxPerCm = 50.5;
    else if (dpr >= 1.5) pxPerCm = 43;
    else pxPerCm = 38;
    const width = clamp(viewW / pxPerCm, 5, 160);
    const height = clamp(viewH / pxPerCm, 5, 100);
    return viewportMetrics(width, height);
}

// Compute virtual window scale (meters per physical cm) and layout metrics.
// Every physical ray angle (W/D, H/D, X/W, Y/H) is preserved 1:1 at every
// screen size; smaller viewports raise meters-per-cm slightly so narrow phones
// still look into a comfortably framed portal instead of a tiny slit.
export function viewportMetrics(width, height) {
    const aspect = width / height;
    const minDim = Math.min(width, height);
    const units = clamp(Math.max(.145, 2.6 / Math.max(minDim, 5)), .145, .45);
    const w = width * units;
    const h = height * units;
    return {
        width,
        height,
        aspect,
        units,
        windowWidth: w,
        windowHeight: h,
        narrow: clamp((3.6 - w) / 1.4, 0, 1),
    };
}

export function defaultDistanceCm(viewport) {
    // Typical arm's-length viewing distances: ~36 cm on phones, ~60 cm on
    // laptops, ~70 cm on desktop monitors.
    return clamp(28 + viewport.width * .95, 34, 75);
}

export function project(camera, viewport, eyeCm, {
    elevation = 1.6, horizon = .55, windowZ = DEFAULT_WINDOW_Z, scale = 1,
} = {}) {
    const units = viewport.units * scale;
    const w = viewport.windowWidth * scale;
    const h = viewport.windowHeight * scale;
    const d = clamp(eyeCm.z, 18, 180) * units;
    const x = eyeCm.x * units;
    const centerY = elevation + h * (horizon - .5);
    // Keep the virtual eye safely above the ground plane while preserving full
    // upward and downward head range.
    const camY = clamp(centerY + eyeCm.y * units, .22, centerY + 3.5);
    const dy = camY - centerY;

    // Place the near clipping plane directly on the portal glass (with a tiny
    // epsilon so geometry right at Z = windowZ isn't clipped by rounding).
    const nearScale = .998;
    camera.near = Math.max(.06, d * nearScale);
    camera.far = d + 220;
    camera.position.set(x, camY, windowZ + d);
    camera.projectionMatrix.makePerspective(
        (-w / 2 - x) * nearScale, (w / 2 - x) * nearScale,
        (h / 2 - dy) * nearScale, (-h / 2 - dy) * nearScale,
        camera.near, camera.far,
    );
    camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
}

// Measure eye midpoint and rigid facial scale from MediaPipe landmarks.
// Using the corners of each eye avoids blink/gaze jitter; including MediaPipe's
// normalized Z keeps both baselines stable when the viewer turns their head.
export function measureEyes(points, aspect) {
    const corner = (a, b, key) => (points[a][key] + points[b][key]) / 2;
    const ax = corner(33, 133, 'x'), bx = corner(263, 362, 'x');
    const ay = corner(33, 133, 'y'), by = corner(263, 362, 'y');
    const az = corner(33, 133, 'z'), bz = corner(263, 362, 'z');
    const spacing = Math.hypot(ax - bx, (ay - by) / aspect, az - bz);
    if (!(spacing > .025 && spacing < .65)) return null;
    // Wide rigid skull baseline (bizygomatic width + outer eye corners) cuts
    // scale jitter by ~2.5x compared to raw inter-eye pixel spacing.
    const dist = (a, b) => Math.hypot(a.x - b.x, (a.y - b.y) / aspect, a.z - b.z);
    const span = dist(points[234], points[454]) + .5 * dist(points[33], points[263]);
    if (!(span > spacing && span < spacing * 6)) return null;
    return { u: (ax + bx) / 2, v: (ay + by) / 2, spacing, span, aspect };
}

// Convert raw eye measurements into physical centimeters relative to the
// webcam optical axis. X and Y depend only on IPD_CM (focal length and depth
// cancel out); Z estimates live distance from the screen in centimeters.
export function eyePositionCm(eyes, spanPerSpacing = eyes.span / eyes.spacing) {
    const scale = eyes.span / spanPerSpacing;
    const fx = FOCAL_SHORT / Math.max(1, eyes.aspect);
    return {
        x: ((.5 - eyes.u) / scale) * IPD_CM,
        y: ((.5 - eyes.v) / (scale * eyes.aspect)) * IPD_CM,
        z: clamp((fx / scale) * IPD_CM, 20, 180),
    };
}

export function buildNeutral(samples) {
    const mean = fn => samples.reduce((sum, s) => sum + fn(s), 0) / samples.length;
    const spanPerSpacing = mean(s => s.span / s.spacing);
    const positions = samples.map(s => eyePositionCm(s, spanPerSpacing));
    return {
        spanPerSpacing,
        x: positions.reduce((sum, p) => sum + p.x, 0) / positions.length,
        y: positions.reduce((sum, p) => sum + p.y, 0) / positions.length,
        z: positions.reduce((sum, p) => sum + p.z, 0) / positions.length,
    };
}

// Physical eye coordinates in centimeters relative to the screen center:
// X/Y are offset from the viewer's resting posture; Z is live distance to the
// screen in centimeters.
export function headPoseCm(eyes, neutral) {
    const pos = eyePositionCm(eyes, neutral.spanPerSpacing);
    return {
        x: clamp(pos.x - neutral.x, -75, 75),
        y: clamp(pos.y - neutral.y, -50, 50),
        z: pos.z,
    };
}
