import assert from 'node:assert/strict';
import test from 'node:test';
import { PerspectiveCamera, Vector3 } from '../vendor/three/three.module.min.js';
import {
    IPD_CM, DEFAULT_WINDOW_Z, estimateViewportCm, viewportMetrics,
    project, measureEyes, buildNeutral, headPoseCm,
} from '../view.js';
import { HeadMotion } from '../motion.js';

const macbook15 = estimateViewportCm(1710, 1107, { screenW: 1710, screenH: 1107, dpr: 2, coarse: false });
const scene = { elevation: 1.53, horizon: .594, windowZ: DEFAULT_WINDOW_Z };
const close = (a, b, tolerance = 1e-6) => assert.ok(Math.abs(a - b) < tolerance, `${a} should be near ${b}`);

function throughWindow(viewport, pose, s = scene) {
    const camera = new PerspectiveCamera(60, viewport.aspect, .06, 250);
    project(camera, viewport, pose, s);
    camera.updateMatrixWorld();
    return (x, y, z) => new Vector3(x, y, z).project(camera);
}

test('viewport estimator matches physical screen dimensions across device classes', () => {
    const mbp15 = estimateViewportCm(1710, 1107, { screenW: 1710, screenH: 1107, dpr: 2, coarse: false });
    assert.ok(mbp15.width > 32 && mbp15.width < 35, `expected ~33-34 cm MacBook 15", got ${mbp15.width}`);
    const studio27 = estimateViewportCm(2560, 1440, { screenW: 2560, screenH: 1440, dpr: 2, coarse: false });
    assert.ok(studio27.width > 57 && studio27.width < 62, `expected ~60 cm 27" monitor, got ${studio27.width}`);
    const phone = estimateViewportCm(393, 852, { screenW: 393, screenH: 852, dpr: 3, coarse: true });
    assert.ok(phone.width > 6 && phone.width < 7.2, `expected ~6.5 cm phone, got ${phone.width}`);
});

test('the physical portal glass stays pinned to NDC corners across viewer positions and screens', () => {
    const viewports = [
        viewportMetrics(6.5, 14.2),
        viewportMetrics(20, 20),
        macbook15,
        viewportMetrics(60, 34),
    ];
    for (const vp of viewports) {
        const { windowWidth: w, windowHeight: h } = vp;
        const centerY = scene.elevation + h * (scene.horizon - .5);
        for (const pose of [{ x: 0, y: 0, z: 60 }, { x: 18, y: -8, z: 42 }, { x: -24, y: 12, z: 85 }]) {
            const ndc = throughWindow(vp, pose);
            const topLeft = ndc(-w / 2, centerY + h / 2, scene.windowZ);
            const bottomRight = ndc(w / 2, centerY - h / 2, scene.windowZ);
            close(topLeft.x, -1, 1e-5);
            close(topLeft.y, 1, 1e-5);
            close(bottomRight.x, 1, 1e-5);
            close(bottomRight.y, -1, 1e-5);
        }
    }
});

test('portal rays match 1:1 physical geometry in centimeters and clip strictly at the glass', () => {
    const camera = new PerspectiveCamera(60, macbook15.aspect, .06, 250);
    const { width, height, units, windowHeight: h } = macbook15;
    const centerY = scene.elevation + h * (scene.horizon - .5);
    for (const pose of [{ x: 0, y: 0, z: 60 }, { x: 12, y: 4, z: 45 }, { x: -18, y: -7, z: 75 }]) {
        project(camera, macbook15, pose, scene);
        camera.updateMatrixWorld();
        // Near plane sits right on the portal glass (zero window violations).
        assert.ok(Math.abs(camera.position.z - camera.near - scene.windowZ) < .05);
        // Any 3D point behind the glass projects to the exact centimeter spot on screen.
        for (const depthCm of [0, 25, 80, 500]) {
            const worldPoint = new Vector3(
                10 * units,
                centerY - 4 * units,
                scene.windowZ - depthCm * units,
            );
            const ndc = worldPoint.project(camera);
            const t = pose.z / (pose.z + depthCm);
            close(ndc.x * (width / 2), pose.x + t * (10 - pose.x), 1e-5);
            close(ndc.y * (height / 2), pose.y + t * (-4 - pose.y), 1e-5);
        }
    }
});

test('objects behind the window shift uniformly with head movement and widen FOV when leaning closer', () => {
    const right = throughWindow(macbook15, { x: 15, y: 0, z: 60 });
    const center = throughWindow(macbook15, { x: 0, y: 0, z: 60 });
    // Near and far points behind the glass both shift right, far shifting more than near.
    const nearShift = right(0, 1.5, -4).x - center(0, 1.5, -4).x;
    const farShift = right(0, 1.5, -40).x - center(0, 1.5, -40).x;
    assert.ok(nearShift > 0 && farShift > nearShift);
    // Leaning closer widens FOV, pulling off-center distant objects inward toward center.
    const closer = throughWindow(macbook15, { x: 0, y: 0, z: 40 })(5, 1.5, -30).x;
    const mid = center(5, 1.5, -30).x;
    const farther = throughWindow(macbook15, { x: 0, y: 0, z: 85 })(5, 1.5, -30).x;
    assert.ok(closer < mid && mid < farther);
});

// Synthetic landmarks in pinhole webcam space: X/Y normalized by image width/height, Z by width.
function syntheticFace({ xCm = 0, yCm = 0, zCm = 60, aspect = 16 / 9, yaw = 0 } = {}) {
    const fx = 1.22 / Math.max(1, aspect);
    const fy = fx * aspect;
    const u = .5 - fx * (xCm / zCm);
    const v = .5 - fy * (yCm / zCm);
    const spacing = fx * (IPD_CM / zCm);
    const points = [];
    for (const [i, offset] of [[33, -.75], [133, -.25], [362, .25], [263, .75], [234, -1.1], [454, 1.1]]) {
        points[i] = { x: u + offset * spacing * Math.cos(yaw), y: v, z: offset * spacing * Math.sin(yaw) };
    }
    return measureEyes(points, aspect);
}

test('eye measurement recovers real-world centimeter displacement independent of yaw and off-axis depth', () => {
    const rest = syntheticFace({ xCm: 0, yCm: -9, zCm: 60 });
    const neutral = buildNeutral([rest, rest, rest]);
    // Pure sideways and vertical motion
    const moved = headPoseCm(syntheticFace({ xCm: 14, yCm: -3, zCm: 60 }), neutral);
    close(moved.x, 14, 1e-4);
    close(moved.y, 6, 1e-4);
    close(moved.z, 60, 1e-4);
    // Leaning closer while off-center vertically keeps X and Y steady
    const leanedIn = headPoseCm(syntheticFace({ xCm: 0, yCm: -9, zCm: 42 }), neutral);
    close(leanedIn.x, 0, 1e-4);
    close(leanedIn.y, 0, 1e-4);
    close(leanedIn.z, 42, 1e-4);
    // Turning head (yaw) does not create spurious zoom
    const turned = headPoseCm(syntheticFace({ xCm: 0, yCm: -9, zCm: 60, yaw: .65 }), neutral);
    close(turned.z, 60, 1e-4);
    assert.equal(syntheticFace({ zCm: 1000 }), null);
});

test('HeadMotion leads motion between camera frames in cm without coasting after stops or loss', () => {
    const m = new HeadMotion();
    assert.equal(m.at(0), null);
    for (let i = 0; i < 8; i++) m.sample({ x: i * 1.6, y: 0, z: 60 }, 33 * i);
    const atFrame = m.at(231).x;
    assert.ok(m.at(250).x > atFrame);
    assert.ok(m.at(280).x - m.position.x <= 2.21);
    close(m.at(400).x, m.position.x, 1e-6);
    m.sample({ x: 11.2, y: 0, z: 60 }, 430);
    close(m.at(455).x, 11.2, 1e-6);
    // Large jump resets velocity instead of coasting
    m.sample({ x: -12, y: 10, z: 45 }, 463);
    close(m.at(492).x, -12, 1e-6);
    m.reset();
    assert.equal(m.at(500), null);
    m.sample({ x: 0, y: 0, z: 60 }, 501);
    assert.deepEqual(m.at(530), { x: 0, y: 0, z: 60 });
});

test('a 30 Hz camera drives a 60 Hz view with low phase error in cm', () => {
    const m = new HeadMotion();
    const signal = t => 12 * Math.sin(t * .004);
    let peak = 0;
    for (let i = 0; i < 360; i++) {
        const t = i * 1000 / 60;
        if (i % 2 === 0) {
            const v = signal(t);
            m.sample({ x: v, y: v, z: 60 + v * .5 }, t);
        }
        if (i < 30) continue;
        const frame = m.at(t + 10);
        peak = Math.max(peak, Math.abs(frame.x - signal(t + 10)), Math.abs(frame.y - signal(t + 10)));
    }
    assert.ok(peak < 1.6, 'peak position error was ' + peak + ' cm');
});
