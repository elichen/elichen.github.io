import assert from 'node:assert/strict';
import test from 'node:test';
import { PerspectiveCamera, Vector3 } from '../vendor/three/three.module.min.js';
import { project, windowShape, measureEyes, headOffset } from '../view.js';
import { HeadMotion } from '../motion.js';

const origin = { x: 0, y: 0, z: 0 };
const scene = { elevation: 1.53, horizon: .594 };
const close = (a, b, tolerance = 1e-8) => assert.ok(Math.abs(a - b) < tolerance, `${a} should be near ${b}`);

function throughWindow(aspect, pose) {
    const camera = new PerspectiveCamera(60, aspect, .06, 250);
    project(camera, windowShape(aspect), { ...origin, ...pose }, scene);
    camera.updateMatrixWorld();
    return (x, y, z) => new Vector3(x, y, z).project(camera);
}

test('the physical window stays fixed across viewer positions and screen shapes', () => {
    for (const aspect of [.48, 1, 1.6, 2.4]) {
        const { width, height } = windowShape(aspect);
        for (const pose of [origin, { x: 1, y: -.8, z: .9 }, { x: -.4, y: .7, z: -1 }]) {
            const ndc = throughWindow(aspect, pose);
            const topLeft = ndc(-width * 2.25, scene.elevation + height * 4.5 * scene.horizon, -4.5);
            const bottomRight = ndc(width * 2.25, scene.elevation + height * 4.5 * (scene.horizon - 1), -4.5);
            close(topLeft.x, -1);
            close(topLeft.y, 1);
            close(bottomRight.x, 1);
            close(bottomRight.y, -1);
        }
    }
});

test('objects in front and behind the window shift in opposite directions', () => {
    const right = throughWindow(1.6, { x: .8 });
    assert.ok(right(0, 1, -3).x < 0);
    assert.ok(right(0, 1, -50).x > 0);
    const far = z => throughWindow(1.6, { z })(5, 1, -30).x;
    assert.ok(far(1) < far(0) && far(0) < far(-1));
    const near = z => throughWindow(1.6, { z })(1, 1, -3).x;
    assert.ok(near(1) > near(0) && near(0) > near(-1));
});

test('measured screen rays line up with a moving eye in centimeters', () => {
    const camera = new PerspectiveCamera(60, 1.6, .06, 250);
    const screen = { width: 53, distance: 69, spacing: 6.2 };
    for (const aspect of [.5, 1, 1.6, 2.4]) {
        const shape = windowShape(aspect);
        const scale = 4.5 * shape.width / screen.width;
        const centerY = scene.elevation + 4.5 * shape.height * (scene.horizon - .5);
        for (const [x, y, z] of [[0, 0, 0], [9, 3, 13], [-11, -5, -10]]) {
            const pose = headOffset({ x: x / screen.spacing, y: y / screen.spacing, span: 1 / (screen.distance - z) },
                { x: 0, y: 0, span: 1 / screen.distance });
            project(camera, shape, pose, scene, screen);
            camera.updateMatrixWorld();
            close(camera.position.x, scale * x);
            close(camera.position.y, centerY + scale * y);
            close(camera.position.z, scale * (screen.distance - z) - 4.5);
            for (const depth of [0, 24, 80]) {
                const point = new Vector3(10 * scale, centerY - 4 * scale, -4.5 - depth * scale).project(camera);
                const t = (screen.distance - z) / (screen.distance - z + depth);
                close(point.x * screen.width / 2, x + t * (10 - x));
                close(point.y * screen.width / (2 * aspect), y + t * (-4 - y));
            }
        }
    }
});

test('a low or far viewer on a phone stays above ground and inside the scene', () => {
    const camera = new PerspectiveCamera(60, .46, .06, 250);
    const phone = windowShape(.46);
    const screen = { width: 7, distance: 33, spacing: 6.3 };
    for (const x of [0, -1.15, 1.15]) {
        for (const z of [-1.15, 1.15]) {
            const low = { x, y: -1.15, z };
            project(camera, phone, low, scene, screen);
            assert.ok(camera.position.y >= .6);
            project(camera, phone, low, { ...scene, eyeFloor: () => 1.3 }, screen);
            assert.ok(camera.position.y >= 1.3);
            assert.ok(camera.projectionMatrix.elements.every(Number.isFinite));
        }
    }
    project(camera, phone, origin, scene, { ...screen, distance: 300 });
    assert.ok(camera.position.z + 150 < camera.far);
    close(camera.projectionMatrix.elements[0], 600 / screen.width);
});

// Synthetic landmarks only. X/Y are normalized by image width/height, Z by width.
function sample({ x = .5, y = .5, size = .1, yaw = 0 } = {}) {
    const points = [];
    for (const [i, offset] of [[33, -.75], [133, -.25], [362, .25], [263, .75], [234, -1.1], [454, 1.1]]) {
        points[i] = { x: x + offset * size * Math.cos(yaw), y, z: offset * size * Math.sin(yaw) };
    }
    return measureEyes(points, 4 / 3);
}

test('head offsets mirror the webcam and distinguish distance from turning', () => {
    const neutral = sample();
    const moved = headOffset(sample({ x: .4, y: .4 }), neutral);
    assert.ok(moved.x > 0 && moved.y > 0);
    close(moved.z, 0);
    close(headOffset(sample({ yaw: .7 }), neutral).z, 0);
    assert.ok(headOffset(sample({ size: .125 }), neutral).z > 0);
    assert.ok(headOffset(sample({ size: .08 }), neutral).z < 0);
    assert.equal(sample({ size: 0 }), null);
});

test('tracking can lead motion between camera frames without coasting after stops or loss', () => {
    const m = new HeadMotion();
    assert.equal(m.at(0), null);
    for (let i = 0; i < 8; i++) m.sample({ x: i * .08, y: 0, z: 0 }, 33 * i);
    const atFrame = m.at(231).x;
    assert.ok(m.at(250).x > atFrame);
    assert.ok(m.at(280).x - atFrame <= .11);
    close(m.at(400).x, atFrame);
    m.sample({ x: .56, y: 0, z: 0 }, 430);
    close(m.at(455).x, .56);
    m.sample({ x: -.5, y: .75, z: -.8 }, 463);
    close(m.at(492).x, -.5);
    m.reset();
    assert.equal(m.at(500), null);
    m.sample(origin, 501);
    assert.deepEqual(m.at(530), origin);
});

test('a 30 Hz camera drives a 60 Hz view with limited phase error on all axes', () => {
    const m = new HeadMotion();
    const signal = t => .55 * Math.sin(t * .004);
    let peak = 0;
    for (let i = 0; i < 360; i++) {
        const t = i * 1000 / 60;
        if (i % 2 === 0) {
            const v = signal(t);
            m.sample({ x: v, y: v, z: v }, t);
        }
        if (i < 30) continue;
        const frame = m.at(t + 10);
        for (const value of Object.values(frame)) peak = Math.max(peak, Math.abs(value - signal(t + 10)));
    }
    assert.ok(peak < .075, 'peak position error was ' + peak);
});
