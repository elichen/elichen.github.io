import assert from 'node:assert/strict';
import test from 'node:test';
import { DoubleSide, Group, MeshBasicMaterial, PerspectiveCamera, Raycaster } from '../vendor/three/three.module.min.js';
import { estimateViewportCm, project } from '../view.js';
import { margin } from '../scenes/redwoods/ground.js';
import { trees } from '../scenes/redwoods/trees.js';

const grove = new Group();
const material = new MeshBasicMaterial({ side: DoubleSide });
const forest = trees(grove, { bark: material, distant: material });

test('redwood trunks leave room for the trail', () => {
    for (const [x, z, radius] of forest) {
        assert.ok(margin(x, z) > radius, `tree at ${x}, ${z} overlaps the path`);
    }
});

test('a sideways lean uncovers a more distant trunk through the same spot on the window', () => {
    const viewport = estimateViewportCm(1710, 1107, { screenW: 1710, screenH: 1107, dpr: 2 });
    const camera = new PerspectiveCamera(60, viewport.aspect, .06, 250);
    const ray = new Raycaster();
    const scene = { elevation: 1.54, horizon: .54 };
    function firstTree(xCm) {
        project(camera, viewport, { x: xCm, y: 0, z: 60 }, scene);
        camera.updateMatrixWorld();
        ray.setFromCamera({ x: 0, y: 0 }, camera);
        const [hit] = ray.intersectObjects(grove.children);
        assert.ok(hit, 'expected to hit tree geometry');
        return -hit.point.z;
    }
    const near = firstTree(0);
    assert.ok(near > 8 && near < 12, `expected center trunk near 10 m, got ${near}`);
    assert.ok(firstTree(-12) > near + 5);
});
