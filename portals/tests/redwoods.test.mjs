import assert from 'node:assert/strict';
import test from 'node:test';
import { DoubleSide, Group, MeshBasicMaterial, PerspectiveCamera, Raycaster } from '../vendor/three/three.module.min.js';
import { project, windowShape } from '../view.js';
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
    const camera = new PerspectiveCamera(60, 1.6, .06, 250);
    const ray = new Raycaster();
    const scene = { elevation: 1.54, horizon: .54 };
    function firstTree(x) {
        project(camera, windowShape(1.6), { x, y: 0, z: 0 }, scene);
        camera.updateMatrixWorld();
        ray.setFromCamera({ x: 0, y: 2 * scene.horizon - 1 }, camera);
        const [hit] = ray.intersectObjects(grove.children);
        assert.ok(hit, 'expected to hit tree geometry');
        return -hit.point.z;
    }
    const near = firstTree(0);
    assert.ok(near > 8 && near < 11);
    assert.ok(firstTree(-.6) > near + 5);
});
