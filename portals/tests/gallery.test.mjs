import assert from 'node:assert/strict';
import test from 'node:test';
import { Scene, Mesh, BoxGeometry, MeshBasicMaterial } from '../vendor/three/three.module.min.js';
import { scenes } from '../scenes/index.js';
import { loadScene, trimScenes } from '../gallery.js';
import { access } from 'node:fs/promises';

test('scene links are unique and every registered asset exists', async () => {
    const ids = new Set();
    for (const item of scenes) {
        assert.ok(item.name);
        assert.match(item.id, /^[a-z0-9-]+$/);
        assert.ok(!ids.has(item.id));
        ids.add(item.id);
        assert.equal(typeof (await item.load()).default, 'function');
        await access(new URL('../' + item.preview, import.meta.url));
        if (item.audio) await access(new URL('../' + item.audio, import.meta.url));
    }
});

test('concurrent requests share one build, failed builds can be retried', async () => {
    let tries = 0;
    const item = {
        name: 'Example',
        load: async () => ({
            default() {
                if (!tries++) throw new Error('test failure');
                return { world: new Scene() };
            },
        }),
    };
    await assert.rejects(loadScene(item), /test failure/);
    const [a, b] = await Promise.all([loadScene(item), loadScene(item)]);
    assert.equal(a, b);
    assert.equal(tries, 2);
});

test('eviction releases private resources and preserves shared geometry', async () => {
    let releases = 0, geometryReleased = 0, materialReleased = 0;
    const shared = new BoxGeometry();
    shared.addEventListener('dispose', () => geometryReleased++);
    function entry() {
        return {
            load: async () => ({
                default() {
                    const world = new Scene();
                    const material = new MeshBasicMaterial();
                    material.addEventListener('dispose', () => materialReleased++);
                    world.add(new Mesh(shared, material));
                    return { world, dispose() { releases++; } };
                },
            }),
        };
    }
    const first = entry(), second = entry(), third = entry();
    await loadScene(first);
    const kept = await loadScene(second);
    await loadScene(third);
    trimScenes(third, second);
    assert.equal(await loadScene(second), kept);
    assert.equal(releases, 1);
    assert.equal(materialReleased, 1);
    assert.equal(geometryReleased, 0);
});
