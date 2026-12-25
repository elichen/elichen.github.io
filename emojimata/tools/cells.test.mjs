// Run with node --test emojimata/tools/cells.test.mjs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { C, K, RANGE, Cells, Rule } from '../cells.js';
import { Swarm, randomStream } from '../flight.js';

const read = path => readFileSync(new URL(path, import.meta.url));
const plant = JSON.parse(read('../../drone-racing/model/track.json')).plant;
const model = shape => new Rule(new Uint8Array(read('../model/'+shape+'.bin')).buffer);
const state = (cells, i) => cells.state.slice(C*i, C*(i+1));
const fire = () => 0;

test('a seed can wake at most one hop per generation', () => {
    const bodies = [0, 2, 4, 6, 20].map(x => ({p:[x,0,0]}));
    const cells = new Cells(bodies.length, model('sphere'));
    cells.step(bodies, fire);
    assert.ok(cells.state.every(x => x === 0), 'A blank swarm cannot grow spontaneously');
    cells.seed(0);
    assert.deepEqual([...state(cells,0)], [0,0,0,...Array(13).fill(1)]);
    for (let hop = 1; hop <= 3; hop++) {
        cells.step(bodies, fire);
        assert.ok(state(cells,hop)[3] > .1);
        assert.ok(cells.state.subarray(C*(hop+1)).every(x => x === 0));
    }
    cells.erase(2);
    cells.offline = 2;
    cells.step(bodies, fire);
    assert.equal(cells.degree[2],0);
    assert.ok(state(cells,2).every(x => x === 0));
    assert.equal(cells.degree[3],0);
    cells.offline = -1;
    cells.step(bodies, fire);
    assert.ok(state(cells,2)[3] > .1);
});

test('the post-update mask clears a dying cell and its memory', () => {
    const die = { update(obs, out, i) { out[i+3] = 0; } };
    const cells = new Cells(1, die);
    cells.seed(0);
    cells.step([{p:[0,0,0]}], () => .9);
    assert.equal(state(cells,0)[3], 1, 'Skipped a generation');
    cells.step([{p:[0,0,0]}], fire);
    assert.ok(cells.state.every(x => x === 0));
});

test('only the closest 24 in range contribute, even when the rest are alive', () => {
    const bodies = Array.from({length:K+3}, (_,i) => ({p:[0,0,i/10]}));
    const cells = new Cells(bodies.length, model('cube'));
    cells.seed(K+1);
    cells.step(bodies, fire);
    assert.equal(cells.degree[0], K);
    assert.deepEqual([...cells.id.slice(0,K)], Array.from({length:K}, (_,i) => i+1));
    assert.ok(state(cells,0).every(x => x === 0));
    for (let i=1; i<bodies.length; i++) bodies[i].p[2] = RANGE+i-1;
    cells.sense(bodies);
    assert.equal(cells.degree[0],0);
});

function checkLocality(name) {
    const rand = randomStream(45), rule = model(name);
    const n = 53, a = new Cells(n,rule), b = new Cells(n,rule);
    const order = i => (i*7+1)%n;
    const offset = [-36,402,7000];
    const source = Array.from({length:n}, () => ({p:offset.map(() => 4*rand())}));
    const moved = source.map((_,i) => ({p:source[order(i)].p.map((x,k) => x+offset[k])}));
    a.seed(1);
    b.seed(0);
    for (let j=0; j<20; j++) {
        const draws = source.map(rand);
        let i = 0;
        a.step(source, () => draws[i++]);
        i = 0;
        b.step(moved, () => draws[order(i++)]);
        for (let k=0; k<n; k++) assert.deepEqual(state(b,k),state(a,order(k)));
    }
}

for (const name of ['sphere','torus','heart','cube','poop']) {
    test(name + ' preserves all updates under translation and renumbering', () => checkLocality(name));
}

test('changing formation replaces cell state without moving any body', () => {
    const sim = new Swarm(plant, model('sphere'));
    for (let i=0; i<125; i++) sim.tick();
    const snapshot = () => sim.bodies.map(b => [...b.p, ...b.v, ...b.q, ...b.motor]);
    const before = snapshot();
    sim.reseed(model('torus'),32);
    assert.deepEqual(snapshot(),before);
    assert.equal(sim.stats().live,1);
    assert.equal(state(sim.cells,32)[3],1);
});
