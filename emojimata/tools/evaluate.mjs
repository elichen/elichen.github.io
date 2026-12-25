// Flight tests use exactly the browser's model and 4 ms rigid-body physics.
// These target functions are never imported by the demo.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { Rule, C } from '../cells.js';
import { Swarm, TICK, randomStream } from '../flight.js';

const plant = JSON.parse(readFileSync(new URL('../../drone-racing/model/track.json',import.meta.url))).plant;
const shapes = ['sphere','torus','heart','cube','poop'];
const folder = process.env.WEIGHTS || fileURLToPath(new URL('../model/',import.meta.url));
const load = name => new Rule(new Uint8Array(readFileSync(resolve(folder,name+'.bin'))).buffer);

function distance(x,y,z,shape) {
    if (shape === 'sphere') return Math.hypot(x,y,z)-3.85;
    if (shape === 'torus') return Math.hypot(Math.hypot(x,y)-3.18,z)-1.32;
    if (shape === 'cube') {
        const a = Math.abs(x)-2.52, b = Math.abs(y)-2.52, c = Math.abs(z)-2.52;
        return Math.hypot(Math.max(0,a),Math.max(0,b),Math.max(0,c)) + Math.min(0,Math.max(a,b,c))-.38;
    }
    x = Math.abs(x);
    z += 4.8;
    const d2 = 2.03**2+5.46**2, k = 2.18, along = (2.03*x+5.46*z)/d2;
    const perp = Math.sqrt(Math.max(1e-7,x*x+y*y+z*z-d2*along*along));
    const t = Math.max(0,Math.min(1,along+k*perp/Math.sqrt(d2*(d2-k*k))));
    return Math.hypot(x-2.03*t,y,z-5.46*t)-(.19+k*t);
}

function surface(shape) {
    if (shape === 'poop') {
        // Share the exact training cloud, including which samples are white.
        const generator = fileURLToPath(new URL('../train/emoji_target.py',import.meta.url));
        return JSON.parse(execFileSync('python3',[generator]));
    }
    const rand = randomStream(147);
    const samples = [];
    while (samples.length < 1024) {
        const p = [rand()*10-5,rand()*10-5,rand()*10-5];
        if (Math.abs(distance(...p,shape)) < .02) samples.push(p);
    }
    return samples;
}
const samples = Object.fromEntries(shapes.map(name => [name, surface(name)]));
const mean = xs => xs.reduce((sum,x) => sum+x,0)/xs.length;

function nearest([x,y,z], cloud) {
    let best = Infinity;
    for (const p of cloud) best = Math.min(best, (x-p[0])**2+(y-p[1])**2+(z-p[2])**2);
    return Math.sqrt(best);
}

function measure(sim,shape) {
    const com = [0,1,2].map(a => mean(sim.bodies.map(b=>b.p[a])));
    const pos = sim.bodies.map(b=>b.p.map((p,a)=>p-com[a]));
    const cloud = samples[shape];
    const errors = pos.map(p => shape === 'poop' ? nearest(p,cloud) : Math.abs(distance(...p, shape)));
    // Reverse error catches collapse to an isolated patch of the right surface.
    const gaps = cloud.map(p => nearest(p,pos));
    const {live,rms,altitude} = sim.stats();
    const result = {mae:mean(errors), worst:Math.max(...errors), gap:mean(gaps), hole:Math.max(...gaps), live,rms,altitude};
    if (shape === 'poop') {
        const face = cloud.filter(p => p[3]);
        const lit = pos.filter((_,i) => sim.cells.state[i*C+7] > 1.5 && sim.cells.state[i*C+3] > .1);
        const faceGaps = face.map(p => nearest(p,lit));
        result.white = lit.length;
        result.face = lit.length ? mean(faceGaps) : null;
        result.covered = faceGaps.filter(d => d<.5).length;
        result.extra = lit.filter(p => nearest(p,face)>.5).length;
    }
    return result;
}

function flight(sim,shape,source,seed) {
    const start = sim.time, contacts = sim.contacts;
    let min = Infinity;
    function run(seconds) {
        while (sim.time < start+seconds) {
            sim.tick();
            min = Math.min(min,sim.minDistance);
        }
    }
    run(6);
    const at6 = measure(sim,shape).mae;
    run(16);
    const initial = measure(sim,shape);
    const eye = args.includes('--face-gust') && shape === 'poop'
        ? sim.bodies.find((_,i) => sim.cells.state[i*C+7] > 1.5) : null;
    const hit = sim.disturb((eye || sim.bodies[17]).p,[.6,-.75,.28],2.92,1.2);
    run(19);
    const restored = sim.stats().live;
    run(28);
    const after = measure(sim,shape);
    const record = {shape,source,seed,seedAll,ablate,freezeMemory,at6,initial,hit,restored,after,min,contacts:sim.contacts-contacts};
    console.log(JSON.stringify(record,(_,v)=> typeof v==='number'? Number(v.toFixed(4)):v));
    assert.ok(Number.isFinite(after.mae+initial.mae+min), 'Flight diverged');
    assert.ok(sim.bodies.every(b=>b.p[2]>.04 && Math.abs(Math.hypot(...b.q)-1)<1e-6));
    if (process.env.STRICT && !ablate && !freezeMemory) {
        assert.equal(record.contacts,0,'Airframe contact');
        assert.equal(initial.live,sim.bodies.length,'Some cells never became active');
        assert.equal(restored,sim.bodies.length,'Cells still inactive 3 seconds after the gust');
        assert.equal(after.live,sim.bodies.length,'Some cells stayed inactive');
        for (const result of [initial,after]) {
            if (shape==='poop') {
                // These are distances to discrete samples, not a continuous surface.
                assert.ok(result.mae<.42 && result.gap<.42,'Incomplete emoji');
                assert.ok(result.face!==null && result.face<.35 && result.covered>=17,'Incomplete face');
            } else assert.ok(result.mae<.22 && result.gap<.55,'Incomplete formation');
        }
    }
}

const args = process.argv.slice(2);
const name = args.find(arg=>shapes.includes(arg));
const trials = Number(process.env.TRIALS || 1);
const baseSeed = Number(process.env.SEED || 2026);
const ablate = args.includes('--ablate');
const seedAll = ablate || args.includes('--seed-all');
const freezeMemory = args.includes('--freeze-memory');
for (let k = 0; k < trials; k++) {
    const seed = baseSeed+k;
    for (const shape of name?[name]:shapes) {
        const starts = args.includes('--transitions') ? shapes.filter(s=>s!==shape) : ['scatter'];
        for (const source of starts) {
            const sim = new Swarm(plant,load(source === 'scatter'?shape:source),seed);
            if (source !== 'scatter') {
                for (let i=0; i<16/TICK; i++) sim.tick();
                sim.reseed(load(shape), Math.floor(sim.random()*sim.bodies.length));
            }
            if (seedAll) {
                // Seed every cell so losing communication cannot simply
                // prevent the first wave of activation. Keep the guard on.
                for (let i=0; i<sim.bodies.length; i++) sim.cells.seed(i);
                if (ablate) sim.cells.sense = () => sim.cells.degree.fill(0);
            }
            if (freezeMemory) {
                // Leave motion and life alone. Reset only the twelve hidden
                // channels of living cells to the seed value each generation.
                const { cells } = sim, step = cells.step.bind(cells);
                cells.step = (...args) => {
                    step(...args);
                    for (let j=0; j<cells.state.length; j+=C) {
                        if (cells.state[j+3]>.1) cells.state.fill(1,j+4,j+C);
                    }
                };
            }
            flight(sim,shape,source,seed);
        }
    }
}
