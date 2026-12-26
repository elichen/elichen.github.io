import assert from 'node:assert/strict';
import test from 'node:test';
import { HeadTracker } from '../tracking.js';

const straight = { u: .5, v: .55, spacing: .072, span: .216, aspect: 16 / 9 };

test('calibration survives brief misses and resets on request', () => {
    const states = [];
    const tracker = new HeadTracker(state => states.push(state));
    tracker.session = { worker: {} };
    tracker.recenter();
    for (let i = 0; i < 5; ++i) tracker.sample(straight, i * 33);
    assert.equal(tracker.motion.at(150), null);
    tracker.sample(straight, 165);
    // Move head right (u decreases in unmirrored webcam) and lean closer (span increases)
    tracker.sample({ ...straight, u: .42, span: .24 }, 198);
    const pose = tracker.motion.at(208);
    assert.ok(pose.x > 0 && pose.z < tracker.neutral.z);
    tracker.sample(null, 231);
    assert.equal(tracker.state, 'tracking');
    tracker.lastFace -= 600;
    tracker.sample(null, 831);
    assert.equal(tracker.motion.at(831), null);
    tracker.sample(straight, 864);
    assert.ok(Math.abs(tracker.motion.at(865).x) < 1e-6);
    tracker.recenter();
    assert.equal(tracker.neutral, null);
    assert.equal(tracker.motion.at(870), null);
    assert.deepEqual(states, ['finding', 'tracking', 'finding', 'tracking', 'finding']);
});

test('stale camera frames are closed instead of queued behind inference', async t => {
    const tracker = new HeadTracker(() => {});
    const closed = [], sent = [];
    const session = tracker.session = { worker: {
        postMessage({ frame }) { sent.push(frame.id); },
    } };
    const stream = new ReadableStream({
        start(controller) {
            for (const id of [1, 2, 3]) controller.enqueue({ id, close() { closed.push(id); } });
        },
    });
    const oldWindow = globalThis.window;
    const oldProcessor = globalThis.MediaStreamTrackProcessor;
    t.after(() => {
        if (oldWindow === undefined) delete globalThis.window;
        else globalThis.window = oldWindow;
        if (oldProcessor === undefined) delete globalThis.MediaStreamTrackProcessor;
        else globalThis.MediaStreamTrackProcessor = oldProcessor;
    });
    globalThis.window = globalThis;
    globalThis.MediaStreamTrackProcessor = class {
        constructor({ maxBufferSize }) {
            assert.equal(maxBufferSize, 1);
            this.readable = stream;
        }
    };
    const reading = tracker.readCamera(session, {});
    await new Promise(resolve => setImmediate(resolve));
    tracker.session = null;
    await session.reader.cancel();
    await reading;
    assert.deepEqual(sent, [1]);
    assert.deepEqual(closed, [2, 3]);
});
