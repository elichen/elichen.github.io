import assert from 'node:assert/strict';
import test from 'node:test';
import { HeadTracker } from '../tracking.js';

const straight = { x: .03, y: -.2, span: .22 };

test('calibration survives brief misses and resets on request', () => {
    const states = [];
    const tracker = new HeadTracker(state => states.push(state));
    tracker.session = { worker: {} };
    tracker.recenter();
    for (let i = 0; i < 5; ++i) tracker.sample(straight, i * 33);
    assert.equal(tracker.motion.at(150), null);
    tracker.sample(straight, 165);
    tracker.sample({ ...straight, x: .3, span: .24 }, 198);
    const offset = tracker.motion.at(208);
    assert.ok(offset.x > 0 && offset.z > 0);
    tracker.sample(null, 231);
    assert.equal(tracker.state, 'tracking');
    tracker.lastFace -= 600;
    tracker.sample(null, 831);
    assert.equal(tracker.motion.at(831), null);
    tracker.sample(straight, 864);
    assert.ok(Math.abs(tracker.motion.at(865).x) < 1e-8);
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
