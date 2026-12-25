import { clamp } from './view.js';

const axes = ['x', 'y', 'z'];

// Input is already smoothed by MediaPipe's single-face video tracker.
// Estimate velocity on camera frames, then predict to each render frame.
// All times use the page's monotonic clock, including samples from the worker.
export class HeadMotion {
    constructor() {
        this.position = { x: 0, y: 0, z: 0 };
        this.previous = { x: 0, y: 0, z: 0 };
        this.velocity = { x: 0, y: 0, z: 0 };
        this.output = { x: 0, y: 0, z: 0 };
        this.reset();
    }

    reset() {
        this.time = null;
    }

    sample(point, time) {
        const dt = (time - this.time) / 1000;
        for (const axis of axes) {
            const delta = point[axis] - this.position[axis];
            const movement = point[axis] - this.previous[axis];
            this.previous[axis] = point[axis];
            if (this.time === null || dt < .005 || dt > .12 || Math.abs(delta) > .42) {
                // Don't extrapolate a new face, a missed run of frames or a jump.
                this.position[axis] = point[axis];
                this.velocity[axis] = 0;
                continue;
            }
            // Depth from face size is noisier than lateral position. Use
            // more damping there, especially for a nearly stationary viewer.
            const depth = axis === 'z';
            const speed = movement / dt;
            const gain = 1 - Math.exp(-dt * (depth ? 15 : 30));
            let velocity = this.velocity[axis] + (speed - this.velocity[axis]) * gain;
            if (speed * velocity <= 0 || Math.abs(speed) < Math.abs(velocity)) velocity = speed;
            this.velocity[axis] = velocity;
            const cutoff = depth ? 1.6 + 5 * Math.abs(velocity) : 2.8 + 10 * Math.abs(velocity);
            const alpha = 1 - Math.exp(-2 * Math.PI * dt * cutoff);
            this.position[axis] += delta * alpha;
        }
        this.time = time;
    }

    at(now) {
        if (this.time === null) return null;
        // Limit the lead in both time and distance. If frames stop arriving,
        // settle on the last observation rather than coasting out of view.
        const age = Math.max(0, now - this.time);
        const fade = clamp((130 - age) / 70, 0, 1);
        for (const axis of axes) {
            const v = this.velocity[axis];
            const confidence = clamp((Math.abs(v) - (axis === 'z' ? .15 : .05)) * 3, 0, 1);
            const lead = Math.min(axis === 'z' ? age + 10 : age * .75, 36) / 1000;
            this.output[axis] = this.position[axis] + clamp(v * lead, -.11, .11) * confidence * fade;
        }
        return this.output;
    }
}
