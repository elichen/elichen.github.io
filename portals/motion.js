import { clamp } from './view.js';

const axes = ['x', 'y', 'z'];

// Speed-adaptive One-Euro-style filter + short-horizon velocity predictor
// operating directly in physical centimeters. Suppresses sub-millimeter
// webcam jitter when still, responds crisply to head motion, and leads camera
// frames to reduce perceived glass-to-glass lag without coasting after stops.
export class HeadMotion {
    constructor() {
        this.position = { x: 0, y: 0, z: 60 };
        this.previous = { x: 0, y: 0, z: 60 };
        this.velocity = { x: 0, y: 0, z: 0 };
        this.output = { x: 0, y: 0, z: 60 };
        this.reset();
    }

    reset() {
        this.time = null;
    }

    sample(point, time) {
        const dt = (time - this.time) / 1000;
        for (const axis of axes) {
            const depth = axis === 'z';
            const delta = point[axis] - this.position[axis];
            const movement = point[axis] - this.previous[axis];
            this.previous[axis] = point[axis];
            // Don't extrapolate a fresh lock, a dropped run, or a large jump.
            if (this.time === null || dt < .005 || dt > .12 || Math.abs(delta) > (depth ? 20 : 14)) {
                this.position[axis] = point[axis];
                this.velocity[axis] = 0;
                continue;
            }
            const speed = movement / dt; // cm/s
            const gain = 1 - Math.exp(-dt * (depth ? 16 : 32));
            let velocity = this.velocity[axis] + (speed - this.velocity[axis]) * gain;
            if (speed * velocity <= 0 || Math.abs(speed) < Math.abs(velocity)) velocity = speed;
            this.velocity[axis] = velocity;
            // Higher responsiveness on X/Y; stronger stillness damping on Z
            // where monocular depth from face width is noisier.
            const cutoff = depth ? 1.8 + .25 * Math.abs(velocity) : 3.5 + .45 * Math.abs(velocity);
            const alpha = 1 - Math.exp(-2 * Math.PI * dt * cutoff);
            this.position[axis] += delta * alpha;
        }
        this.time = time;
    }

    at(now) {
        if (this.time === null) return null;
        // Limit lead in both time and distance so stalling frames settle cleanly
        // onto the last observation rather than coasting past the viewer.
        const age = Math.max(0, now - this.time);
        const fade = clamp((130 - age) / 70, 0, 1);
        for (const axis of axes) {
            const depth = axis === 'z';
            const v = this.velocity[axis];
            const threshold = depth ? 3.5 : 1.0; // cm/s
            const confidence = clamp((Math.abs(v) - threshold) / (depth ? 6 : 2.5), 0, 1);
            const lead = Math.min(depth ? age + 10 : age * .85 + 8, 45) / 1000;
            const maxLead = depth ? 3.0 : 2.2; // cm
            this.output[axis] = this.position[axis] + clamp(v * lead, -maxLead, maxLead) * confidence * fade;
        }
        return this.output;
    }
}
