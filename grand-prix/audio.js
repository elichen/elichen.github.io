import { CENTER_ALLOWANCE, slipAngles } from './sim.js';

// The dash and the sound share a virtual eight-speed gearbox. The physics
// model has a continuous power curve, so this never changes the car's speed.
const GEAR_TOP = [0, 22, 32, 41, 50, 60, 70, 80, 96]; // m/s at 18,500 rpm
const EFFECTS = ['idle', 'shift', 'blip', 'wind', 'tires', 'kerb', 'runoff', 'impact', 'stands'];
const clamp = x => Math.max(0, Math.min(1, x));

export function gearFor(speed) {
    let gear = 1;
    while (gear < 8 && speed >= GEAR_TOP[gear]) gear++;
    return gear;
}

// Velocity along the line from the microphone to the car, in world coordinates.
function radial(state, dx, dz) {
    const [, , yaw, u, v] = state;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    return dx * (c * u - s * v) - dz * (s * u + c * v);
}

class Motor {
    constructor(mix, rival = false) {
        this.mix = mix;
        this.rival = rival;
        this.cut = 0;
        this.lastShift = -1;
        this.filter = mix.ctx.createBiquadFilter();
        this.filter.Q.value = -3;
        this.pan = mix.ctx.createStereoPanner();
        this.level = mix.ctx.createGain();
        this.level.gain.value = 0;
        this.filter.connect(this.pan).connect(this.level).connect(mix.bus);
        this.level.connect(mix.reflection);
        // Offset the second car so two cars at equal revs don't phase-lock.
        const offset = rival ? 0.37 : 0;
        this.engine = mix.loop('engine', this.filter, offset);
        this.exhaust = mix.loop('exhaust', this.filter, offset);
        this.idle = mix.loop('idle', this.filter, offset);
    }

    position(car, focus, view, grid, load, t) {
        const { camera, cars, mode } = view;
        const tv = mode === 'tv', onboard = mode === 'onboard';

        // A fixed trackside microphone hears both cars sweep past. The chase
        // and onboard microphones travel with the player, so only the other
        // car gets a relative pitch shift in those views.
        let volume = 1, pan = 0, doppler = 1, distance = 0;
        if (tv || this.rival) {
            const pos = cars[car.name].position;
            distance = Math.max(1, camera.position.distanceTo(pos));
            const dx = (pos.x - camera.position.x) / distance;
            const dz = (pos.z - camera.position.z) / distance;
            const away = grid ? 0 : radial(car.state, dx, dz);
            if (tv) {
                const { right } = view.tv;
                pan = (dx * right.x + dz * right.z) * 0.72;
                volume = (this.rival ? 0.7 : 1.32) / Math.hypot(1, distance / 29);
            } else {
                const right = camera.matrixWorld.elements;
                pan = 0.88 * (dx * right[0] + dz * right[2]);
                volume = 0.53 / (1 + (distance / 25) ** 2);
            }
            const listener = tv || grid ? 0 : radial(focus.state, dx, dz);
            doppler = (343 + listener) / (343 + away);
        }
        this.distance = distance;
        const cutoff = (onboard ? 6800 : 11900) * (0.51 + 0.49 * load) / (1 + distance / 75);
        this.filter.frequency.setTargetAtTime(cutoff, t, 0.045);
        this.pan.pan.setTargetAtTime(pan, t, 0.045);
        this.level.gain.setTargetAtTime(volume, t, 0.035);
        return doppler;
    }

    update(car, focus, view, gridProgress, t) {
        const onboard = view.mode === 'onboard';
        const [, , , speed, , , , throttle] = car.state;
        const gear = gearFor(speed);
        const out = car.out;
        const grid = gridProgress !== null;
        const rpm = grid ? 5100 + 6800 * gridProgress : out ? 4900 : Math.max(5100, 18500 * speed / GEAR_TOP[gear]);
        const load = grid ? 0.15 + 0.35 * gridProgress : out ? 0 : throttle;
        const doppler = this.position(car, focus, view, grid, load, t);

        // Short torque cut on upshifts, throttle blip on downshifts. Don't
        // interpret a crash, rejoin or first frame as a series of gear changes.
        if (this.gear && out && !this.out && out.reason === 'into the wall') {
            this.mix.play('impact', this.filter, 0.92, 1);
        }
        if (this.gear && gear !== this.gear && !grid && !out && !this.out && t - this.lastShift > 0.15) {
            this.lastShift = t;
            const up = gear > this.gear;
            this.mix.play('shift', this.filter, onboard ? 0.51 : 0.36, (up ? 1.19 : 0.94) * doppler);
            if (up) this.cut = t + 0.048;
            else this.mix.play('blip', this.filter, 0.36, rpm / 18000 * doppler);
        }
        this.gear = gear;
        this.out = out;

        // Both loaded loops were tuned to 18,000 rpm. A four-stroke V10 fires
        // five times per turn, giving a 1,500 Hz exhaust note at that speed.
        const revs = rpm / 18000 * doppler * (this.rival ? 1.009 : 1);
        const blend = clamp((rpm - 5100) / 6400);
        const power = t < this.cut ? 0.16 : load;
        // Across a cut, switch pitch directly to the new microphone.
        const shot = view.mode === 'tv' ? view.tv : null;
        const glide = this.shot === shot ? 0.018 : 0.002;
        this.shot = shot;
        this.idle(t, Math.min(1.6, rpm / 5050) * doppler, 0.64 * (1 - blend), glide);
        this.engine(t, revs, (0.32 + 0.25 * blend) * (0.8 + 0.2 * power), glide);
        this.exhaust(t, revs, blend * (0.12 + 0.67 * power) * (onboard ? 0.87 : 1), glide);
    }
}

// One mix per race. All loops and one-shots pass through the same fade so
// ending a race silences everything, even with the audio context still open.
class Mix {
    constructor(ctx, buffers) {
        this.ctx = ctx;
        this.buffers = buffers;
        this.sources = new Set();
        this.bus = ctx.createGain();
        this.bus.gain.value = 0.64;
        this.bus.connect(ctx.destination);
        // Trackside microphones also pick up a quieter, delayed reflection
        // from the barriers. Keep it out of the cockpit and chase mixes.
        this.reflection = ctx.createDelay(0.15);
        this.reflection.delayTime.value = 0.095;
        this.echo = ctx.createGain();
        this.echo.gain.value = 0;
        this.reflection.connect(this.echo).connect(this.bus);
        this.focus = new Motor(this);
        this.wind = this.loop('wind');
        this.stands = this.loop('stands');
        this.tires = this.loop('tires', this.focus.filter);
        this.kerb = this.loop('kerb', this.focus.filter);
        this.runoff = this.loop('runoff', this.focus.filter);
    }

    play(name, output, level, rate, loop = null) {
        const buffer = this.buffers[name];
        if (!buffer) return;
        const source = this.ctx.createBufferSource(), gain = this.ctx.createGain();
        source.buffer = buffer;
        source.loop = !!loop;
        source.playbackRate.value = rate;
        gain.gain.value = level;
        source.connect(gain).connect(output);
        this.sources.add(source);
        source.onended = () => this.sources.delete(source);
        source.start(loop?.start ?? 0, loop?.offset ?? 0);
        return { rate: source.playbackRate, level: gain.gain };
    }

    // Each layer fades in as its file arrives. A late download never starts
    // a sound on its own, only a frame of a live race can do that.
    loop(name, output = this.bus, offset = 0) {
        let voice;
        return (t, rate, level, glide = 0.028) => {
            if (!voice) {
                if (!this.buffers[name]) return;
                t += 0.008; // schedule all the loops from this frame on the same audio sample
                voice = this.play(name, output, 0, rate, { start: t, offset });
            }
            voice.rate.setTargetAtTime(rate, t, glide);
            voice.level.setTargetAtTime(level, t, 0.025);
        };
    }

    update(race, view, gridTime) {
        const t = this.ctx.currentTime;
        const car = race.watch ? race.ai : race.you;
        const grid = race.phase === 'grid' ? clamp((gridTime - 2) / 3) : null;
        this.focus.update(car, car, view, grid, t);
        if (!race.watch) {
            this.rival ??= new Motor(this, true);
            this.rival.update(race.ai, car, view, grid, t);
        }

        const [x, y, , u, , , , , brake] = car.state;
        const speed = grid === null ? clamp(u / 92) : 0;
        const tv = view.mode === 'tv', onboard = view.mode === 'onboard';
        this.echo.gain.setTargetAtTime(tv ? 0.23 : 0, t, 0.04);
        const wind = tv ? 0.54 / (1 + (this.focus.distance / 32) ** 2) : onboard ? 0.45 : 0.28;
        this.wind(t, 0.65 + 0.5 * speed, speed ** 1.55 * wind);

        // Tire slip at the two axles. Hard braking adds scrub, grass replaces
        // it with the sound of debris hitting the underside of the car.
        const [front, rear] = slipAngles(car.state);
        const slip = clamp((Math.max(Math.abs(front), Math.abs(rear)) - 0.07) / 0.11);
        const scrub = car.out?.reason === 'spun' ? 1 : Math.max(slip, 0.32 * brake ** 2);
        const rolling = clamp(speed * 5);
        this.tires(t, 1.18 + 0.28 * speed + 0.12 * scrub, car.onGrass ? 0 : 0.46 * rolling * scrub);
        this.runoff(t, 0.75 + speed, car.onGrass ? 0.64 * rolling : 0);

        // Margin includes 1.2 m of allowance. The outer tire is 0.8 m
        // from the car's center and the painted kerb spans 0.2–1.5 m.
        const edge = CENTER_ALLOWANCE + 0.8 - car.margin;
        const kerb = edge >= 0.2 && edge <= 1.5 && view.circuit.hasKerb(x, y);
        this.kerb(t, 0.54 + 1.14 * speed, kerb ? 0.31 * rolling : 0);

        // The grandstand only runs along the start/finish straight.
        const line = Math.min(car.s, race.track.length - car.s);
        this.stands(t, 1, (tv ? 0.18 : onboard ? 0.045 : 0.095) * clamp((190 - line) / 110));
    }

    async stop(fade) {
        const t = this.ctx.currentTime;
        this.bus.gain.setTargetAtTime(0, t, fade / 6);
        await Promise.all(Array.from(this.sources, source => new Promise(resolve => {
            source.onended = resolve;
            source.stop(t + fade);
        })));
        this.bus.disconnect();
    }
}

export class Engine {
    constructor(onUnavailable) {
        this.onUnavailable = onUnavailable;
        this.on = false;
        this.running = false;
        this.buffers = {};
        this.fading = 0;
    }

    async sample(name) {
        if (this.buffers[name]) return this.buffers[name];
        try {
            const url = new URL(`./sounds/${name}.wav`, import.meta.url);
            const response = await fetch(url);
            if (!response.ok) throw new Error(`HTTP ${response.status}`);
            return await this.ctx.decodeAudioData(await response.arrayBuffer());
        } catch (err) {
            console.warn(`Could not load ${name} sound`, err);
        }
    }

    async load() {
        this.loading = true;
        // Start the tuned pair in phase, independently of the other effects.
        const pair = Promise.all([this.sample('engine'), this.sample('exhaust')]);
        const effects = EFFECTS.map(async name => { this.buffers[name] = await this.sample(name); });
        [this.buffers.engine, this.buffers.exhaust] = await pair;
        await Promise.all(effects);
        this.loading = false;
        if (!this.buffers.engine && !this.buffers.exhaust && this.mix) this.unavailable();
    }

    unavailable() {
        this.on = false;
        this.sync();
        this.onUnavailable?.();
    }

    toggle() {
        this.on = !this.on;
        this.sync();
        return this.on;
    }

    start() {
        this.running = true;
        this.sync();
    }

    stop(fade = 0.04) {
        this.running = false;
        this.sync(fade);
    }

    get active() { return this.on && this.running && !document.hidden; }

    async sync(fade = 0.04) {
        if (!this.active) {
            if (!this.mix) return;
            const mix = this.mix;
            this.mix = null;
            // Suspending freezes the audio clock. Wait for every outgoing
            // mix to finish, including when the user leaves during a fade.
            this.fading++;
            await mix.stop(fade);
            this.fading--;
            if (!this.fading && !this.active) this.ctx.suspend();
            return;
        }
        if (this.mix) return;
        try {
            this.ctx ??= new AudioContext();
            if (this.ctx.state !== 'running') await this.ctx.resume();
            if (!this.active && !this.fading) this.ctx.suspend();
            if (!this.active || this.mix) return;
            this.mix = new Mix(this.ctx, this.buffers);
            if (!this.loading) this.load();
        } catch (err) {
            console.warn('Could not start audio', err);
            this.unavailable();
        }
    }

    update(race, view, gridTime) {
        this.mix?.update(race, view, gridTime);
    }
}
