// Audio is unlocked by the sound button. Keep the user's preference across
// scenes, even when one has no soundtrack, and ignore superseded downloads.
export class Ambience {
    constructor(button, notice) {
        this.button = button;
        this.notice = notice;
        this.enabled = false;
        this.request = 0;
        this.buffers = new Map();
        button.onclick = () => {
            this.enabled = !this.enabled;
            this.play(this.url);
        };
    }

    async play(url) {
        const request = ++this.request;
        this.url = url;
        if (this.playing) {
            const { gain, source } = this.playing;
            const now = this.context.currentTime;
            gain.gain.cancelScheduledValues(now);
            gain.gain.setTargetAtTime(0, now, .08);
            source.stop(now + .45);
            this.playing = null;
        }
        this.button.hidden = !url;
        this.button.setAttribute('aria-pressed', this.enabled);
        const label = this.enabled ? 'Turn sound off' : 'Turn sound on';
        this.button.setAttribute('aria-label', label);
        this.button.title = label + ' (M)';
        if (!this.enabled || !url) return;
        try {
            const context = this.context ??= new AudioContext();
            await context.resume();
            if (!this.buffers.has(url)) {
                this.buffers.set(url, fetch(url).then(r => r.arrayBuffer()).then(bytes => context.decodeAudioData(bytes)));
                if (this.buffers.size > 2) this.buffers.delete(this.buffers.keys().next().value);
            }
            const buffer = await this.buffers.get(url);
            if (request !== this.request) return;
            const source = context.createBufferSource();
            source.buffer = buffer;
            source.loop = true;
            const gain = context.createGain();
            gain.gain.value = 0;
            gain.gain.setTargetAtTime(.72, context.currentTime, .17);
            source.connect(gain).connect(context.destination);
            source.start();
            this.playing = { gain, source };
        } catch {
            this.buffers.delete(url);
            if (request !== this.request) return;
            this.enabled = false;
            this.play(url);
            this.notice('Sound couldn’t start. Try again.');
        }
    }

    pause(hidden) {
        if (hidden) this.context?.suspend();
        else if (this.enabled) this.context?.resume();
    }
}
