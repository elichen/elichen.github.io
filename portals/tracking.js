import { buildNeutral, headPoseCm } from './view.js';
import { HeadMotion } from './motion.js';

const cameraErrors = {
    NotAllowedError: 'Camera access was blocked. Allow it in your browser’s site settings to try again.',
    NotFoundError: 'No camera found. Connect a camera to use head tracking.',
    NotReadableError: 'The camera is busy. Close other apps using it and try again.',
    SecurityError: 'This browser has disabled camera access.',
};

// A session owns its stream and worker. Closing during a permission prompt,
// a model download, or a pending frame must never reactivate the camera.
export class HeadTracker {
    constructor(onState) {
        this.onState = onState;
        this.motion = new HeadMotion();
        this.session = null;
        this.state = 'off';
    }

    setState(state, message) {
        if (this.state === state && !message) return;
        this.state = state;
        this.onState(state, message);
    }

    async start() {
        if (this.session) return;
        if (!navigator.mediaDevices?.getUserMedia || !window.isSecureContext) {
            this.setState('off', 'Camera tracking needs a supported browser on HTTPS or localhost.');
            return;
        }
        const session = this.session = { processed: 0, processingTime: 0 };
        this.setState('requesting');
        try {
            // Request native 16:9 widescreen so laptop webcams keep their full
            // horizontal FOV instead of cropping 25% off the sides for 4:3.
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 360 }, frameRate: { ideal: 60 } },
                audio: false,
            });
            if (session !== this.session) {
                stream.getTracks().forEach(track => track.stop());
                return;
            }
            session.stream = stream;
            this.setState('starting');
            const fail = message => {
                if (session === this.session) this.stop(message);
            };
            const [track] = stream.getVideoTracks();
            track.onended = () => fail('Camera disconnected.');
            session.timeout = setTimeout(() => fail('Camera startup timed out. Try again.'), 25000);
            const worker = session.worker = new Worker(new URL('./face-worker.js', import.meta.url), { type: 'module' });
            worker.onerror = () => fail('Couldn’t load head tracking. Reload the page to retry.');
            worker.onmessage = ({ data }) => {
                if (session !== this.session) return;
                if (data.error !== undefined) {
                    console.error('Head tracking', data.error);
                    fail('Head tracking couldn’t start. Try reloading in a recent browser.');
                } else if (data.ready) {
                    session.delegate = data.delegate;
                    this.recenter();
                    this.readCamera(session, track).catch(() => fail('Couldn’t read the camera. Try another browser.'));
                } else {
                    clearTimeout(session.timeout);
                    session.busy = false;
                    session.processed++;
                    session.processingTime += performance.now() - session.sent;
                    this.sample(data.eyes, data.time);
                }
            };
        } catch (error) {
            if (session === this.session) this.stop(cameraErrors[error.name] || 'Camera unavailable. Try again.');
        }
    }

    sendFrame(session, frame, time = performance.now()) {
        session.busy = true;
        session.sent = performance.now();
        try {
            session.worker.postMessage({ frame, time }, [frame]);
        } catch (error) {
            frame.close();
            throw error;
        }
    }

    async readCamera(session, track) {
        // Keep only the freshest frame. Reading directly from the camera track
        // avoids a video element's presentation queue and a bitmap copy.
        if (window.MediaStreamTrackProcessor) {
            try {
                const processor = new MediaStreamTrackProcessor({ track, maxBufferSize: 1 });
                const reader = session.reader = processor.readable.getReader();
                while (session === this.session) {
                    const { value: frame, done } = await reader.read();
                    if (done) break;
                    if (session !== this.session || session.busy) {
                        frame.close();
                        continue;
                    }
                    this.sendFrame(session, frame);
                }
                if (session === this.session) this.stop('Camera disconnected.');
                return;
            } catch {
                session.reader?.cancel().catch(() => {});
                if (session !== this.session) return;
                session.busy = false;
            }
        }

        // Some browsers only expose track processors in dedicated workers.
        const video = session.video = document.createElement('video');
        video.muted = video.playsInline = true;
        video.srcObject = session.stream;
        await video.play();
        let last = -1;
        const next = () => {
            if (video.requestVideoFrameCallback) session.videoFrame = video.requestVideoFrameCallback(read);
            else session.raf = requestAnimationFrame(read);
        };
        const read = async (now, meta) => {
            if (session !== this.session) return;
            next();
            if (session.busy || video.readyState < 2 || video.currentTime === last) return;
            session.busy = true;
            last = video.currentTime;
            try {
                const frame = await createImageBitmap(video);
                if (session !== this.session) return frame.close();
                this.sendFrame(session, frame, meta?.captureTime ?? now);
            } catch {
                if (session === this.session) this.stop('Couldn’t read the camera. Try another browser.');
            }
        };
        if (session === this.session) next();
    }

    recenter() {
        this.samples = [];
        this.neutral = null;
        this.lastFace = 0;
        this.motion.reset();
        if (this.session?.worker) this.setState('finding');
    }

    sample(eyes, time) {
        if (!eyes) {
            if (performance.now() - this.lastFace > 550) {
                this.samples.length = 0;
                this.setState('finding');
                this.motion.reset();
            }
            return;
        }
        this.lastFace = performance.now();
        if (!this.neutral) {
            this.samples.push(eyes);
            if (this.samples.length < 6) return;
            this.neutral = buildNeutral(this.samples);
            this.samples.length = 0;
        }
        this.setState('tracking');
        this.motion.sample(headPoseCm(eyes, this.neutral), time);
    }

    stop(message) {
        const session = this.session;
        this.session = null;
        if (session) {
            clearTimeout(session.timeout);
            session.reader?.cancel().catch(() => {});
            cancelAnimationFrame(session.raf);
            if (session.videoFrame !== undefined) session.video.cancelVideoFrameCallback(session.videoFrame);
            session.worker?.terminate();
            session.stream?.getTracks().forEach(track => track.stop());
            if (session.video) session.video.srcObject = null;
        }
        this.neutral = this.samples = null;
        this.motion.reset();
        this.setState('off', message);
    }
}
