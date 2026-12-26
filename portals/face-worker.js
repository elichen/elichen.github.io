import { FaceLandmarker, FilesetResolver } from './vendor/vision/vision_bundle.mjs';
import { measureEyes } from './view.js';

let model;
async function load() {
    const root = new URL('./vendor/vision', import.meta.url).href;
    const files = await FilesetResolver.forVisionTasks(root, true);
    let delegate = 'GPU';
    try {
        model = await FaceLandmarker.createFromOptions(files, {
            baseOptions: { modelAssetPath: root + '/face_landmarker.task', delegate },
            runningMode: 'VIDEO',
            numFaces: 1,
        });
    } catch {
        delegate = 'CPU';
        model = await FaceLandmarker.createFromOptions(files, {
            baseOptions: { modelAssetPath: root + '/face_landmarker.task', delegate },
            runningMode: 'VIDEO',
            numFaces: 1,
        });
    }
    postMessage({ ready: true, delegate });
}

onmessage = ({ data: { frame, time } }) => {
    try {
        const face = model.detectForVideo(frame, time).faceLandmarks[0];
        const aspect = (frame.displayWidth ?? frame.width) / (frame.displayHeight ?? frame.height);
        postMessage({ eyes: face ? measureEyes(face, aspect) : null, time });
    } catch (error) {
        postMessage({ error: error.message });
    } finally {
        frame.close();
    }
};

load().catch(error => postMessage({ error: error.message }));
