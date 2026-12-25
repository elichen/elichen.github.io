import * as T from '../vendor/three/three.module.min.js';
import { ball, basic, batch, box, curve, glow, group, mesh, rod, random, TAU } from '../geometry.js';

// Silhouettes against the moon. These run behind the village, beyond the
// atmospheric fog used for the trees, so their colors include their own haze.
function silhouette(color, strength = 1) {
    const mat = basic(color, strength);
    mat.fog = false;
    return mat;
}
const hide = silhouette(0x241b30), night = silhouette(0x121626);
const harness = silhouette(0x9b3024), gold = silhouette(0xeeb14d);
const scarlet = silhouette(0x951528), white = silhouette(0x98abd2);
const bulb = silhouette(0xff2911, 6);

function reindeer(train, lead) {
    const body = group(train);
    ball(body, hide, 0, 0, 0, .635, .243, .231);
    ball(body, hide, .396, .041, 0, .263, .312, .224);
    ball(body, white, -.577, .081, 0, .176, .062, .081).rotation.z = -.65;
    rod(body, hide, [.41, .104, 0], [.765, .546, 0], .214, .119);
    ball(body, hide, .816, .54, 0, .173, .179, .127);
    rod(body, hide, [.83, .516, 0], [1.125, .457, 0], .155, .069);
    rod(body, harness, [.553, .304, 0], [.623, .393, 0], .184, .162);
    ball(body, gold, .763, .216, .036, .053);
    ball(body, lead ? bulb : night, 1.125, .47, 0, .066);
    if (lead) glow(body, 0xff2610, 1.21, .49, .084, .796, .796, 1.4);
    const legs = [];
    for (const s of [-1, 1]) {
        const z = s * .139;
        ball(body, hide, .69, .644, z, .129, .06, .07).rotation.z = -.78;
        const top = .28 + s * .13;
        curve(body, hide, [[.735, .619, z], [.6, .956, z * 1.5], [top, 1.07, z * 1.8], [top - .05, 1.31, z * 2]], .026, 9);
        for (const j of [0, 1]) {
            rod(body, hide, [.58 - j * .154, .966 + j * .067, z * 1.53], [.68 - j * .21, 1.21 + .058 * j, z * 1.83], .031, .011);
        }
        for (const k of [-1, 1]) {
            const leg = group(body, k * .365, -.076, z);
            rod(leg, hide, [0, 0, 0], [.242 * k, -.351, 0], .112, .053);
            const shin = group(leg, .242 * k, -.351, 0);
            rod(shin, hide, [0, 0, 0], [.293 * k, -.227, 0], .056, .035);
            ball(shin, night, .293 * k, -.227, 0, .093, .05, .059).rotation.z = .6;
            legs.push({ leg, shin, s, k });
        }
    }
    return (time, offset) => {
        const stride = time * 5.2 + offset;
        body.position.set(lead ? 2.81 : .22, .108 * Math.sin(stride) + (lead ? .128 : 0), 0);
        body.rotation.z = Math.cos(stride) * .078;
        for (const { leg, shin, s, k } of legs) {
            const cycle = stride + s * .64 - k * .54;
            leg.rotation.z = k * (.04 + .43 * Math.sin(cycle));
            shin.rotation.z = -.46 + .36 * Math.cos(cycle);
        }
    };
}

export function sleigh(world) {
    const train = group(world);
    const sled = group(train, -2.83, -.244, 0);
    const hull = new T.Shape();
    hull.moveTo(-1.16, .87);
    hull.bezierCurveTo(-.6, .91, -.53, .08, .605, .29);
    hull.bezierCurveTo(1.27, .424, 1.3, .72, 1.19, .024);
    hull.lineTo(.89, -.369);
    hull.lineTo(-.752, -.345);
    hull.closePath();
    mesh(sled, new T.ExtrudeGeometry(hull, { depth: .82, bevelEnabled: false }), scarlet, 0, 0, -.41);
    for (const z of [-.4, .4]) {
        curve(sled, gold, [[-1.1,-.567,z],[.787,-.567,z],[1.314,-.402,z],[1.379,-.176,z],[1.26,-.229,z]], .04);
        for (const x of [-.54, .61]) rod(sled, night, [x,-.17,z], [x,-.57,z], .078);
        curve(sled, gold, [[-1.15,.88,z],[-.476,.413,z],[.31,.269,z],[1.16,.484,z]], .034);
        curve(sled, night, [[.65,.719,z],[1.9,.095,z],[3.41,.42,z*.4],[4.6,.241,z*.4],[6.21,.565,z*.4]], .018);
    }
    ball(sled, hide, -.83, .61, 0, .619, .579, .423);
    box(sled, harness, -.976, 1.112, 0, .567, .427, .48).rotation.z = .36;
    ball(sled, scarlet, .18, .608, 0, .391, .474, .33);
    ball(sled, white, .29, 1.12, 0, .259, .299, .234);
    ball(sled, white, .444, .964, .052, .177, .254, .157);
    rod(sled, scarlet, [.272, 1.211, 0], [.016, 1.6, 0], .312, .046);
    ball(sled, white, -.055, 1.572, 0, .084);
    rod(sled, scarlet, [.15,.835,.26], [.69,.681,.26], .128, .077);
    batch(sled);

    const runners = [reindeer(train, false), reindeer(train, true)];
    const sparkle = silhouette(0xffda76, 3.4);
    const rand = random(888);
    const trail = Array.from({ length: 38 }, () => {
        const mote = ball(train, sparkle, 0, 0, 0, .032);
        return { mote, offset: rand(), spread: rand() - .44 };
    });
    return time => {
        const phase = (time / 43 + .324) % 1;
        const angle = phase * TAU;
        train.position.set((phase - .5) * 91, 16.68 + 1.73 * Math.cos(angle * 2.) + 1.38 * Math.sin(angle), -36 + 3 * Math.sin(angle));
        train.visible = Math.abs(train.position.x) < 39;
        train.rotation.z = -.083 * Math.sin(angle * 2) + .05 * Math.cos(angle);
        runners.forEach((run, i) => run(time, 2.56 * i));
        for (const { mote, offset, spread } of trail) {
            const t = (time * .41 + offset) % 1;
            mote.position.set(-3.71 - t * 4.44, -.62 - t * t * 1.8 + spread * t * 1.68, spread);
            mote.scale.setScalar(.046 * Math.sin(t * Math.PI));
        }
    };
}
