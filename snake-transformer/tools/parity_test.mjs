import fs from 'node:fs';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { SnakeTransformerAgent } = require('../transformer-agent.js');

async function verify(binPath, fixturePath, tolLogit, tolAttn, label) {
    const raw = fs.readFileSync(binPath);
    const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
    const agent = new SnakeTransformerAgent();
    await agent.loadFromBuffer(ab, { preferWebGPU: false });

    const fixture = JSON.parse(fs.readFileSync(fixturePath, 'utf8'));
    let maxLogitErr = 0;
    let maxAttnErr = 0;
    let argmaxMatches = 0;
    const times = [];

    for (const c of fixture.cases) {
        const snake = c.snake.map(([r, col]) => ({ x: col, y: r }));
        const food = c.food[0] >= 0 ? { x: c.food[1], y: c.food[0] } : null;

        // Verify encodeBoard matches Python compact board (v1 board_u8 or v2 board_i16) + head_idx + length + stall_frac
        const enc = agent.encodeBoard(snake, c.direction, food, c.steps_since_food || 0);
        if (enc.headIdx !== c.head_idx || enc.length !== c.length) {
            throw new Error(`${label} case ${c.case_id}: headIdx/length mismatch`);
        }
        const refBoard = c.board_i16 || c.board_u8;
        for (let i = 0; i < enc.board.length; i++) {
            if (enc.board[i] !== refBoard[i]) {
                throw new Error(`${label} case ${c.case_id}: board mismatch at ${i} (got ${enc.board[i]}, ref ${refBoard[i]})`);
            }
        }
        if (c.stall_frac !== undefined && Math.abs(enc.stallFrac - c.stall_frac) > 1e-6) {
            throw new Error(`${label} case ${c.case_id}: stallFrac mismatch (${enc.stallFrac} vs ${c.stall_frac})`);
        }

        const t0 = performance.now();
        const out = agent.forwardJS(enc.board, enc.headIdx, enc.length, enc.headIdx, enc.stallFrac);
        times.push(performance.now() - t0);

        for (let a = 0; a < 3; a++) {
            const err = Math.abs(out.logits[a] - c.logits[a]);
            if (err > maxLogitErr) maxLogitErr = err;
        }
        if (out.action === c.argmax) argmaxMatches++;

        const lastLayer = out.queryAttn[out.queryAttn.length - 1];
        for (let h = 0; h < lastLayer.length; h++) {
            for (let j = 0; j < 400; j++) {
                const err = Math.abs(lastLayer[h][j] - c.last_layer_head_attn[h][j]);
                if (err > maxAttnErr) maxAttnErr = err;
            }
        }
    }

    // Warm latency benchmark (10 moves)
    const c0 = fixture.cases[0];
    const b0 = c0.board_i16 ? Int16Array.from(c0.board_i16) : Uint8Array.from(c0.board_u8);
    const sf0 = c0.stall_frac || 0.0;
    const warm = [];
    for (let k = 0; k < 10; k++) {
        const t0 = performance.now();
        agent.forwardJS(b0, c0.head_idx, c0.length, c0.head_idx, sf0);
        warm.push(performance.now() - t0);
    }
    warm.sort((a, b) => a - b);
    const p50 = warm[Math.floor(warm.length * 0.5)];
    const p95 = warm[Math.min(warm.length - 1, Math.floor(warm.length * 0.95))];

    console.log(
        `[${label}] cases=${fixture.cases.length} argmax=${argmaxMatches}/${fixture.cases.length} ` +
        `maxLogitErr=${maxLogitErr.toExponential(2)} maxAttnErr=${maxAttnErr.toExponential(2)} ` +
        `JS_CPU_p50=${p50.toFixed(1)}ms p95=${p95.toFixed(1)}ms`
    );
    if (maxLogitErr > tolLogit) throw new Error(`${label}: logit err ${maxLogitErr} > ${tolLogit}`);
    if (maxAttnErr > tolAttn) throw new Error(`${label}: attn err ${maxAttnErr} > ${tolAttn}`);
}

await verify('/tmp/tx_test_fp32.bin', '/tmp/tx_parity_fp32.json', 1e-5, 2e-5, 'FP32');
await verify('/tmp/tx_test_fp16.bin', '/tmp/tx_parity_fp16.json', 5e-3, 5e-3, 'FP16');
console.log('ALL PYTHON <-> JS PARITY CHECKS PASSED!');
