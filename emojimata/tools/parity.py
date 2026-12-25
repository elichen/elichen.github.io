"""Compare all 16 channels of the JS cell against PyTorch on identical inputs."""

import json
import subprocess
import sys
from pathlib import Path

import torch
from torch.nn.utils import vector_to_parameters

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from train import SHAPES, C, Cells, update

# Send each reference frame through one cell generation in JS. Teacher forcing
# separates arithmetic errors from stochastic divergence of later trajectories.
NODE = """
import { readFileSync } from 'node:fs';
import { Rule, Cells } from './cells.js';
const {name, frames} = JSON.parse(readFileSync(0, 'utf8'));
const data = new Uint8Array(readFileSync('model/'+name+'.bin'));
const sim = new Cells(frames[0].p.length, new Rule(data.buffer));
const generations = frames.map(({p, state, fire}) => {
    sim.state.set(state);
    let i=0;
    sim.step(p.map(xyz=>({p:xyz})), () => fire[i++] ? .25 : .75);
    return Array.from(sim.state);
});
console.log(JSON.stringify(generations));
"""


@torch.no_grad()
def check(name):
    model = Cells()
    data = bytearray((ROOT / "model" / (name + ".bin")).read_bytes())
    vector_to_parameters(torch.frombuffer(data, dtype=torch.float32), model.parameters())
    n = 77
    p = torch.rand((1, n, 3)) * 4.5
    p[0, -5:, 0] += 10  # an unseeded disconnected component
    s = torch.zeros(1, n, C)
    s[0, 0, 3:] = 1
    frames, reference = [], []
    for step in range(20):
        if step == 10:
            s[0, :14] = 0
        fire = torch.rand(1, n) < 0.5
        frames.append({"p": p[0].tolist(), "state": s.flatten().tolist(), "fire": fire[0].tolist()})
        s, *_ = update(model, p, s, fire)
        assert not s[0, -5:].any()
        reference.append(s.flatten().clone())
        p = p + 0.06 * s[..., :3]
    run = subprocess.run(
        ["node", "--input-type=module", "-e", NODE],
        cwd=ROOT,
        input=json.dumps({"name": name, "frames": frames}),
        text=True,
        capture_output=True,
        check=False,
    )
    if run.returncode:
        raise RuntimeError(run.stderr)
    values = torch.tensor(json.loads(run.stdout))
    predicted = torch.stack(reference)
    error = (values - predicted).abs().max()
    print(f"{name:>7}   {values.numel()} outputs   max error {error:.3g}")
    torch.testing.assert_close(values, predicted, atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(371)
    for shape in SHAPES:
        check(shape)
