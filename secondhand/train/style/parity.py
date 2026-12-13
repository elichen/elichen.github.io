"""Compare the exported JS reader and recurrent pen with the PyTorch checkpoint.

Usage from train/: python3 style/parity.py runs/s1/step24000.pt
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import StylePen

ROOT = Path(__file__).resolve().parents[2]
TRACE = """
const fs = require("node:fs");
const {HandModel, mulberry32} = require("./style.js");
const m = new HandModel(require("./model/style.json"), fs.readFileSync("./model/style.bin").buffer);
const prompt = "The quick brown fox", text = "Dear future me";
const line = require("./model/hands.json")[0];
const w = m.encode(line, prompt), cond = m.conditions(text, w);
const s = m.newState(), rng = mulberry32(1000);
const step = m.step.bind(m), trace = [];
m.step = (state, context) => {
  const features = Array.from(state.features);
  const y = step(state, context);
  trace.push([cond.findIndex(c => c.vec === context), features, Array.from(y)]);
  return y;
};
for (const letter of cond) while (m.move(s, letter, 1, rng)) {}
console.log(JSON.stringify({
  line, prompt, text, labels: [...w.labels], style: [...w.style], cond: cond.map(c => [...c.vec]), trace
}));
"""


def compare(name, a, b):
    actual = torch.tensor(b)
    torch.testing.assert_close(a, actual, atol=1.e-4, rtol=1.e-5)
    print(name, "max absolute difference", float((a - actual).abs().max()))


@torch.no_grad()
def verify(path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    m = StylePen(**ck["params"])
    m.load_state_dict(ck["model"])
    m.eval()
    # The exporter adds LSTM biases before rounding to fp16.
    sd = m.state_dict()
    for key, t in sd.items():
        if "bias_ih" in key:
            b = sd[key.replace("_ih", "_hh")]
            t.add_(b)
            b.zero_()
        t.copy_(t.half())

    d = json.loads(subprocess.check_output(["node", "-e", TRACE], cwd=ROOT))
    vocab = ck["params"]["vocab"]

    def tokens(text):
        return torch.tensor([[(vocab.index(c) + 1, int(i > 0 and text[i - 1] == " "))
                              for i, c in enumerate(text) if c != " "]])

    src = tokens(d["prompt"])
    src = F.pad(src, (0, 0, 0, 24 - src.size(1)))
    dst = tokens(d["text"])
    line = d["line"]
    ink = np.c_[line["pts"], np.r_[1, line["lift"][:-1]], d["labels"]]
    ref = torch.tensor(ink, dtype=torch.float32)[None]
    mask = torch.arange(ref.size(1) + 32)[None] < ref.size(1)
    style, letters, _ = m.encode(F.pad(ref, (0, 0, 0, 32)), src, mask)
    compare("reference", style[0], d["style"])
    cond = m.condition(src, dst, style, letters)
    compare("letter conditions", cond[0], d["cond"])
    ids, features, expected = zip(*d["trace"])
    inputs = torch.cat([torch.tensor(features)[None], cond[:, torch.tensor(ids)]], -1)
    hidden, _ = m.pen(inputs)
    compare(f"{len(ids)} decoder steps", m.out(hidden)[0], expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    verify(parser.parse_args().checkpoint)
