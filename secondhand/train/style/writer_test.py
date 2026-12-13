"""Independent check of generated handwriting. Not part of the generator.

The matcher sees only directions, pen lifts and jumps. Its classifier trains
on the original 158 training writers. At evaluation we discard that classifier
and match unseen writers by cosine similarity to real writing samples.
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pack import HELD, PROMPT

COMMON = ["jumping frogs can level", "jumps over the lazy", "love my big sphinx",
          "microscope dusky", "smart squid who asks", "with five dozen liquor"]


def features(lines):
    batch = np.zeros((len(lines), 704, 5), np.float32)
    for i, line in enumerate(lines):
        xy = np.asarray(line["pts"], np.float32)
        pen = np.asarray(line["pen"] if "pen" in line else np.r_[1, line["lift"][:-1]], np.float32)
        delta = np.diff(xy, axis=0, prepend=xy[:1])
        direction = delta / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-6)
        jump = np.arcsinh(delta * .8) * pen[:, None]
        x = np.c_[direction * (1 - pen[:, None]), pen, jump]
        batch[i, 32:32 + min(len(x), 640)] = x[:640]
    return torch.from_numpy(batch)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(c, c, 3, padding=1, bias=False), nn.BatchNorm1d(c), nn.SiLU(),
            nn.Conv1d(c, c, 3, padding=1, bias=False), nn.BatchNorm1d(c))

    def forward(self, x):
        return F.silu(x + self.conv(x))


def down(c, d):
    return nn.Sequential(nn.Conv1d(c, d, 5, 2, padding=2, bias=False),
                         nn.BatchNorm1d(d), nn.SiLU(), Block(d))


class Matcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            down(5, 32), down(32, 64), down(64, 96), down(96, 128), down(128, 160),
            nn.Conv1d(160, 192, 1, bias=False), nn.BatchNorm1d(192))
        self.embed = nn.Sequential(nn.Linear(384, 128, bias=False), nn.BatchNorm1d(128))
        self.head = nn.Linear(128, 158, bias=False)

    def forward(self, x):
        h = self.layers(x.transpose(1, 2))
        v = self.embed(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1))
        if self.training:
            return self.head(F.dropout(v, p=.15))
        return F.normalize(v)


def fit(model, lines, path):
    if path.exists():
        raise FileExistsError(path)
    device = "cuda"
    train = [s for s in lines if s["w"] not in HELD]
    writers = sorted({s["w"] for s in train})
    x = features(train).to(device)
    y = torch.tensor([writers.index(s["w"]) for s in train], device=device)
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=.0025)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=.003, epochs=20, steps_per_epoch=len(x) // 128, pct_start=.1)
    for epoch in range(20):
        for idx in torch.randperm(len(x), device=device).split(128):
            if len(idx) < 128:
                continue
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[idx]), y[idx], label_smoothing=.025)
            loss.backward()
            opt.step()
            schedule.step()
        print(epoch + 1, loss.item(), flush=True)
    torch.save(model.state_dict(), path)


@torch.no_grad()
def evaluate(model, lines, files):
    def embed(rows):
        return torch.cat([model(x) for x in features(rows).split(128)])

    def report(label, rows, ids):
        similarity = embed(rows) @ bank.T
        targets = torch.tensor([HELD.index(w) for w in ids])
        rank = (similarity.argsort(descending=True) == targets[:, None]).int().argmax(1)
        correct = int((rank == 0).sum())
        print(label, f"{correct}/{len(rows)} = {correct/len(rows):.1%} first,",
              f"{(rank < 3).float().mean():.1%} top three")
        print("correct per writer", [int(((targets == i) & (rank == 0)).sum())
                                    for i in range(len(HELD))])

    model.eval()
    # No input line, target, or component of the extra prompt in the gallery.
    by_writer = {w: sorted([s for s in lines if s["w"] == w], key=lambda s: s["f"]) for w in HELD}
    gallery = [[s for s in group if s["text"] not in [PROMPT, *COMMON]
                and not s["text"].startswith("dog")][:100] for group in by_writer.values()]
    assert all(len(group) == 100 for group in gallery)
    bank = F.normalize(embed(sum(gallery, [])).view(len(HELD), 100, -1).mean(1))
    real = [next(s for s in group if s["text"] == text)
            for group in by_writer.values() for text in COMMON]
    report("Real handwriting", real, [s["w"] for s in real])
    queries, ids, keys = [], [], set()
    for path in files:
        for row in json.loads(path.read_text()):
            key = row["writer"], row["seed"]
            assert key not in keys, f"Duplicate run {key}"
            keys.add(key)
            for sample in row["lines"]:
                queries.append(sample)
                ids.append(row["writer"])
    assert set(ids) == set(HELD) and len({ids.count(i) for i in HELD}) == 1
    assert not {q["text"] for q in queries}.intersection(s["text"] for g in gallery for s in g)
    report("Generated", queries, ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("results", type=Path, nargs="*")
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(200)
    torch.set_num_threads(3)
    net = Matcher()
    samples = pickle.loads(Path("data/brush_norm.pkl").read_bytes())["samples"]
    if args.fit:
        fit(net, samples, args.weights)
    elif args.results:
        net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        evaluate(net, samples, args.results)
    else:
        parser.error("Pass output files from benchmark.js, or --fit on a GPU runtime.")
