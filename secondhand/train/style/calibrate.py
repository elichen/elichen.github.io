"""Fit the pad baseline and scale using training writers only.

The optional second prompt joins a BRUSH line with 'dog' from the next line.
It is used only here for calibration. The network never trains on these joins.
"""
from pathlib import Path
import json

import numpy as np

FIRST = "The quick brown fox"
SECOND = "jumps over the lazy dog"
QS = np.array([2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98]) / 100


def pairs(data, held=False):
    """Yield reference lines as arrays of x, y, new-stroke flag, label."""
    by_writer = {}
    v = " " + data["vocab"].item()
    chunks = np.split(data["ink"], data["lengths"].cumsum()[:-1])
    for w, ch, skip, raw in zip(data["writer"], data["chars"], data["held"], chunks):
        if skip != held:
            continue
        text = ''.join((' ' if space else '') + v[i] for i, space in ch if i)
        if text not in (FIRST, SECOND[:-4]) and not text.startswith("dog"):
            continue
        line = raw.astype(float)
        line[:, :2] /= 100
        d = by_writer.setdefault(int(w), {})
        if text.startswith("dog"):
            d["dog"] = line[line[:, 3] < 3].copy()
        else:
            d[text] = line
    for w, d in by_writer.items():
        if FIRST in d:
            yield w, FIRST, d[FIRST]
        if "dog" in d and SECOND[:-4] in d:
            line, end = d[SECOND[:-4]], d["dog"]
            end[:, 0] += line[:, 0].max() + 1.2 - end[:, 0].min()
            end[:, 3] += 1 + line[:, 3].max()
            yield w, SECOND, np.concatenate((line, end))


def profile(line):
    step = np.ptp(line[:, 1]) / 150
    points = []
    for xy in np.split(line[:, :2], np.nonzero(line[1:, 2])[0] + 1):
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        u = np.arange(0, arc[-1] + 1e-9, step)
        points.append(np.column_stack([np.interp(u, arc, axis) for axis in xy.T]))
    x, y = np.concatenate(points).T
    x -= x.mean()
    slope = x @ y / (x @ x)
    return np.quantile(y - x * slope, QS), slope


def fit(profiles):
    q, slopes = zip(*profiles)
    med = np.array(q)[:, 6]
    z = np.array(q) - med[:, None]
    coeff = np.linalg.lstsq(z, np.column_stack([np.ones(len(q)), -med]), rcond=None)[0]
    return dict(q=QS.tolist(), w=coeff[:, 0].tolist(), v=coeff[:, 1].tolist(), slope=float(np.mean(slopes)))


if __name__ == "__main__":
    train = {FIRST: [], SECOND: []}
    with np.load("style.npz") as data:
        for _, text, line in pairs(data):
            train[text].append(profile(line))
    print({k: len(v) for k, v in train.items()})
    result = {k: fit(v) for k, v in train.items()}
    Path('prompts.json').write_text(json.dumps(result, separators=(',', ':')) + '\n')
