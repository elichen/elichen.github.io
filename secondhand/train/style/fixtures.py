"""Local BRUSH prompts for web/benchmark.js. Never ship this output with the site."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from calibrate import FIRST, SECOND, pairs
from pack import HELD

TEXTS = [
    "morning coffee", "have a good trip", "tell me a story", "we could go for a walk",
    "on my way home", "the sky turned pink", "a very quiet room", "come back soon",
    "Please bring a pen.", "See you next week!", "Meet me at 5.", "You made my day.",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = pickle.loads(Path("data/brush_norm.pkl").read_bytes())["samples"]
    assert not set(TEXTS).intersection(s["text"] for s in samples)
    refs = {s["w"]: s for s in samples if s["text"] == FIRST}
    with np.load("style.npz") as data:
        extra = {w: seq for w, text, seq in pairs(data, held=True) if text == SECOND}
    references = []
    for w in HELD:
        path = Path("data/BRUSH") / str(w) / str(refs[w]["f"])
        text, raw, _ = pickle.loads(path.read_bytes())
        assert text == FIRST
        first = np.split(raw[:, :2], 1 + np.flatnonzero(raw[:-1, 2] > .5))
        # BRUSH splits the pangram across three lines. The optional second
        # pad uses two joined segments, not a raw capture of the full line.
        line = extra[w]
        second = np.split(line[:, :2] * 28, 1 + np.flatnonzero(line[1:, 2]))
        references.append(dict(writer=w, first=[s.tolist() for s in first],
                               second=[s.tolist() for s in second]))
    args.output.write_text(json.dumps(dict(first=FIRST, second=SECOND, references=references,
                                          texts=TEXTS, seeds=[991478, 991479, 991480])))


if __name__ == "__main__":
    main()
