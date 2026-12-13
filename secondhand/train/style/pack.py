"""Pack the original BRUSH split with a character index at every resampled point."""
import argparse
from pathlib import Path
import pickle

import numpy as np

PROMPT = 'The quick brown fox'
HELD = [17, 20, 23, 27, 43, 53, 61, 90, 151, 155, 156, 159]


def point_labels(s, data):
    text, points, onehot = pickle.loads((data / 'BRUSH' / str(s['w']) / str(s['f'])).read_bytes())
    assert text == s['text']
    label = onehot.argmax(axis=1)
    stops = np.nonzero(points[:, 2] > .5)[0] + 1
    if not len(stops) or stops[-1] < len(points):
        stops = np.r_[stops, len(points)]
    counts = np.diff(np.r_[-1, np.where(s['lift'])[0]])
    result = []
    for lo, hi, count in zip(np.r_[0, stops[:-1]], stops, counts, strict=True):
        letters = label[lo:hi]
        if letters.min() == letters.max():
            result.extend([letters[0]] * count)
        else:
            # Same arc lengths as prep.resample, with the closest original point's label.
            xy = points[lo:hi, :2].astype(float)
            arc = np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
            idx = np.searchsorted((arc[1:] + arc[:-1]) / 2, np.linspace(0, arc[-1], count))
            result.extend(letters[idx])
    return np.asarray(result)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data'))
    ap.add_argument('--out', default='style.npz')
    args = ap.parse_args()
    d = pickle.loads((args.data / 'brush_norm.pkl').read_bytes())
    samples = d['samples']
    vocab = ''.join(sorted(set(''.join(s['text'] for s in samples))))
    tokens = {c: i + 1 for i, c in enumerate(vocab)}
    assert d['spacing'] == .2
    lines, pts, counts, writers, mask, prompts = [], [], [], [], [], []
    for s in sorted(samples, key=lambda x: (x['w'], x['f'])):
        text = s['text']
        if len(s['pts']) > 640 or len(text) > 24:
            continue
        lab = point_labels(s, args.data)
        pos = np.array([i for i, c in enumerate(text) if c != ' '])
        # A handful of labels skip a letter. Backtracking can be a late dot or cross.
        if not np.array_equal(np.unique(lab), pos):
            continue
        ink = s['pts']
        pen = np.r_[1, s['lift'][:-1]]
        if (np.diff(lab) < 0).any():
            if np.any((np.diff(lab) < 0) & (pen[1:] == 0)):
                continue
            ix = np.argsort(lab, kind='stable')
            ink, pen, lab = ink[ix], pen[ix], lab[ix]
            pen[1:] |= ix[1:] != ix[:-1] + 1
        # Store positions in hundredths of an x-height, in a compact integer array.
        pts.append(np.c_[np.rint(ink * 100), pen, np.searchsorted(pos, lab)].astype(np.int16))
        counts.append(len(ink))
        lines.append([(tokens[text[i]], int(i > 0 and text[i-1] == ' ')) for i in pos] +
                     [(0, 0)] * (24 - len(pos)))
        writers.append(s['w'])
        mask.append(s['w'] in HELD)
        prompts.append(text == PROMPT)
    print('lines', len(lines), 'points', sum(counts), 'prompt', sum(prompts), 'held', sum(mask),
          'held primes', np.asarray(writers)[np.logical_and(prompts, mask)])
    np.savez_compressed(args.out, ink=np.concatenate(pts), lengths=counts,
                        chars=np.array(lines, np.uint8), writer=writers, held=mask,
                        is_prompt=prompts, vocab=vocab)


if __name__ == '__main__':
    main()
