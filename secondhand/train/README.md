# Second Hand

Write **The quick brown fox** on the first pad. The optional line **jumps over the lazy dog**
gives the reader examples of the remaining lowercase letters. The first sample controls
overall style in both cases. The browser runs the model locally. The pad and typed text
are never sent to a server.

Serve the page from this directory with
`python3 -m http.server --directory .. --bind 127.0.0.1 8000`. The browser worker loads
the [pinned fp16 export](https://huggingface.co/elichen77/personal-site-models/tree/6a9402d9f85eef9d384e7c91d48c0ad8b41712ad/secondhand/model).
The calibration in `../model/prompts.json` and five invented samples in
`../model/hands.json` are small enough to serve with the page.

Node tests use local copies of the same model files. To test without training, run

    hf download elichen77/personal-site-models secondhand/model/style.bin secondhand/model/style.json \
      --revision 6a9402d9f85eef9d384e7c91d48c0ad8b41712ad --local-dir data/hub
    cp data/hub/secondhand/model/style.* ../model/
    node --test web/style.test.js

To try a freshly exported model locally, temporarily set `MODEL_FILES` in
`../worker.js` to `"model/"`. Publish the JSON and binary together and pin the worker
to the resulting revision before deployment.

## What changed

The original generator could learn handwriting, but its training target was to predict
the next movement. A writer was implicit in its recurrent state. At inference the page
restarted from that state for each chunk of words. It could lose letter forms even when
slant and average width looked right. It also sampled pen lifts independently of
movement. Finally, an immediate submit could use the previous hand while the pad's
debounce timer was pending. Editing now invalidates the previous hand synchronously.

The current model pairs lines by writer. In 30% of draws the target itself supplies
the reference. In 35% the reference is the first prompt when available. The other
draws use a random line from the same writer. Training targets have per-point letter
labels. A bidirectional LSTM reads the reference in both directions and learns to
predict letters and boundaries. An auxiliary writer classification loss encourages
consistent style across texts. This classifier is omitted from the browser export.

At inference the page aligns the reader's scores to the known prompt, then computes
one style vector and a code for each observed character. The three-layer LSTM writer
gets these codes and the current text context on **every** move. It chooses to draw,
lift or finish a letter. Drawing predicts a local displacement. A lift instead predicts
where to land relative to the rightmost ink and the baseline. Each head has 16
correlated bivariate Gaussian components. After a letter ends, the writer advances
exactly one character. Spaces force a lift. There is no chunk restart.

The sampler can redraw an outlying character. When the reader confidently locates
an example in the prompt, a symmetric nearest-point distance and penalties for
different stroke counts and lengths help choose a candidate. All output points are
generated. The final adjustment uses the first line's word spacing, slant and
letter width, and applies the same transformation to the magnifier's predictions.

## Data and training

[BRUSH](https://github.com/brownvc/decoupled-style-descriptors#brush-dataset)
is the non-commercial research dataset from A. Kotani, S. Tellex and J. Tompkin,
[Generating Handwriting via Decoupled Style Descriptors](https://dsd.cs.brown.edu/)
(ECCV 2020). Use a trusted copy. The upstream files are Python pickles. Keep
the original writing, intermediate arrays, test fixtures and checkpoints out of
the published site. The commands below start in `secondhand/train`.

1. Prepare normalized lines and the compact, labelled arrays using Python 3.10+
   and NumPy. The original BRUSH download is about 567 MB.

       mkdir -p data
       uvx gdown --no-cookies 1NIIXDfmpUhI6i80Dg2363PIdllY7FRVQ -O data/brush.zip
       (cd data && unzip -q brush.zip -x '*_inter' '*_resample25' '*_resample20')
       python3 prep.py
       python3 style/pack.py

   The packer keeps 25,141 training lines from 158 writers and 1,927 validation
   lines from 12 separate writers. It transfers labels by arc length and handles
   delayed pen-up strokes such as dots. The held-out IDs are in `style/pack.py`.

2. In a Colab GPU runtime put `style.npz` and the Python files in `style/` in the
   same working directory. The main run used an A100, PyTorch, bf16 autocast,
   batch size 96 and seed 321. Fit both pad calibrations on training writers only.

       python3 calibrate.py
       python3 train_style.py --steps 24000 --batch 96 --eval 1000 --log 100 --out s1

   Copy `prompts.json` into `../model/` and download `s1/step24000.pt` to
   `runs/s1/step24000.pt`. The final validation point-label accuracy was 97.97%.
   That measures the reader on true samples. It says little about generated lines.

   A separate experiment applied stronger variations to slant, spacing, letter
   proportions and pen history. The saved follow-up checkpoints did not consistently
   improve both the same-word shape check and new-phrase matching. The page uses
   the main checkpoint. The follow-up command was

       python3 train_style.py --resume s1/step24000.pt --restart --adapt --out s2 \
         --steps 4000 --batch 96 --eval 500 --log 100 --lr .00038 --writer .025 \
         --self-p .44 --seed 7802

3. Export and verify in this directory. The browser reads 2,841,818 fp16 values
   (5,683,636 bytes). The JSON records the binary's SHA-256 and tensor offsets.

       python3 style/export_style.py runs/s1/step24000.pt ../model
       python3 style/parity.py runs/s1/step24000.pt
       node --test web/style.test.js

   The maximum absolute error against PyTorch with rounded weights was 1.34e-5
   across 229 decoder steps using an invented hand.

## End-to-end evaluation

The 12 writers were withheld from training. Their prompts and development
samples were used to evaluate checkpoints and sampling choices. The following
check used 12 additional phrases absent from BRUSH, three fixed seeds and the
default neatness. The JS harness passes each tablet recording through the same
normalization and worker as the page. For the optional second pad it joins
normalized strokes of “jumps over the lazy” and “dog” from two BRUSH lines.
That row is an approximation of a second recording. There are only 12 distinct
writers despite the 432 trials per version.

| Model | Correct writer first | Correct in top three | OCR character error |
| --- | ---: | ---: | ---: |
| Original, one line | 157/432 (36.3%) | 65.3% | 17.6% |
| Current, one line | 328/432 (75.9%) | 94.9% | 4.1% |
| Current, two lines | 345/432 (79.9%) | 95.1% | 5.0% |

The separate text-blind matcher uses pen directions, jumps and lifts. It compares
each generated line to 12 normalized mean embeddings, each made from 100 other
real lines by a single writer. It got 65 of 72 real lines right (90.3%). Random
top-one accuracy is 8.3%. Style transfer varies by writer and novel capitals or
punctuation can be difficult. OCR is a second proxy, measured with Apple Vision
in accurate US English mode, language correction off, case and spaces included.
A lower error rate can reflect tidier writing. Neither measure tells us how a
particular person will judge resemblance.

To repeat the comparison, create private fixtures with `python3 style/fixtures.py
prompts-test.json`. Use `node web/benchmark.js prompts-test.json one.json one`
and `node web/benchmark.js prompts-test.json two.json two`. Optional final arguments
`part parts` partition writers across processes. For the original worker, use
`OLD_ROOT=/path/to/old/secondhand node web/benchmark.js prompts-test.json old.json old`.
The previous page is at Git revision `01538120`. Its `model/` directory also needs
the two files `hand.json` and `hand.bin` from the [original pinned export](https://huggingface.co/elichen77/personal-site-models/tree/e4f7f82c373c5c56b61d21944b77b567f8f1c18a/secondhand/model).

Use the same independent matcher for each set, for example
`python3 style/writer_test.py writer.pt one.json`. The matcher was trained for
20 epochs on the original 158 training writers before the new generator was
trained. To fit a fresh matcher on a GPU, use `python3 style/writer_test.py writer.pt
--fit` with `data/brush_norm.pkl` present. GPU and library differences can affect
the results of retraining.

The older six-sentence, five-feature check still works with
`python3 export_evalset.py`, `node web/eval_page.js evalset.json out.json` and
`python3 eval_page.py out.json`. It pools lines before ranking. The new model
put 7 of 12 writers first and achieved 92% pairwise accuracy in that protocol.
The older page put 4 of 12 first and achieved 86% pairwise accuracy. Those numbers
are not directly comparable to per-line matching above.

---

# Historical Graves baseline

The notes below describe the original pipeline. `engine.js` and `web/parity.js`
are retained for checking that model. References to chunked writing below refer
to the old worker at revision `01538120`.

## Pipeline (run from this folder)
1. `python3 prep.py` → `data/brush_norm.pkl`. Baseline and x-height come from BRUSH's
   per-point character labels. Coordinates are in x-heights, and each stroke is resampled
   every 0.2 x-heights. 27,173 samples, ~17 points per character.
2. Train. The old run was h1: 20k steps, 2 h on Nitro's RTX 5050.

       python3 train.py --out runs/h1 --batch 64 --maxlen 900 --nparts 0.15,0.5,0.35 \
         --steps 20000 --eval_every 1000 --graph 1

   - 3×400 LSTM, 10-component attention window, 20-component MDN, 3.79M params.
   - Each training sequence puts 1–3 lines by one writer on a shared baseline, so carrying
     on in someone's hand is exactly what it practises. That's what priming relies on.
   - The same shear/scale augmentation is applied to the whole sequence.
   - 12 writers are held out: 17 20 23 27 43 53 61 90 151 155 156 159.
   - Final val NLL is −2.91 (xy) and 0.120 (pen).
3. `python3 sample.py runs/h1/latest.pt --bias 1.0` → primed samples for held-out writers.
4. `python3 eval_style.py runs/h1/latest.pt --n 6 --seeds 3 --bias 1.0`. Final results:
   - Pairwise "closer to the right writer than another": 80% primed, 55% unprimed
     (chance 50%).
   - Top-1 of 12: 33% primed vs 17% unprimed. Top-3: 58% vs 25%.
   - Correlation of generated vs real across writers: slant 0.80, width/letter 0.82,
     strokes/letter 0.47, ascender 0.28, descender 0.13.
   - Caveat: each feature set is z-scored on its own, so a shift shared by every generated
     line is invisible, and the test sentences are under 20 characters. Both hid the drift
     described under "Writing in chunks".
5. `python3 export.py runs/h1/latest.pt export --golden`, then `node web/parity.js export`:
   max |Δ| about 4e-4 against torch, ~2.4 ms/step in Node and ~3 ms in a browser worker.
6. Borrowed hands: `python3 gen_hands.py runs/h1/latest.pt` writes a contact sheet.
   Then `--pick 2,10,13,24,7` writes `../model/hands.json`, trimming stray trailing dots.
7. `calib.py` → `calib.json` (copied to `../model/calib.json`). It estimates baseline,
   x-height and tilt from a visitor's prompt line using ink-height quantiles. Writer-CV
   error: x-height 12.6%, baseline 0.08 x-height.

## Writing in chunks
Primed on one line, the network keeps the hand for about a dozen characters and then drifts
toward a generic narrow, crowded hand as more of its context is its own ink (exposure bias).
On ~45-character lines by held-out writers, the advance per character fell from 0.89× of
the prime's over characters 0–12 to about 0.7× after that, and word gaps shrank to 0.78×.
Training writers drifted the same way. A two-line prime didn't help, and neither did any
neatness setting.

So `worker.js` writes each line in chunks of up to 13 characters (whole words). Each chunk is
freshly primed from the cached prime state, and it goes where the prime would put it if the
ink so far were the prime: shift = (rightmost ink so far) − (prime's rightmost ink right of
its last point). The network's own jump sets the gap. Two fixes come with it:
- `sampleJump` (`engine.js`): the prime ends with a lift that the network only learns from
  its next input. About 1 chunk in 5 began with a tiny in-stroke step and overlapped the
  previous chunk, so the first move is redrawn until it is longer than 2.5 units.
- A chunk whose ink is more than 7 x-heights tall or 3 x-heights wide per character is
  redrawn, up to 4 tries. Runaway strokes went from 8 of 252 test lines to 0.

Same eval set as eval_style.py, run through the page's worker
(`python3 export_evalset.py` on the data machine, then
`node web/eval_page.js evalset.json out.json` and `python3 eval_page.py out.json`):

|                               | whole lines | chunks |
|-------------------------------|------------:|-------:|
| pairwise, primed              |        77% |    86% |
| top-3 of 12                   |        42% |    75% |
| pairwise, swapped primes      |        82% |    89% |
| r slant / width               | 0.81 / 0.82 | 0.89 / 0.88 |
| r strokes per letter          |       0.45 |   0.29 |
| r ascender / descender        | 0.07 / 0.16 | 0.63 / 0.47 |

Measured against the writers' own lines of the same lowercase text, letter width went from
0.83× to 0.91× and word gaps from 0.62× to 0.82×.

## Notes
- `--graph 1` captures the whole training step (forward, backward, Adam) as one CUDA
  graph, which needs a fixed T (`--fixT 1`, the default) and fixed text padding
  (`--upad 72`). It runs at 0.37 s/step vs 1.11 s eager on Nitro.
- `Wx.unbind(1)` instead of `Wx[:, t]`. Per-step slicing allocated a full-size gradient
  every timestep, so backward was 15× slower.
- Mac MPS stalled in background runs: variable T fragmented the MPS cache up to 21 GB and
  the Mac swapped.
- Sampling: the move and the pen-lift flag are drawn independently, which sometimes gave
  a long jump with the pen down. Strokes are resampled at one unit per step, so any move
  longer than 2.5 units is treated as a lift (`engine.js`, `sample.py`).
