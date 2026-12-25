#!/usr/bin/env bash
# Run from anywhere. Only the training script goes to a new Colab runtime.
# Artifacts stay separate from the published models until evaluated.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/runs}"
session="growing-swarm-$$"
mkdir -p "$out"/{base,refined}
colab new -s "$session" --gpu "${GPU:-T4}"
trap 'colab stop -s "$session"' EXIT
colab upload -s "$session" "$here/train.py" /content/train.py

train_rule() {
    local stage="$1" shape="$2"
    shift 2
    local source="/content/$stage/$shape" dest="$out/$stage/$shape"
    printf '%%run /content/train.py --shape %s --out /content/%s %s\n' "$shape" "$stage" "$*" |
        colab exec -s "$session" --timeout 300 | tee "$dest.txt"
    for ext in pt bin log json; do
        colab download -s "$session" "$source.$ext" "$dest.$ext"
    done
    python3 - "$dest" <<'PY'
import json, os, sys
stem = sys.argv[1]
run = json.load(open(stem+'.json'))
assert os.path.getsize(stem+'.bin') == 41536, 'Incomplete model'
assert run['steps'] == (2100 if run['refine'] else 4600 if run['shape']=='sphere' else 4400)
PY
}

train_rule base sphere
for name in torus cube heart; do
    train_rule base "$name" --warm 0 --load /content/base/sphere.pt --iters 4400 --lr .000425
done
for name in sphere cube heart torus; do
    train_rule refined "$name" --warm 0 --load "/content/base/$name.pt" --steps 40 --iters 2100 --lr .00014 --refine
done
