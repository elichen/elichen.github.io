#!/usr/bin/env bash
# Run from anywhere. Only the trainer and target generator go to a new Colab runtime.
# Artifacts stay separate from the published models until evaluated.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$here/runs}"
session="growing-swarm-$$"
mkdir -p "$out"/{base,lit,refined}
colab new -s "$session" --gpu "${GPU:-T4}"
trap 'colab stop -s "$session"' EXIT
colab upload -s "$session" "$here/train.py" /content/train.py
colab upload -s "$session" "$here/emoji_target.py" /content/emoji_target.py

train_rule() {
    local stage="$1" shape="$2" steps="$3"
    shift 3
    local source="/content/$stage/$shape" dest="$out/$stage/$shape"
    printf '%%run /content/train.py --shape %s --out /content/%s --iters %s %s\n' "$shape" "$stage" "$steps" "$*" |
        colab exec -s "$session" --timeout 300 | tee "$dest.txt"
    for ext in pt bin log json; do
        colab download -s "$session" "$source.$ext" "$dest.$ext"
    done
    python3 - "$dest" "$steps" <<'PY'
import json, os, sys
stem = sys.argv[1]
run = json.load(open(stem+'.json'))
assert os.path.getsize(stem+'.bin') == 41536, 'Incomplete model'
assert run['steps'] == int(sys.argv[2]), 'Training stopped before the last iteration'
PY
}

train_rule base sphere 4600
for name in torus cube heart; do
    train_rule base "$name" 4400 --warm 0 --load /content/base/sphere.pt --lr .000425
done
for name in sphere cube heart torus; do
    train_rule refined "$name" 2100 --warm 0 --load "/content/base/$name.pt" --steps 40 --lr .00014 --refine
done

# Fit the shell, learn the light colors, then sharpen the expression.
train_rule base poop 5100 --warm 0 --load /content/base/sphere.pt --lr .00043
train_rule lit poop 4700 --warm 0 --load /content/base/poop.pt --steps 40 --lr .000225 --refine
train_rule refined poop 3950 --warm 0 --load /content/lit/poop.pt --steps 40 --lr .000125 --refine --expression
