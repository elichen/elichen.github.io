#!/bin/bash
# [CORD_DATA=<dir with cord.npz, and what --init needs>] colab.sh <session> <run> <iterations> <train.py arguments>: train on Colab (default: high-memory T4, 8 CPU cores for the bodies).
# FINE_FROM=<iteration>: from there on with the page's physics steps (0.2 ms), before it with steps twice as long, which are twice as fast.
# Checkpoints are copied to ~/play/fly/runs/<run> every minute. Colab takes machines away, often within half an hour, so this goes on
# from the last checkpoint on a new machine until all iterations are done. The training runs inside the notebook kernel: an idle kernel loses the machine sooner.
s=$1; run=$2; iters=$3; shift 3
cd "$(dirname "$0")/../.." && out=~/play/fly/runs/$run && mkdir -p "$out" && tgz=$(mktemp -d)/fly.tgz
COPYFILE_DISABLE=1 tar czf "$tgz" body/fly.xml body/meshes policy/walk.bin policy/walk.json training/cord/*.py training/cord/*.json -C "${CORD_DATA:-$HOME/play/fly/cord}" .
at() { [ -s "$out/last.pt" ] && ~/play/fly/.venv/bin/python -c "import torch,sys;print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['it'])" "$out/last.pt" 2>/dev/null || echo 0; }
get() { timeout 50 colab download -s "$s" "/content/runs/$run/$1" "$out/$1.new" >/dev/null 2>&1 && [ -s "$out/$1.new" ] && mv "$out/$1.new" "$out/$1"; }
fails=0
while [ "$(at)" -lt "$iters" ] && [ $fails -lt 40 ]; do
  it=$(at); echo "ROUND $run from iteration $it $(date +%H:%M)"
  timeout 30 colab sessions 2>/dev/null | grep -q "^\[$s\]" || timeout 170 colab new -s "$s" --gpu ${GPU:-T4 --high-mem} >/dev/null 2>&1
  if ! timeout 60 colab install -s "$s" mujoco==3.3.7 > "$out/install.txt" 2>&1; then echo "no machine: $(tail -1 "$out/install.txt" | cut -c1-150)"; fails=$((fails+1)); sleep 60; continue; fi
  timeout 90 colab upload -s "$s" "$tgz" /content/fly.tgz >/dev/null 2>&1
  load=""; [ "$it" -gt 0 ] && timeout 60 colab upload -s "$s" "$out/last.pt" /content/load.pt >/dev/null 2>&1 && load="--load /content/load.pt"
  steps=${PHYS_STEPS:-5}; stop=""; [ -n "$FINE_FROM" ] && { [ "$it" -lt "$FINE_FROM" ] && stop="--stop $FINE_FROM" || steps=10; }
  # does the kernel answer? sometimes a call hangs without reaching it
  if ! echo 'print("awake")' | timeout 40 colab exec -s "$s" 2>/dev/null | grep -q awake; then echo "kernel does not answer"; timeout 40 colab restart-kernel -s "$s" >/dev/null 2>&1; fails=$((fails+1)); continue; fi
  ( while sleep 60; do get last.pt; get best.pt; done ) & copier=$!
  cat > "$tgz.py" <<P
import os, subprocess
os.system('mkdir -p /content/fly && tar xzf /content/fly.tgz -C /content/fly')
p = subprocess.Popen('python -u -W ignore train.py --data /content/fly/cord.npz --out /content/runs/$run --iters $iters $stop $load $*'.split(), cwd='/content/fly/training/cord', stdin=subprocess.DEVNULL,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, 'PHYS_STEPS': '$steps', 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})
for l in p.stdout:
    print(l, end='', flush=True)
print('ENDED', p.wait())
P
  # a launch sometimes loses its connection and hangs: if training has not started after 150 s, end the call and try again
  before=$(date +%s); : > "$out/round.txt"
  ( sleep 150; grep -q fitted "$out/round.txt" || { echo "launch hung"; pkill -f "colab exec -s $s --timeout 600"; } ) & dog=$!
  colab exec -s "$s" --timeout 600 -f "$tgz.py" 2>&1 | grep --line-buffered -v '^[╭│╰]' | tee "$out/round.txt"
  kill $dog 2>/dev/null
  get last.pt; get best.pt
  kill $copier 2>/dev/null; fails=$((fails+1)); [ $(( $(date +%s) - before )) -gt 600 ] && fails=0     # it did train
done
timeout 30 colab stop -s "$s" >/dev/null 2>&1
echo "DONE $run at iteration $(at)"
