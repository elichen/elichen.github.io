"""Package, verify (policy_check.mjs), and browser-exact-score all shipped super-human snapshots."""
import json
import os
import shutil
import subprocess
import time

import torch

from eval_browser import evaluate_browser
from eval_exported import load_exported_model

ROOT = "/Users/elichen/code/elichen.github.io/atari"
RUNS = os.path.join(ROOT, "training/runs")
OUT = os.path.join(RUNS, "shipped")
POLICY_CHECK = os.path.join(ROOT, "tools/policy_check.mjs")

# Frozen 100-game browser-exact (seed=9000) final acceptance measurements
FINAL_100G = {
    "space_invaders": {"step": 10000000, "score": 2567.5, "ci95": 126.1, "lo95": 2441.4, "median": 2380.0, "max": 3805.0, "games": 100},
    "ms_pacman": {"step": 10266657, "score": 7405.2, "ci95": 229.7, "lo95": 7175.5, "median": 7860.0, "max": 7890.0, "games": 100},
    "qbert": {"step": 8615284, "score": 16817.2, "ci95": 371.7, "lo95": 16445.5, "median": 17150.0, "max": 24975.0, "games": 100},
    "kung_fu_master": {"step": 6000000, "score": 44152.0, "ci95": 2362.1, "lo95": 41789.9, "median": 43100.0, "max": 61800.0, "games": 100},
}

GAMES = [
    {
        "id": "space_invaders",
        "title": "Space Invaders",
        "human": 1668.7,
        "random": 148.0,
        "bbf100k": {"score": 841.95, "paperMean": 944, "paperMin": 435, "paperMax": 1497},
        "snapshots": [
            (250000, f"{RUNS}/space_invaders_z70/export/250000"),
            (500000, f"{RUNS}/space_invaders_z70/export/500000"),
            (1000000, f"{RUNS}/space_invaders_z70/export/01000000"),
            (2000000, f"{RUNS}/space_invaders_z70/export/02000000"),
            (4000000, f"{RUNS}/space_invaders_z70/export/04000000"),
            (6000000, f"{RUNS}/space_invaders_z70/export/06000000"),
            (8000000, f"{RUNS}/space_invaders_z70_s2/export/08000000"),
            (9000000, f"{RUNS}/space_invaders_z70_s2/export/09000000"),
            (10000000, f"{RUNS}/space_invaders_z70_s2/export_f16/10000000"),
        ],
    },
    {
        "id": "ms_pacman",
        "title": "Ms. Pac-Man",
        "human": 6951.6,
        "random": 307.3,
        "bbf100k": {"score": 2000, "score400k": 2527, "paperMean": 2218, "paperMin": 1640, "paperMax": 4829},
        "snapshots": [
            (1000000, f"{RUNS}/ms_pacman_v3b/export/01000000"),
            (2000000, f"{RUNS}/ms_pacman_v3b/export/02000000"),
            (3000000, f"{RUNS}/ms_pacman_v3b/export/03000000"),
            (4000000, f"{RUNS}/ms_pacman_v3b/export/04000000"),
            (5000000, f"{RUNS}/ms_pacman_v3b/export/05000000"),
            (6000000, f"{RUNS}/ms_pacman_v3b/export/06000000"),
            (7000000, f"{RUNS}/ms_pacman_v3b_s2/export/07000000"),
            (8647420, f"{RUNS}/ms_pacman_rollout_v1/round_02_topK"),
            (10266657, f"{RUNS}/ms_pacman_rollout_v2/round_02_topK"),
        ],
    },
    {
        "id": "qbert",
        "title": "Q*bert",
        "human": 13455.0,
        "random": 163.9,
        "bbf100k": {"score": 4710.75, "paperMean": 3245, "paperMin": 451, "paperMax": 4719},
        "snapshots": [
            (250000, f"{RUNS}/qbert_z140/export/250000"),
            (500000, f"{RUNS}/qbert_z140/export/500000"),
            (1000000, f"{RUNS}/qbert_z140/export/01000000"),
            (2000000, f"{RUNS}/qbert_z140/export/02000000"),
            (4000000, f"{RUNS}/qbert_z140/export/04000000"),
            (5000000, f"{RUNS}/qbert_z140/export/05000000"),
            (6000000, f"{RUNS}/qbert_z140/export/06000000"),
            (8000000, f"{RUNS}/qbert_z140/export_f16/08000000"),
            (8615284, f"{RUNS}/qbert_rollout_v2/round_01"),
        ],
    },
    {
        "id": "kung_fu_master",
        "title": "Kung-Fu Master",
        "human": 22736.3,
        "random": 258.5,
        "bbf100k": {"score": 14770.0, "paperMean": 16617, "paperMin": 10532, "paperMax": 26806},
        "snapshots": [
            (100000, f"{RUNS}/kung_fu_master/export/100000"),
            (250000, f"{RUNS}/kung_fu_master/export/250000"),
            (500000, f"{RUNS}/kung_fu_master/export/500000"),
            (1000000, f"{RUNS}/kung_fu_master/export/01000000"),
            (2000000, f"{RUNS}/kung_fu_master/export/02000000"),
            (3000000, f"{RUNS}/kung_fu_master/export/03000000"),
            (4000000, f"{RUNS}/kung_fu_master/export/04000000"),
            (6000000, f"{RUNS}/kung_fu_master/export/06000000"),
        ],
    },
]


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    manifest_games = []
    t0 = time.time()

    for g in GAMES:
        gid = g["id"]
        print(f"\n=== Packaging {g['title']} ({gid}) ===")
        snaps_out = []
        fin = FINAL_100G[gid]

        for step, src_dir in g["snapshots"]:
            dst_dir = os.path.join(OUT, gid, f"{step:06d}")
            os.makedirs(dst_dir, exist_ok=True)
            for fn in ("policy.json", "policy.bin", "test.json"):
                shutil.copy2(os.path.join(src_dir, fn), os.path.join(dst_dir, fn))

            # Verify TF.js parity via policy_check.mjs
            proc = subprocess.run(
                ["node", POLICY_CHECK, dst_dir],
                capture_output=True, text=True, check=False,
            )
            line = [ln for ln in proc.stdout.splitlines() if "states:" in ln]
            chk_msg = line[-1] if line else proc.stdout.strip()
            if proc.returncode != 0:
                raise RuntimeError(f"policy_check.mjs FAILED on {dst_dir}:\n{proc.stdout}\n{proc.stderr}")

            if step == fin["step"]:
                eval_score = fin["score"]
                eval_games = fin["games"]
                print(f"  step={step:>10,d} | FINAL 100g={eval_score:8.1f} ± {fin['ci95']:.1f} | {chk_msg}")
            else:
                net = load_exported_model(dst_dir, device)
                res = evaluate_browser(net, gid, num_games=20, seed=5000, device=device, threads=8)
                eval_score = round(res["mean"], 1)
                eval_games = 20
                print(f"  step={step:>10,d} | browser 20g={eval_score:8.1f} ± {res['ci95']:.1f} | {chk_msg}")

            snaps_out.append({
                "step": step,
                "eval": round(eval_score, 1),
                "evalGames": eval_games,
            })

        manifest_games.append({
            "id": gid,
            "title": g["title"],
            "human": g["human"],
            "random": g["random"],
            "bbf100k": g["bbf100k"],
            "paper": {
                "mean": g["bbf100k"]["paperMean"],
                "min": g["bbf100k"]["paperMin"],
                "max": g["bbf100k"]["paperMax"],
            },
            "snapshots": snaps_out,
            "final": fin,
        })

    manifest_path = os.path.join(OUT, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump({"games": manifest_games}, f, indent=1)
    print(f"\nALL {sum(len(g['snapshots']) for g in manifest_games)} SNAPSHOTS VERIFIED & PACKAGED -> {OUT} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
