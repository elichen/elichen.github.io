"""Reliable Colab GPU worker orchestrator for Atari training (follows GEMINI.md rules).

Features:
  - Isolated per-worker config: ~/.cache/colab/<session>.json
  - Serialized allocation via fcntl.flock(~/.cache/colab/alloc.lock) + COLAB_CLI_ASSIGN_RETRIES=0
  - Client-side subprocess.run(..., timeout=60, stdin=subprocess.DEVNULL) retry wrapper on all colab calls
  - Bundle uploads/downloads via .tar.gz chunks (<= 24 MB) with post-download verification
  - Remote nohup execution + 45s heartbeat PID/log polls to prevent idle reaping
  - Incremental snapshot syncing so progress is never lost if a VM disconnects
  - Guaranteed colab stop in finally
"""
import argparse
import fcntl
import json
import os
import pathlib
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time


CACHE_DIR = pathlib.Path.home() / ".cache" / "colab"
LOCK_PATH = CACHE_DIR / "alloc.lock"
TRAIN_SRC_DIR = pathlib.Path(__file__).resolve().parent


def run_colab(cfg: str, args: list[str], *, input_text: str | None = None,
              timeout: int = 60, retries: int = 4, env_extra: dict | None = None) -> subprocess.CompletedProcess:
    cmd = ["colab", "--config", cfg] + args
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            r = subprocess.run(
                cmd,
                input=input_text,
                stdin=None if input_text is not None else subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
            if r.returncode == 0:
                return r
            last_err = f"rc={r.returncode} stderr={r.stderr.strip()[-400:]} stdout={r.stdout.strip()[-300:]}"
        except subprocess.TimeoutExpired:
            last_err = f"timeout after {timeout}s"
        except Exception as e:
            last_err = str(e)
        if attempt < retries:
            time.sleep(min(5 * attempt, 15))
    raise RuntimeError(f"colab {' '.join(args)} failed after {retries} attempts: {last_err}")


def allocate_gpu(cfg: str, session: str, gpu_order: list[str], wait_minutes: float = 0.0, high_mem: bool = True) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + wait_minutes * 60.0
    env = os.environ.copy()
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"

    attempt_round = 0
    while True:
        attempt_round += 1
        with open(LOCK_PATH, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            for gpu in gpu_order:
                hm_flags = ["--high-mem"] if (high_mem and gpu in ("A100", "H100", "G4")) else []
                print(f"[{session}] Probing --gpu {gpu} {' '.join(hm_flags)} (round {attempt_round})...", flush=True)
                try:
                    r = subprocess.run(
                        ["colab", "--config", cfg, "new", "-s", session, "--gpu", gpu] + hm_flags,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=60,
                        env=env,
                    )
                    if r.returncode == 0:
                        print(f"[{session}] Allocated {gpu}!", flush=True)
                        return gpu
                    msg = (r.stderr + "\n" + r.stdout).strip().splitlines()
                    tail = msg[-1] if msg else f"rc={r.returncode}"
                    print(f"[{session}] {gpu} unavailable: {tail}", flush=True)
                except subprocess.TimeoutExpired:
                    print(f"[{session}] {gpu} probe timed out (60s)", flush=True)
                time.sleep(2)
        if time.time() >= deadline:
            raise RuntimeError(f"[{session}] No GPU available in {gpu_order}")
        print(f"[{session}] Waiting 60s before next GPU probe round...", flush=True)
        time.sleep(60)


def make_code_bundle(dst_tar: pathlib.Path) -> None:
    files = ["model.py", "replay.py", "eval_ale.py", "train.py", "test_all.py"]
    with tarfile.open(dst_tar, "w:gz") as tf:
        for name in files:
            tf.add(TRAIN_SRC_DIR / name, arcname=name)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--game", required=True)
    p.add_argument("--local-out", required=True)
    p.add_argument("--gpu-order", default="H100,G4,A100,L4,T4")
    p.add_argument("--wait-minutes", type=float, default=0.0)
    p.add_argument("--poll-seconds", type=int, default=45)
    p.add_argument("--resume-ckpt", default="", help="Optional local .pt file to upload & resume from")
    p.add_argument("--no-high-mem", action="store_true")
    p.add_argument("--train-args", default="", help="Extra args string forwarded to train.py")
    return p.parse_args()


def main():
    args = parse_args()
    session = args.session
    local_out = pathlib.Path(args.local_out).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    cfg = str(CACHE_DIR / f"{session}.json")
    gpu_order = [g.strip() for g in args.gpu_order.split(",") if g.strip()]

    # Clean up any stale session with same name in this isolated config
    subprocess.run(
        ["colab", "--config", cfg, "stop", "-s", session],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30
    )

    gpu = allocate_gpu(cfg, session, gpu_order, wait_minutes=args.wait_minutes, high_mem=not args.no_high_mem)
    try:
        # 1. Inspect hardware & install ale-py
        setup_py = r"""
import os, subprocess, sys
print("Python:", sys.version.split()[0], "CPUs:", os.cpu_count())
print("GPU:", subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).decode().strip())
try:
    import ale_py
    print("ale_py already installed:", ale_py.__version__)
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ale-py"])
    import ale_py
    print("ale_py installed:", ale_py.__version__)
import torch
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available(), "bf16:", torch.cuda.is_bf16_supported())
os.makedirs("/content/src", exist_ok=True)
os.makedirs("/content/run", exist_ok=True)
"""
        r = run_colab(cfg, ["exec", "-s", session], input_text=setup_py, timeout=180, retries=2)
        print(f"[{session}] Setup:\n{r.stdout.strip()}", flush=True)

        # 2. Upload training code bundle
        with tempfile.TemporaryDirectory() as td:
            bundle = pathlib.Path(td) / "code.tar.gz"
            make_code_bundle(bundle)
            run_colab(cfg, ["upload", "-s", session, str(bundle), "/content/code.tar.gz"], timeout=60, retries=4)
        run_colab(
            cfg, ["exec", "-s", session],
            input_text="import tarfile; tarfile.open('/content/code.tar.gz').extractall('/content/src'); print('EXTRACTED OK')",
            timeout=60, retries=3
        )

        # Optional resume checkpoint upload
        extra_train_args = shlex.split(args.train_args) if args.train_args else []
        if args.resume_ckpt and os.path.isfile(args.resume_ckpt):
            print(f"[{session}] Uploading resume ckpt {args.resume_ckpt}...", flush=True)
            run_colab(cfg, ["upload", "-s", session, args.resume_ckpt, "/content/resume.pt"], timeout=120, retries=4)
            extra_train_args += ["--resume", "/content/resume.pt"]

        # 3. Launch training via nohup background process
        cmd_list = [
            "python3", "-u", "/content/src/train.py",
            "--game", args.game,
            "--out-dir", "/content/run",
        ] + extra_train_args
        launch_py = f"""
import os, subprocess
cmd = {cmd_list!r}
logf = open("/content/run/train.log", "w")
p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, cwd="/content/src", start_new_session=True)
open("/content/run/train.pid", "w").write(str(p.pid))
print("LAUNCHED PID:", p.pid)
"""
        r = run_colab(cfg, ["exec", "-s", session], input_text=launch_py, timeout=60, retries=3)
        print(f"[{session}] {r.stdout.strip()}", flush=True)

        # 4. Poll loop: stream log lines, incrementally pull exported snapshots, keep kernel alive
        log_offset = 0
        synced_snaps: set[str] = set()
        consecutive_poll_errs = 0

        def sync_snapshot(snap_name: str):
            local_snap_dir = local_out / "export" / snap_name
            if (local_snap_dir / "policy.bin").is_file() and (local_snap_dir / "policy.json").is_file():
                synced_snaps.add(snap_name)
                return
            tar_remote = f"/content/snap_{snap_name}.tar.gz"
            pack_py = f"""
import os, tarfile
src = "/content/run/export/{snap_name}"
with tarfile.open("{tar_remote}", "w:gz") as tf:
    for fn in os.listdir(src):
        tf.add(os.path.join(src, fn), arcname=fn)
print("PACKED", os.path.getsize("{tar_remote}"))
"""
            run_colab(cfg, ["exec", "-s", session], input_text=pack_py, timeout=60, retries=3)
            local_tar = local_out / f"snap_{snap_name}.tar.gz"
            run_colab(cfg, ["download", "-s", session, tar_remote, str(local_tar)], timeout=120, retries=4)
            if not local_tar.is_file() or local_tar.stat().st_size == 0:
                raise RuntimeError(f"Download verification failed for {local_tar}")
            local_snap_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(local_snap_dir)
            local_tar.unlink(missing_ok=True)
            assert (local_snap_dir / "policy.bin").is_file() and (local_snap_dir / "policy.json").is_file()
            synced_snaps.add(snap_name)
            print(f"[{session}] Synced snapshot {snap_name} -> {local_snap_dir}", flush=True)
            # Also sync latest.pt incrementally so disconnects never lose milestone progress
            try:
                dst_latest = local_out / "latest.pt"
                run_colab(cfg, ["download", "-s", session, "/content/run/latest.pt", str(dst_latest)], timeout=120, retries=2)
            except Exception as e:
                print(f"[{session}] latest.pt incremental sync warning: {e}", flush=True)

        while True:
            time.sleep(args.poll_seconds)
            poll_py = f"""
import json, os, subprocess
pid = int(open("/content/run/train.pid").read().strip())
alive = os.path.exists(f"/proc/{{pid}}")
if alive:
    try:
        st = open(f"/proc/{{pid}}/status").read()
        if "State:\\tZ" in st:
            alive = False
    except Exception:
        alive = False
log_path = "/content/run/train.log"
chunk = ""
new_off = {log_offset}
if os.path.exists(log_path):
    with open(log_path, "rb") as f:
        f.seek({log_offset})
        data = f.read()
        new_off = f.tell()
        chunk = data.decode("utf-8", errors="replace")
snaps = []
exp = "/content/run/export"
if os.path.isdir(exp):
    for d in sorted(os.listdir(exp)):
        if os.path.isfile(os.path.join(exp, d, "test.json")):
            snaps.append(d)
has_summary = os.path.isfile("/content/run/summary.json")
print("POLL_JSON:" + json.dumps({{"alive": alive, "new_off": new_off, "chunk": chunk, "snaps": snaps, "has_summary": has_summary}}))
"""
            try:
                r = run_colab(cfg, ["exec", "-s", session], input_text=poll_py, timeout=60, retries=3)
                consecutive_poll_errs = 0
            except Exception as e:
                consecutive_poll_errs += 1
                print(f"[{session}] Poll error ({consecutive_poll_errs}): {e}", flush=True)
                if consecutive_poll_errs >= 5:
                    raise
                continue

            marker = "POLL_JSON:"
            idx = r.stdout.find(marker)
            if idx < 0:
                print(f"[{session}] Unexpected poll stdout: {r.stdout[-300:]}", flush=True)
                continue
            info = json.loads(r.stdout[idx + len(marker):].strip().splitlines()[0])
            log_offset = info["new_off"]
            if info["chunk"]:
                for line in info["chunk"].splitlines():
                    print(f"[{session}] {line}", flush=True)
                with open(local_out / "train.log", "a") as lf:
                    lf.write(info["chunk"])

            for s in info["snaps"]:
                if s not in synced_snaps:
                    try:
                        sync_snapshot(s)
                    except Exception as e:
                        print(f"[{session}] Snapshot sync warning ({s}): {e}", flush=True)

            if not info["alive"]:
                print(f"[{session}] Remote process exited! Pulling final artifacts...", flush=True)
                # Final sync of metrics, summary, best.pt, and any remaining snapshots
                for s in info["snaps"]:
                    if s not in synced_snaps:
                        sync_snapshot(s)
                for fn in ["metrics.jsonl", "summary.json", "best.pt", "latest.pt"]:
                    check_r = run_colab(
                        cfg, ["exec", "-s", session],
                        input_text=f"import os; print('YES' if os.path.isfile('/content/run/{fn}') else 'NO')",
                        timeout=60, retries=2
                    )
                    if "YES" in check_r.stdout:
                        dst = local_out / fn
                        run_colab(cfg, ["download", "-s", session, f"/content/run/{fn}", str(dst)], timeout=120, retries=4)
                        if not dst.is_file():
                            raise RuntimeError(f"Expected downloaded file missing: {dst}")
                        print(f"[{session}] Downloaded {fn} ({dst.stat().st_size / 1e6:.2f} MB)", flush=True)
                break

    finally:
        print(f"[{session}] Stopping Colab session...", flush=True)
        try:
            subprocess.run(
                ["colab", "--config", cfg, "stop", "-s", session],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60
            )
            print(f"[{session}] Session terminated cleanly.", flush=True)
        except Exception as e:
            print(f"[{session}] Cleanup warning: {e}", flush=True)


if __name__ == "__main__":
    main()
