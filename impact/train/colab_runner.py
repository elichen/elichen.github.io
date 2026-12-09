"""Robust Colab CLI runner following retry/timeout best practices."""
import argparse
import os
import subprocess
import sys
import time

CFG = os.path.expanduser("~/.cache/colab/impact_gpu.json")
SESSION = "impact_gpu"


def run_colab(args, stdin_text=None, timeout=90, retries=3):
    cmd = ["colab", "--config", CFG] + args
    for attempt in range(retries):
        try:
            r = subprocess.run(
                cmd,
                input=stdin_text,
                stdin=None if stdin_text is not None else subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            if r.returncode == 0:
                return r.stdout
            print(f"[colab attempt {attempt+1} rc={r.returncode}] {r.stderr.strip()}", file=sys.stderr, flush=True)
        except subprocess.TimeoutExpired:
            print(f"[colab attempt {attempt+1} timeout after {timeout}s]", file=sys.stderr, flush=True)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Colab command failed after {retries} attempts: {cmd}")


def upload(local_path, remote_path):
    return run_colab(["upload", "-s", SESSION, local_path, remote_path], timeout=120)


def download(remote_path, local_path):
    os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
    out = run_colab(["download", "-s", SESSION, remote_path, local_path], timeout=180)
    if not os.path.exists(local_path):
        raise RuntimeError(f"Download reported rc=0 but {local_path} does not exist!")
    return out


def exec_py(code, timeout=120):
    return run_colab(["exec", "-s", SESSION, "--timeout", str(max(0, timeout - 10))], stdin_text=code, timeout=timeout)


def launch_bg(remote_cmd, log_path="/content/job.log", pid_path="/content/job.pid"):
    code = f"""
import subprocess, os
os.makedirs(os.path.dirname({log_path!r}), exist_ok=True)
p = subprocess.Popen({remote_cmd!r}, shell=True, stdout=open({log_path!r}, 'w'), stderr=subprocess.STDOUT, start_new_session=True)
open({pid_path!r}, 'w').write(str(p.pid))
print("LAUNCHED_PID", p.pid)
"""
    return exec_py(code, timeout=60)


def wait_bg(log_path="/content/job.log", pid_path="/content/job.pid", poll_s=30):
    last_len = 0
    while True:
        code = f"""
import os, subprocess
pid = int(open({pid_path!r}).read().strip())
alive = os.path.exists(f"/proc/{{pid}}")
if alive:
    st = open(f"/proc/{{pid}}/stat").read().split()[2]
    if st == 'Z':
        alive = False
log = open({log_path!r}).read() if os.path.exists({log_path!r}) else ""
print("ALIVE=" + ("1" if alive else "0"))
print("LEN=" + str(len(log)))
print(log[{last_len}:])
"""
        out = exec_py(code, timeout=60)
        lines = out.splitlines()
        alive = any(l.strip() == "ALIVE=1" for l in lines)
        for l in lines:
            if l.startswith("LEN="):
                last_len = int(l.split("=", 1)[1])
        body = "\n".join(l for l in lines if not l.startswith("ALIVE=") and not l.startswith("LEN="))
        if body.strip():
            print(body, flush=True)
        if not alive:
            break
        time.sleep(poll_s)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_up = sub.add_parser("upload"); p_up.add_argument("src"); p_up.add_argument("dst")
    p_dl = sub.add_parser("download"); p_dl.add_argument("src"); p_dl.add_argument("dst")
    p_ex = sub.add_parser("exec"); p_ex.add_argument("code")
    p_bg = sub.add_parser("run"); p_bg.add_argument("shell_cmd"); p_bg.add_argument("--log", default="/content/job.log"); p_bg.add_argument("--pid", default="/content/job.pid")
    a = ap.parse_args()
    if a.cmd == "upload":
        print(upload(a.src, a.dst))
    elif a.cmd == "download":
        print(download(a.src, a.dst))
    elif a.cmd == "exec":
        print(exec_py(a.code))
    elif a.cmd == "run":
        print(launch_bg(a.shell_cmd, a.log, a.pid), flush=True)
        wait_bg(a.log, a.pid, poll_s=25)
