"""Run one repository entrypoint with CPU isolation, bounded time, and child cleanup."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return psutil.Process().cpu_affinity()


def terminate(process):
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=2)
            return
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
    else:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in children:
            try:
                child.terminate()
            except psutil.NoSuchProcess:
                pass
        parent.terminate()
        _, alive = psutil.wait_procs(children + [parent], timeout=2)
        for child in alive:
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
    process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Provide an entrypoint after --")
    entry = (ROOT / "scripts" / command[0]).resolve()
    if entry.parent != ROOT / "scripts" or not entry.is_file() or entry.suffix != ".py":
        parser.error("Entrypoint must be a Python file directly inside scripts/")
    if "--repo-root" in command or "--root" in command:
        parser.error("The supervisor supplies the repository root")
    cpus = available_cpus()
    # On large shared hosts leave >=30 visible CPUs; on small workstations leave >=1.
    limit = len(cpus) - (30 if len(cpus) > 30 else 1)
    if not 1 <= args.threads <= min(16, limit) or not 0 < args.timeout <= 604800:
        parser.error(f"Use 1..{max(0, min(16, limit))} threads and a positive bounded timeout")
    selected = cpus[:args.threads]
    audit = {"threads": args.threads, "available_cpu_count": len(cpus),
             "reserved_cpu_count": len(cpus) - args.threads, "gpu_visible": False,
             "timeout_seconds": args.timeout, "entrypoint": entry.name}
    print(json.dumps(audit), flush=True)
    if args.audit_only:
        return 0
    environment = os.environ.copy()
    environment.update({name: str(args.threads) for name in
                        ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"]})
    environment.update({"CUDA_VISIBLE_DEVICES": "", "PYTHONHASHSEED": "0",
                        "XDG_CACHE_HOME": str(ROOT / ".cache"),
                        "MPLCONFIGDIR": str(ROOT / ".cache/matplotlib"),
                        "HF_HOME": str(ROOT / ".cache/huggingface"),
                        "DGLBACKEND": "pytorch", "PYTHONUNBUFFERED": "1"})
    root_option = "--root" if entry.name == "run_dgsolvdb1.py" else "--repo-root"
    extra = []
    if 'add_argument("--threads"' in entry.read_text(encoding="utf8"):
        if "--threads" in command:
            index = command.index("--threads")
            if index + 1 >= len(command) or command[index + 1] != str(args.threads):
                parser.error("Child --threads must equal the supervisor thread count")
        else:
            extra = ["--threads", str(args.threads)]
    options = {}
    if os.name == "posix":
        options.update(start_new_session=True, preexec_fn=lambda: os.sched_setaffinity(0, selected))
    else:
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    process = subprocess.Popen([sys.executable, str(entry), root_option, str(ROOT), *command[1:], *extra],
                               cwd=ROOT, env=environment, **options)
    if os.name != "posix":
        try:
            psutil.Process(process.pid).cpu_affinity(selected)
        except psutil.NoSuchProcess:
            pass
    try:
        return process.wait(timeout=args.timeout)
    except subprocess.TimeoutExpired:
        terminate(process)
        print("Task timed out; completed stage checkpoints remain available", file=sys.stderr)
        return 124
    except KeyboardInterrupt:
        terminate(process)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

