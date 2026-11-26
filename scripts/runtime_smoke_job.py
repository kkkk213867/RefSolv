"""Software-control fixture. Its outputs are not scientific experiment results."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--sleep", type=float, default=0)
    parser.add_argument("--fault-after-step", type=int)
    args = parser.parse_args()
    from runtime_paths import validate_identifiers
    validate_identifiers(args)
    root = Path(__file__).resolve().parents[1]
    if args.repo_root.resolve() != root or not 0 <= args.sleep <= 60:
        raise SystemExit("Invalid fixture root or delay")
    directory = root / "runs/runtime_smoke" / args.run_tag
    directory.mkdir(parents=True, exist_ok=True)
    state = directory / "state.json"
    complete = json.loads(state.read_text())["completed_steps"] if state.exists() else 0
    for step in range(complete + 1, 4):
        time.sleep(args.sleep)
        temporary = state.with_suffix(".tmp")
        temporary.write_text(json.dumps({"completed_steps": step,
                                        "gpu_visible": bool(os.environ.get("CUDA_VISIBLE_DEVICES"))}))
        os.replace(temporary, state)
        marker = directory / "injected_failure.txt"
        if args.fault_after_step == step and not marker.exists():
            marker.write_text("one-time deliberate failure\n")
            raise SystemExit(42)
    print("software fixture completed three steps")


if __name__ == "__main__":
    main()
