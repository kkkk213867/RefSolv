"""Serial, checkpoint-aware experiment recipes. Dataset acquisition is a separate step."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MNSOL_SEEDS = (47, 71, 97, 113, 131)
EXTERNAL_SEEDS = (11, 22, 33, 44, 55)


def commands(suite):
    if suite == "mnsol":
        return [["run_mnsol.py", "--seed", str(seed), "--run-tag", f"mnsol_seed{seed}_sameinfo_v1",
                 "--trees", "300", "--iterations", "300"] for seed in MNSOL_SEEDS]
    if suite == "solvgnn":
        work = []
        for seed in MNSOL_SEEDS:
            work += [["run_solvgnn.py", "--seed", str(seed), "--run-tag", f"seed{seed}_solvgnn_deterministic_v3",
                      "--max-epochs", "1000", "--patience", "150", "--batch-size", "50"],
                     ["score_solvgnn.py", "--seed", str(seed), "--run-template", "seed{seed}_solvgnn_deterministic_v3"]]
        return work
    if suite == "solvatum":
        return [["prepare_solvatum.py"],
                ["prepare_solvatum_features.py", "--run-tag", "solvatum_multitarget_frozen_v1"],
                ["unlock_solvatum_labels.py", "--run-tag", "solvatum_multitarget_frozen_v1"],
                ["run_solvatum.py", "--run-tag", "same_information_solvatum_v1", "--trees", "300"],
                ["score_solvatum.py", "--run-tag", "same_information_solvatum_v1"]]
    if suite == "dgsolvdb1":
        return [["run_dgsolvdb1.py", "--seed", str(seed), "--run-tag", f"seed{seed}_v1"] for seed in EXTERNAL_SEEDS] + [
            ["analyze_external_domains.py", "--bootstrap-samples", "10000"]]
    if suite == "compsol":
        work = []
        for seed in (71, 97, 113, 131, 149):
            work += [["run_compsol.py", "--seed", str(seed), "--run-tag", f"compsol_anchor_ood_confirm_seed{seed}_v2", "--iterations", "300"],
                     ["structure_baselines.py", "--dataset", "compsol", "--seed", str(seed),
                      "--run-tag", f"compsol_strong_base_seed{seed}", "--iterations", "300"]]
        return work
    if suite == "supplementary":
        work = [["core_features.py", "--seeds", ",".join(map(str, MNSOL_SEEDS)),
                 "--run-tag", "mnsol_anchor_ood_confirm_v2", "--iterations", "300"]]
        work += [["anchor_baselines.py", "--seed", str(seed), "--run-tag", f"mnsol_seed{seed}_v1"] for seed in MNSOL_SEEDS]
        return work
    raise ValueError(suite)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["mnsol", "solvgnn", "solvatum", "dgsolvdb1", "compsol", "supplementary"], required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timeout-per-task", type=int, default=86400)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for command in commands(args.suite):
        invocation = [sys.executable, str(ROOT / "scripts/safe_run.py"), "--threads", str(args.threads),
                      "--timeout", str(args.timeout_per_task), "--", *command]
        if args.dry_run:
            print(" ".join(["python", "scripts/safe_run.py", *invocation[2:]]))
        else:
            subprocess.run(invocation, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
