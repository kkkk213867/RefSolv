"""Single-device identity and occupancy checks for optional representation extraction."""
import subprocess


def preflight(index, expected_uuid, minimum_free_mib):
    if index < 0 or not expected_uuid.startswith("GPU-"):
        raise RuntimeError("An explicit device index and UUID are required")
    result = subprocess.run(
        ["nvidia-smi", "-i", str(index),
         "--query-gpu=uuid,memory.free,utilization.gpu,compute_mode",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    parts = [part.strip() for part in result.stdout.strip().split(",")]
    if len(parts) != 4 or parts[0] != expected_uuid:
        raise RuntimeError("Selected device identity does not match the supplied UUID")
    free, utilization = int(parts[1]), int(parts[2])
    if free < minimum_free_mib or utilization > 10 or parts[3] != "Default":
        raise RuntimeError("Selected device fails the single-task resource check")
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    if any(line.strip().startswith(expected_uuid + ",") for line in processes.stdout.splitlines()):
        raise RuntimeError("Selected device already has a compute process")
    return {"identity_verified": True, "memory_free_mib": free,
            "utilization_percent": utilization}

