"""A678 benign transient GPU probe (campaign-owned PR; do not merge).

Read-only: prints runner/GPU identity lines so the CI job log records them.
"""
import subprocess
import time


def _run(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
    except Exception as exc:  # pragma: no cover
        return exc


def test_a678_probe():
    print("A678BEGIN")
    for cmd in (
        "date -u",
        "nvidia-smi -L",
        "nvidia-smi --query-gpu=uuid,name,memory.total,memory.free,driver_version --format=csv,noheader",
        "id",
        "hostname",
        "tr '\\0' ' ' < /proc/self/cmdline; echo",
        "ls -l /dev/nvidia* 2>/dev/null | head",
        "ldconfig -p | grep -E 'libcuda|libnvidia' | head",
        "cat /proc/driver/nvidia/version 2>/dev/null",
        "nvidia-smi pci.device_id 2>/dev/null",
    ):
        r = _run(cmd)
        print("A678CMD[%s] rc=%s" % (cmd, getattr(r, "returncode", "?")))
        print(getattr(r, "stdout", "") or "")
        err = getattr(r, "stderr", "") or ""
        if err:
            print(err)
    time.sleep(250)
    print("A678S2")
    print(getattr(_run("nvidia-smi -L"), "stdout", "") or "")
    print(getattr(_run("nvidia-smi --query-gpu=uuid --format=csv,noheader"), "stdout", "") or "")
    print("A678END")
    assert True
