#!/usr/bin/env python3
"""本地只读环境报告。省略用户名、主机名、进程列表、驱动序列号和磁盘绝对路径。"""

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*cmd):
    try:
        p = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=25,
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def first(*cmd):
    s = run(*cmd)
    return s.splitlines()[0] if s else None


def mib(path):
    return shutil.disk_usage(path).free // 2**20 if path.exists() else None


def main():
    cpu = dict(
        line.split(":", 1)
        for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines()
        if ":" in line
    )
    cpu = {k.strip(): v.strip() for k, v in cpu.items()}
    mem = {
        x.split(":")[0]: int(x.split()[1]) // 1024
        for x in Path("/proc/meminfo").read_text().splitlines()
        if x.split(":")[0] in {"MemTotal", "MemAvailable", "SwapTotal"}
    }
    tools = {
        name: first(name, "--version")
        for name in [
            "g++",
            "clang++",
            "clang-format",
            "clang-tidy",
            "gdb",
            "cmake",
            "ninja",
            "git",
            "python3",
            "nvcc",
        ]
    }
    if tools["nvcc"]:
        tools["nvcc"] = run("nvcc", "--version").splitlines()[-1]
    py = ROOT / ".venv/bin/python"
    torch = (
        first(str(py), "-c", "import torch;print(torch.__version__)")
        if py.exists()
        else None
    )
    info = {
        "system": platform.freedesktop_os_release().get("PRETTY_NAME"),
        "kernel": platform.release(),
        "cpu": cpu.get("model name"),
        "logical_cpus": os.cpu_count(),
        "affinity": len(os.sched_getaffinity(0)),
        "isa": cpu.get("flags", "").split(),
        "memory_mib": mem,
        "free_mib": {"linux": mib(ROOT), "host_d": mib(Path("/mnt/d"))},
        "tools": tools,
        "torch": torch,
        "dxg": Path("/dev/dxg").exists(),
        "nvidia": run(
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ),
    }
    if shutil.which("powershell.exe"):
        output = run(
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_VideoController | Where-Object { $_.Name -match 'Radeon|Intel|NVIDIA' } | Select-Object Name,DriverVersion | ConvertTo-Json -Compress",
        )
        if output:
            info["windows_adapters"] = json.loads(output)
    sdk = ROOT / ".venv-rocm/bin/python"
    if sdk.exists():
        info["rocm"] = first(
            str(sdk),
            "-c",
            'from importlib.metadata import version; print(version("rocm"))',
        )
        data = run(
            "bash",
            "-c",
            'cd "$1" && source scripts/rocm-env.sh && rocminfo',
            "probe",
            str(ROOT),
        )
        info["hip_agents"] = [
            l.split(":", 1)[1].strip()
            for l in (data or "").splitlines()
            if l.strip().startswith(("Marketing Name:", "Name:                    gfx"))
        ]
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
