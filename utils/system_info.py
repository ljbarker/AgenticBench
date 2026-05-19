"""Collect hardware and software environment information.

Called once at the start of each experiment run so that results stored in
SQLite carry enough context to interpret energy measurements across different
machines (Windows/RTX 2060, macOS/M1, Linux/RAPL, etc.).
"""
from __future__ import annotations

import logging
import platform
import subprocess
import sys
from typing import Optional

import psutil

from core.models import SystemInfo

logger = logging.getLogger(__name__)

_OS = platform.system()  # "Darwin", "Windows", "Linux"


def collect_system_info(energy_backend_used: str = "", energy_is_estimated: bool = True) -> SystemInfo:
    """Return a SystemInfo snapshot of the current machine.

    Never raises — all collection is best-effort with safe fallbacks.
    """
    return SystemInfo(
        os_name=_OS,
        os_version=_get_os_version(),
        cpu_model=_get_cpu_model(),
        cpu_physical_cores=psutil.cpu_count(logical=False) or 0,
        cpu_logical_cores=psutil.cpu_count(logical=True) or 0,
        ram_gb=round(psutil.virtual_memory().total / (1024 ** 3), 1),
        gpu_model=_get_gpu_model(),
        gpu_vram_gb=_get_gpu_vram_gb(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        ollama_version=_get_ollama_version(),
        energy_backend_used=energy_backend_used,
        energy_is_estimated=energy_is_estimated,
    )


# ---------------------------------------------------------------------------
# OS version
# ---------------------------------------------------------------------------

def _get_os_version() -> str:
    try:
        if _OS == "Darwin":
            ver = platform.mac_ver()[0]
            return f"macOS {ver}" if ver else f"macOS {platform.release()}"
        if _OS == "Windows":
            return f"Windows {platform.version()}"
        # Linux — try to read /etc/os-release
        try:
            with open("/etc/os-release") as f:
                for line in f:
                    if line.startswith("PRETTY_NAME="):
                        return line.split("=", 1)[1].strip().strip('"')
        except OSError:
            pass
        return f"Linux {platform.release()}"
    except Exception:
        return platform.system()


# ---------------------------------------------------------------------------
# CPU model
# ---------------------------------------------------------------------------

def _get_cpu_model() -> str:
    try:
        if _OS == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
            # Apple Silicon — brand_string may be empty
            result2 = subprocess.run(
                ["sysctl", "-n", "hw.model"],
                capture_output=True, text=True, timeout=5,
            )
            if result2.returncode == 0 and result2.stdout.strip():
                return result2.stdout.strip()

        if _OS == "Linux":
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()

        if _OS == "Windows":
            result = subprocess.run(
                ["wmic", "cpu", "get", "name", "/value"],
                capture_output=True, text=True, timeout=5,
            )
            for line in result.stdout.splitlines():
                if line.startswith("Name="):
                    return line.split("=", 1)[1].strip()

    except Exception as exc:
        logger.debug("CPU model detection failed: %s", exc)

    return platform.processor() or "Unknown CPU"


# ---------------------------------------------------------------------------
# GPU model and VRAM
# ---------------------------------------------------------------------------

def _get_gpu_model() -> str:
    # Try nvidia-smi first (works on Windows/Linux with NVIDIA GPU)
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().split("\n")[0].strip()
    except Exception:
        pass

    # macOS — check for Apple Silicon GPU via system_profiler
    if _OS == "Darwin":
        try:
            result = subprocess.run(
                ["system_profiler", "SPDisplaysDataType", "-json"],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0:
                import json
                data = json.loads(result.stdout)
                displays = data.get("SPDisplaysDataType", [])
                if displays:
                    gpu_name = displays[0].get("sppci_model", "")
                    if gpu_name:
                        return gpu_name
        except Exception:
            pass
        # Fallback for Apple Silicon
        try:
            result = subprocess.run(
                ["sysctl", "-n", "hw.model"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                model = result.stdout.strip()
                if "Mac" in model:
                    return f"{model} (integrated GPU)"
        except Exception:
            pass

    return "N/A"


def _get_gpu_vram_gb() -> float:
    # nvidia-smi VRAM
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            mib = float(result.stdout.strip().split("\n")[0].strip())
            return round(mib / 1024, 1)
    except Exception:
        pass

    # macOS unified memory — report total RAM as "VRAM" for Apple Silicon
    if _OS == "Darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True, text=True, timeout=5,
            )
            if result.returncode == 0:
                bytes_total = int(result.stdout.strip())
                return round(bytes_total / (1024 ** 3), 1)
        except Exception:
            pass

    return 0.0


# ---------------------------------------------------------------------------
# Ollama version
# ---------------------------------------------------------------------------

def _get_ollama_version() -> str:
    try:
        result = subprocess.run(
            ["ollama", "--version"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            # Output is like "ollama version is 0.13.1" or just "0.13.1"
            line = (result.stdout + result.stderr).strip()
            # Extract version number
            import re
            match = re.search(r"(\d+\.\d+\.\d+)", line)
            if match:
                return match.group(1)
            return line[:40]  # truncate if no version pattern found
    except Exception:
        pass
    return ""
