"""Energy profiling utilities with a conservative fallback path."""
from __future__ import annotations

import logging
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

from .models import EnergyMetrics

logger = logging.getLogger(__name__)

_OS = platform.system()  # "Linux", "Darwin", "Windows"


class EnergyProfiler:
    """Wrapper around Perun for energy measurement."""

    def __init__(self, backend: str = "rapl"):
        self.backend = backend
        self.monitor: Any = None
        self.backend_available = self._validate_backend()

    def _validate_backend(self) -> bool:
        if self.backend == "rapl":
            # RAPL is a Linux-only interface exposed via sysfs.
            if _OS != "Linux":
                logger.warning(
                    "RAPL backend is only available on Linux (current OS: %s); "
                    "using fallback energy estimation unless Perun supplies data",
                    _OS,
                )
                return False
            rapl_file = Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj")
            if rapl_file.exists():
                logger.info("RAPL backend available")
                return True
            logger.warning(
                "RAPL sysfs interface not found; using fallback energy estimation "
                "unless Perun supplies data"
            )
            return False

        if self.backend == "nvidia-smi":
            # nvidia-smi is available on Linux and Windows with an NVIDIA GPU;
            # it does not exist on macOS (Apple Silicon uses a different stack).
            try:
                subprocess.run(
                    ["nvidia-smi"],
                    capture_output=True,
                    check=True,
                    timeout=10,
                )
                logger.info("nvidia-smi backend available")
                return True
            except FileNotFoundError:
                logger.warning(
                    "nvidia-smi not found on PATH (OS: %s); "
                    "using fallback energy estimation unless Perun supplies data",
                    _OS,
                )
                return False
            except Exception:
                logger.warning(
                    "nvidia-smi backend unavailable; "
                    "using fallback energy estimation unless Perun supplies data"
                )
                return False

        logger.warning(
            "Unknown backend '%s'; using fallback energy estimation unless Perun supplies data",
            self.backend,
        )
        return False

    def start(self) -> None:
        try:
            import perun

            self.monitor = perun.monitor()
            self.monitor.start()
            logger.info("Energy monitoring started with Perun")
        except ImportError:
            logger.warning("Perun not installed; using fallback energy estimation")
            self.monitor = FallbackMonitor(self.backend)
            self.monitor.start()

    def stop(self) -> EnergyMetrics:
        if self.monitor is None:
            logger.warning("EnergyProfiler.stop() called without a prior start(); returning zero-valued fallback metrics")
            return EnergyMetrics(
                total_energy_j=0.0,
                avg_power_w=0.0,
                peak_power_w=0.0,
                cpu_energy_j=0.0,
                gpu_energy_j=0.0,
                memory_energy_j=0.0,
                backend="fallback",
                is_estimated=True,
            )
        raw_data = self.monitor.stop()
        return self._parse_energy_data(raw_data)

    def _parse_energy_data(self, raw_data: Any) -> EnergyMetrics:
        if isinstance(raw_data, EnergyMetrics):
            return raw_data

        if isinstance(raw_data, dict):
            return EnergyMetrics(
                total_energy_j=float(raw_data.get("total_energy", raw_data.get("total_energy_j", 0.0))),
                avg_power_w=float(raw_data.get("avg_power", raw_data.get("avg_power_w", 0.0))),
                peak_power_w=float(raw_data.get("peak_power", raw_data.get("peak_power_w", 0.0))),
                cpu_energy_j=float(raw_data.get("cpu_energy", raw_data.get("cpu_energy_j", 0.0))),
                gpu_energy_j=float(raw_data.get("gpu_energy", raw_data.get("gpu_energy_j", 0.0))),
                memory_energy_j=float(raw_data.get("memory_energy", raw_data.get("memory_energy_j", 0.0))),
                backend=str(raw_data.get("backend", self.backend)),
                is_estimated=bool(raw_data.get("is_estimated", False)),
            )

        return EnergyMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, backend=self.backend, is_estimated=True)


class FallbackMonitor:
    """Fallback monitor when Perun is not available."""

    def __init__(self, backend: str):
        self.backend = backend
        self.start_time: float | None = None

    def start(self) -> None:
        self.start_time = time.time()

    def stop(self) -> dict:
        if self.start_time is None:
            logger.warning("FallbackMonitor.stop() called without a prior start(); returning zero-valued estimate")
            return {
                "total_energy": 0.0,
                "avg_power": 0.0,
                "peak_power": 0.0,
                "cpu_energy": 0.0,
                "gpu_energy": 0.0,
                "memory_energy": 0.0,
                "backend": self.backend,
                "is_estimated": True,
            }
        duration = time.time() - self.start_time
        estimated_power = 100.0
        estimated_energy = duration * estimated_power
        return {
            "total_energy": estimated_energy,
            "avg_power": estimated_power,
            "peak_power": estimated_power * 1.5,
            "cpu_energy": estimated_energy * 0.6,
            "gpu_energy": estimated_energy * 0.3,
            "memory_energy": estimated_energy * 0.1,
            "backend": self.backend,
            "is_estimated": True,
        }
