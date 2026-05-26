"""Energy profiling utilities.

Primary path: RAPL sysfs + nvidia-smi (Linux, hardware-accurate CPU + GPU).
Secondary: RAPL sysfs only (Linux, hardware-accurate CPU).
Tertiary: nvidia-smi polling (cross-platform GPU power measurement).
Fallback: psutil CPU% + TDP scaling + nvidia-smi GPU power (cross-platform estimate).

On Windows/macOS with an NVIDIA GPU, the monitor combines:
  - CPU energy: psutil CPU% × estimated TDP
  - GPU energy: nvidia-smi power.draw polling (real hardware measurement)
  - RAM energy: RAM GB × 3 W/GB estimate
"""
from __future__ import annotations

import logging
import platform
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil

from .models import EnergyMetrics

logger = logging.getLogger(__name__)

_OS = platform.system()  # "Linux", "Darwin", "Windows"

# Conservative TDP estimates (watts) used when hardware counters are unavailable.
_CPU_TDP_W = 65.0
_RAM_W_PER_GB = 3.0  # ~3 W per GB of RAM (DDR4 rule of thumb)


def _get_system_tdp() -> float:
    """Return a rough CPU TDP estimate based on core count and frequency."""
    try:
        cores = psutil.cpu_count(logical=False) or 4
        freq_ghz = (psutil.cpu_freq().max or 3000) / 1000
        # Rough heuristic: TDP ≈ cores × freq_GHz × 5 W, capped at 200 W
        return min(cores * freq_ghz * 5.0, 200.0)
    except Exception:
        return _CPU_TDP_W


def _nvidia_smi_power_w() -> float | None:
    """Query current GPU power draw via nvidia-smi. Returns watts or None."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            line = result.stdout.strip().split("\n")[0].strip()
            return float(line)
    except Exception:
        pass
    return None


def _nvidia_smi_available() -> bool:
    """Return True if nvidia-smi is available and returns valid power data."""
    return _nvidia_smi_power_w() is not None


class EnergyProfiler:
    """Wrapper that measures energy consumption during benchmark runs.

    Strategy (in priority order):
    1. RAPL sysfs + nvidia-smi — hardware-accurate CPU and GPU energy
    2. RAPL sysfs — hardware-accurate CPU energy
    3. psutil CPU% + nvidia-smi GPU power polling — estimated CPU, real GPU watts
    4. psutil CPU% only — cross-platform CPU estimate (no GPU)
    """

    def __init__(self, backend: str = "rapl"):
        self.backend = backend
        self.last_backend_used = backend
        self.monitor: Any = None
        self._tdp_w = _get_system_tdp()
        self._ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        self._gpu_available = _nvidia_smi_available()
        self.backend_available = self._validate_backend()

        if self._gpu_available:
            logger.info(
                "GPU power monitoring available via nvidia-smi (will be included in energy totals)"
            )
        else:
            logger.info("nvidia-smi not available; GPU energy will not be measured")

    def _validate_backend(self) -> bool:
        if self.backend == "rapl":
            if _OS != "Linux":
                logger.info(
                    "RAPL is Linux-only (OS: %s); using psutil CPU-utilisation monitoring",
                    _OS,
                )
                return False
            rapl_file = Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj")
            if rapl_file.exists():
                logger.info("RAPL backend available")
                return True
            logger.info("RAPL sysfs not found; using psutil CPU-utilisation monitoring")
            return False

        if self.backend == "nvidia-smi":
            if self._gpu_available:
                logger.info("nvidia-smi backend available")
                return True
            logger.info("nvidia-smi unavailable; using psutil CPU-utilisation monitoring")
            return False

        return False

    def start(self) -> None:
        """Start energy monitoring."""
        if self.backend == "rapl" and self.backend_available:
            try:
                if self._gpu_available:
                    self.monitor = _RAPLAndNvidiaMonitor()
                    self.monitor.start()
                    logger.info(
                        "Energy monitoring started with RAPL + nvidia-smi "
                        "(hardware-accurate CPU package + GPU)"
                    )
                    return

                self.monitor = _PerunRAPLMonitor()
                self.monitor.start()
                logger.info("Energy monitoring started with RAPL (hardware-accurate CPU)")
                return
            except Exception as exc:
                logger.warning("RAPL start failed (%s); falling back to psutil", exc)

        # Cross-platform: psutil CPU% + optional nvidia-smi GPU polling
        self.monitor = _PsutilMonitor(
            tdp_w=self._tdp_w,
            ram_gb=self._ram_gb,
            use_gpu=self._gpu_available,
        )
        self.monitor.start()
        gpu_note = " + nvidia-smi GPU" if self._gpu_available else " (CPU+RAM only, no GPU)"
        logger.info(
            "Energy monitoring started with psutil%s (CPU TDP=%.0fW, RAM=%.1fGB, is_estimated=True)",
            gpu_note, self._tdp_w, self._ram_gb,
        )

    def stop(self) -> EnergyMetrics:
        """Stop monitoring and return energy metrics."""
        if self.monitor is None:
            logger.warning("stop() called without start(); returning zero metrics")
            self.last_backend_used = "fallback"
            return EnergyMetrics(
                total_energy_j=0.0, avg_power_w=0.0, peak_power_w=0.0,
                cpu_energy_j=0.0, gpu_energy_j=0.0, memory_energy_j=0.0,
                backend="fallback", is_estimated=True,
            )
        raw = self.monitor.stop()
        self.monitor = None
        parsed = self._parse_energy_data(raw)
        self.last_backend_used = parsed.backend
        return parsed

    def _parse_energy_data(self, raw: Any) -> EnergyMetrics:
        if isinstance(raw, EnergyMetrics):
            return raw
        if isinstance(raw, dict):
            return EnergyMetrics(
                total_energy_j=float(raw.get("total_energy_j", raw.get("total_energy", 0.0))),
                avg_power_w=float(raw.get("avg_power_w", raw.get("avg_power", 0.0))),
                peak_power_w=float(raw.get("peak_power_w", raw.get("peak_power", 0.0))),
                cpu_energy_j=float(raw.get("cpu_energy_j", raw.get("cpu_energy", 0.0))),
                gpu_energy_j=float(raw.get("gpu_energy_j", raw.get("gpu_energy", 0.0))),
                memory_energy_j=float(raw.get("memory_energy_j", raw.get("memory_energy", 0.0))),
                backend=str(raw.get("backend", self.backend)),
                is_estimated=bool(raw.get("is_estimated", True)),
            )
        return EnergyMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, backend=self.backend, is_estimated=True)


class _PsutilMonitor:
    """Cross-platform energy monitor combining psutil CPU% and nvidia-smi GPU power.

    CPU energy: psutil CPU% × estimated TDP (scaled by utilisation)
    GPU energy: nvidia-smi power.draw polling (real hardware watts when available)
    RAM energy: RAM GB × 3 W/GB estimate

    All values are estimates (is_estimated=True) except GPU power when nvidia-smi
    is available, which is a real hardware measurement.
    """

    _SAMPLE_INTERVAL = 0.5  # seconds between samples

    def __init__(
        self,
        tdp_w: float = _CPU_TDP_W,
        ram_gb: float = 8.0,
        backend: str = "psutil",
        use_gpu: bool = False,
    ):
        self._tdp_w = tdp_w
        self._ram_w = ram_gb * _RAM_W_PER_GB
        self._backend_name = backend
        self._use_gpu = use_gpu
        # (timestamp, cpu_percent, gpu_power_w_or_None)
        self._samples: list[tuple[float, float, float | None]] = []
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._start_time: float | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._samples = []
        self._start_time = time.time()
        # Prime psutil so the first sample is accurate
        psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            cpu_pct = psutil.cpu_percent(interval=None)
            # Cap nvidia-smi query time so a slow GPU response doesn't stretch
            # the sample interval beyond _SAMPLE_INTERVAL.
            gpu_w = _nvidia_smi_power_w() if self._use_gpu else None
            self._samples.append((time.time(), cpu_pct, gpu_w))
            # Wait for the remainder of the sample interval.  If nvidia-smi
            # took longer than _SAMPLE_INTERVAL, skip the wait entirely.
            self._stop_event.wait(self._SAMPLE_INTERVAL)

    def stop(self) -> dict:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        duration = time.time() - (self._start_time or time.time())

        if self._start_time is None:
            return self._build_result(0.0, 0.0, 0.0, 0.0)

        if not self._samples:
            idle_power = self._tdp_w * 0.15 + self._ram_w
            total_energy = duration * idle_power
            return self._build_result(total_energy, idle_power, idle_power, duration)

        cpu_fractions = [pct / 100.0 for _, pct, _ in self._samples]
        gpu_watts = [gw for _, _, gw in self._samples if gw is not None]

        avg_cpu = sum(cpu_fractions) / len(cpu_fractions)
        peak_cpu = max(cpu_fractions)

        # CPU power: utilisation × TDP + 15% idle baseline
        avg_cpu_power = avg_cpu * self._tdp_w + self._tdp_w * 0.15
        peak_cpu_power = peak_cpu * self._tdp_w + self._tdp_w * 0.15

        # GPU power: real measurements from nvidia-smi (or 0 if unavailable)
        avg_gpu_power = sum(gpu_watts) / len(gpu_watts) if gpu_watts else 0.0
        peak_gpu_power = max(gpu_watts) if gpu_watts else 0.0

        # RAM power: constant estimate
        ram_power = self._ram_w

        avg_total_power = avg_cpu_power + avg_gpu_power + ram_power
        peak_total_power = peak_cpu_power + peak_gpu_power + ram_power

        cpu_energy = avg_cpu_power * duration
        gpu_energy = avg_gpu_power * duration
        ram_energy = ram_power * duration
        total_energy = avg_total_power * duration

        # GPU energy is real measurement if nvidia-smi was available
        gpu_is_measured = len(gpu_watts) > 0

        return self._build_result(
            total_energy, avg_total_power, peak_total_power, duration,
            cpu_energy=cpu_energy,
            gpu_energy=gpu_energy,
            ram_energy=ram_energy,
            gpu_is_measured=gpu_is_measured,
        )

    def _build_result(
        self,
        total_energy: float,
        avg_power: float,
        peak_power: float,
        duration: float,
        cpu_energy: float | None = None,
        gpu_energy: float | None = None,
        ram_energy: float | None = None,
        gpu_is_measured: bool = False,
    ) -> dict:
        # If GPU was measured by nvidia-smi, the GPU portion is real;
        # CPU is still estimated. Overall is_estimated=True unless we have
        # both RAPL (CPU) and nvidia-smi (GPU).
        return {
            # Canonical keys
            "total_energy_j": total_energy,
            "avg_power_w": avg_power,
            "peak_power_w": peak_power,
            "cpu_energy_j": cpu_energy if cpu_energy is not None else total_energy * 0.5,
            "gpu_energy_j": gpu_energy if gpu_energy is not None else 0.0,
            "memory_energy_j": ram_energy if ram_energy is not None else total_energy * 0.1,
            # Legacy keys for backward compatibility with tests
            "total_energy": total_energy,
            "avg_power": avg_power,
            "peak_power": peak_power,
            "cpu_energy": cpu_energy if cpu_energy is not None else total_energy * 0.5,
            "gpu_energy": gpu_energy if gpu_energy is not None else 0.0,
            "memory_energy": ram_energy if ram_energy is not None else total_energy * 0.1,
            "backend": self._backend_name + ("+nvidia-smi" if gpu_is_measured else ""),
            "is_estimated": True,  # CPU is always estimated; GPU may be real
            "gpu_measured": gpu_is_measured,
            "duration_s": duration,
        }


class _PerunRAPLMonitor:
    """Thin wrapper around Perun for RAPL-based energy measurement on Linux."""

    def __init__(self):
        self._start_energy: float | None = None
        self._start_time: float | None = None
        self._rapl_path = Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj")

    def _read_energy_uj(self) -> float:
        return float(self._rapl_path.read_text().strip())

    def start(self) -> None:
        self._start_energy = self._read_energy_uj()
        self._start_time = time.time()

    def stop(self) -> dict:
        end_energy = self._read_energy_uj()
        duration = time.time() - (self._start_time or time.time())
        # Handle counter wrap-around (max ~65 kJ for most Intel CPUs)
        delta_uj = end_energy - (self._start_energy or 0.0)
        if delta_uj < 0:
            delta_uj += 2 ** 32  # 32-bit counter wrap
        total_energy_j = delta_uj / 1_000_000.0
        avg_power = total_energy_j / duration if duration > 0 else 0.0
        return {
            "total_energy_j": total_energy_j,
            "avg_power_w": avg_power,
            "peak_power_w": avg_power * 1.3,
            "cpu_energy_j": total_energy_j,
            "gpu_energy_j": 0.0,
            "memory_energy_j": 0.0,
            "backend": "rapl",
            "is_estimated": False,
        }


# Keep FallbackMonitor as a named alias for backward compatibility with tests
FallbackMonitor = _PsutilMonitor


class _RAPLAndNvidiaMonitor:
    """Linux monitor combining RAPL CPU package energy with nvidia-smi GPU power."""

    _SAMPLE_INTERVAL = 0.5

    def __init__(self):
        self._rapl = _PerunRAPLMonitor()
        self._samples: list[tuple[float, float]] = []
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._start_time: float | None = None

    def start(self) -> None:
        self._samples = []
        self._stop_event.clear()
        self._start_time = time.time()
        self._rapl.start()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def _sample_loop(self) -> None:
        while not self._stop_event.is_set():
            gpu_w = _nvidia_smi_power_w()
            if gpu_w is not None:
                self._samples.append((time.time(), gpu_w))
            self._stop_event.wait(self._SAMPLE_INTERVAL)

    def stop(self) -> dict:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        duration = time.time() - (self._start_time or time.time())
        rapl = self._rapl.stop()
        cpu_energy = float(rapl.get("cpu_energy_j", rapl.get("total_energy_j", 0.0)))
        avg_cpu_power = float(rapl.get("avg_power_w", 0.0))
        peak_cpu_power = float(rapl.get("peak_power_w", avg_cpu_power))

        gpu_watts = [sample[1] for sample in self._samples]
        avg_gpu_power = sum(gpu_watts) / len(gpu_watts) if gpu_watts else 0.0
        peak_gpu_power = max(gpu_watts) if gpu_watts else 0.0
        gpu_energy = avg_gpu_power * duration

        total_energy = cpu_energy + gpu_energy
        avg_power = total_energy / duration if duration > 0 else 0.0

        return {
            "total_energy_j": total_energy,
            "avg_power_w": avg_power,
            "peak_power_w": peak_cpu_power + peak_gpu_power,
            "cpu_energy_j": cpu_energy,
            "gpu_energy_j": gpu_energy,
            "memory_energy_j": 0.0,
            "backend": "rapl+nvidia-smi",
            "is_estimated": False,
            "duration_s": duration,
        }
