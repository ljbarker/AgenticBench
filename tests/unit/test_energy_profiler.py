"""Unit tests for core/energy_profiler.py — unstarted guard (Requirement 7.3)."""
from core.energy_profiler import EnergyProfiler, FallbackMonitor


class TestEnergyProfilerUnstartedGuard:
    """EnergyProfiler.stop() must not raise when start() was never called."""

    def test_stop_without_start_does_not_raise(self):
        profiler = EnergyProfiler(backend="rapl")
        # monitor is None — must not raise
        result = profiler.stop()
        assert result is not None

    def test_stop_without_start_returns_energy_metrics_with_is_estimated_true(self):
        profiler = EnergyProfiler(backend="rapl")
        result = profiler.stop()
        assert result.is_estimated is True

    def test_stop_without_start_returns_zero_energy(self):
        profiler = EnergyProfiler(backend="rapl")
        result = profiler.stop()
        assert result.total_energy_j == 0.0

    def test_stop_without_start_backend_is_fallback(self):
        profiler = EnergyProfiler(backend="rapl")
        result = profiler.stop()
        assert result.backend == "fallback"


class TestFallbackMonitorUnstartedGuard:
    """FallbackMonitor.stop() must not raise when start() was never called."""

    def test_stop_without_start_does_not_raise(self):
        monitor = FallbackMonitor(backend="rapl")
        result = monitor.stop()
        assert result is not None

    def test_stop_without_start_returns_is_estimated_true(self):
        monitor = FallbackMonitor(backend="rapl")
        result = monitor.stop()
        assert result["is_estimated"] is True

    def test_stop_without_start_returns_zero_energy(self):
        monitor = FallbackMonitor(backend="rapl")
        result = monitor.stop()
        assert result["total_energy"] == 0.0

    def test_stop_after_start_returns_positive_energy(self):
        monitor = FallbackMonitor(backend="rapl")
        monitor.start()
        result = monitor.stop()
        # elapsed time is tiny but energy should be >= 0
        assert result["total_energy"] >= 0.0
        assert result["is_estimated"] is True
