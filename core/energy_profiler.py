"""Energy profiling using Perun"""
import logging
from typing import Optional
from .models import EnergyMetrics

logger = logging.getLogger(__name__)

class EnergyProfiler:
    """Wrapper around Perun for energy measurement"""
    
    def __init__(self, backend: str = 'rapl'):
        self.backend = backend
        self.monitor = None
        self._validate_backend()
        
    def _validate_backend(self):
        """Validate energy measurement backend availability"""
        if self.backend == 'rapl':
            try:
                with open('/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj', 'r') as f:
                    f.read()
                logger.info("RAPL backend available")
            except (FileNotFoundError, PermissionError):
                logger.warning("RAPL not available, energy measurements may be limited")
        elif self.backend == 'nvidia-smi':
            import subprocess
            try:
                subprocess.run(['nvidia-smi'], capture_output=True, check=True)
                logger.info("NVIDIA SMI backend available")
            except (FileNotFoundError, subprocess.CalledProcessError):
                logger.warning("NVIDIA SMI not available")
    
    def start(self):
        """Start energy monitoring"""
        try:
            import perun
            self.monitor = perun.monitor()
            self.monitor.start()
            logger.info("Energy monitoring started")
        except ImportError:
            logger.warning("Perun not installed, using fallback measurement")
            self.monitor = FallbackMonitor()
            self.monitor.start()
    
    def stop(self) -> EnergyMetrics:
        """Stop monitoring and return energy data"""
        if self.monitor is None:
            raise RuntimeError("Monitor not started")
        
        raw_data = self.monitor.stop()
        return self._parse_energy_data(raw_data)
    
    def _parse_energy_data(self, raw_data) -> EnergyMetrics:
        """Parse Perun output into structured metrics"""
        if isinstance(raw_data, dict):
            return EnergyMetrics(
                total_energy_j=raw_data.get('total_energy', 0.0),
                avg_power_w=raw_data.get('avg_power', 0.0),
                peak_power_w=raw_data.get('peak_power', 0.0),
                cpu_energy_j=raw_data.get('cpu_energy', 0.0),
                gpu_energy_j=raw_data.get('gpu_energy', 0.0),
                memory_energy_j=raw_data.get('memory_energy', 0.0)
            )
        return EnergyMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

class FallbackMonitor:
    """Fallback monitor when Perun is not available"""
    
    def __init__(self):
        self.start_time = None
    
    def start(self):
        import time
        self.start_time = time.time()
    
    def stop(self):
        import time
        duration = time.time() - self.start_time
        # Rough estimate: 100W average power
        estimated_energy = duration * 100.0
        return {
            'total_energy': estimated_energy,
            'avg_power': 100.0,
            'peak_power': 150.0,
            'cpu_energy': estimated_energy * 0.6,
            'gpu_energy': estimated_energy * 0.3,
            'memory_energy': estimated_energy * 0.1
        }
