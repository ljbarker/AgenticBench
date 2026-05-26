# Running AgenticBench on Linux (WSL or native)

## Why Linux matters for energy measurement

On Linux with an Intel CPU, AgenticBench can use **RAPL** (Running Average Power Limit) — a hardware energy counter built into the CPU that measures actual energy consumed by the CPU package. This gives hardware-accurate CPU energy measurements instead of the psutil estimation used on Windows.

On Windows, only GPU energy (via nvidia-smi) is hardware-measured. CPU energy is estimated from utilization × TDP.

## WSL2 setup (from Windows 11)

```bash
# Open WSL terminal
wsl

# Navigate to the project
cd /mnt/c/Users/Logan/OneDrive/Desktop/CS/Thesis/AgenticBench

# Check if RAPL is available
ls /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj
# If this file exists, RAPL is available

# Activate the Linux venv (already created)
source .venv_linux/bin/activate

# Install missing packages (crewai, litellm were added after the Linux venv was created)
pip install "crewai>=1.0.0" litellm --quiet

# Verify
python -c "import crewai, litellm; print('OK')"

# Run the full campaign with RAPL energy measurement
# Edit configs to use energy_backend: rapl first (see below)
python scripts/run_stratified_experiments.py \
  --db-path results/experiments_linux.db \
  --skip-baselines
```

## Updating configs for RAPL

The `macos_*.yaml` configs use `energy_backend: psutil`. For Linux runs, create a separate DB and override via environment or use the `--config` flag with Linux-specific configs.

Quickest approach — run with psutil on Linux too (for cross-platform comparison), then separately run with RAPL to get hardware-accurate numbers:

```bash
# Run 1: psutil (same as Windows, for direct comparison)
python scripts/run_stratified_experiments.py \
  --db-path results/experiments_linux_psutil.db

# Run 2: RAPL (hardware-accurate CPU energy)
# First update configs: sed -i 's/energy_backend: psutil/energy_backend: rapl/' configs/macos_*.yaml
python scripts/run_stratified_experiments.py \
  --db-path results/experiments_linux_rapl.db
```

## RAPL availability check

```python
from pathlib import Path
rapl = Path("/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj")
print("RAPL available:", rapl.exists())
```

Note: In WSL2, RAPL may not be accessible depending on the Windows version and WSL configuration. Native Linux always has RAPL on Intel CPUs.

## macOS setup

macOS does not have RAPL or nvidia-smi (unless using an eGPU). Energy measurement falls back to psutil CPU estimation only. GPU energy is not measured on Apple Silicon.

```bash
# macOS terminal
cd /path/to/AgenticBench
python3.12 -m venv .venv_macos
source .venv_macos/bin/activate
pip install -e .
pip install "crewai>=1.0.0" litellm

# Run campaign (Ollama must be running for local models)
python scripts/run_stratified_experiments.py \
  --db-path results/experiments_macos.db
```

Send the resulting `experiments_macos.db` file for analysis.
