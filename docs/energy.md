# Energy Measurement

AgenticBench measures energy consumption during every trial. This document explains how measurements are taken, what the numbers mean, and how to interpret the `is_estimated` flag.

---

## Measurement strategy

Backends are tried in priority order. On Linux GPU nodes, AgenticBench combines RAPL CPU package energy with `nvidia-smi` GPU power when both are available; this `rapl+nvidia-smi` path is the preferred mode for Nautilus GPU-local Ollama jobs because the benchmark and inference server run in the same GPU container.

```
┌─────────────────────────────────────────────────────────────────┐
│  Priority 1: RAPL sysfs (Linux, Intel CPUs only)               │
│  /sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj         │
│  → Hardware-accurate CPU energy counter                         │
│  → is_estimated = False                                         │
└─────────────────────────────────────────────────────────────────┘
         │ not available (non-Linux, AMD, no RAPL sysfs)
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Priority 2: psutil CPU% + nvidia-smi GPU polling              │
│  CPU energy  = utilisation% × TDP_estimate × duration          │
│  GPU energy  = nvidia-smi power.draw × duration (real watts)   │
│  RAM energy  = RAM_GB × 3 W/GB × duration                      │
│  → is_estimated = True (CPU/RAM estimated, GPU real)            │
└─────────────────────────────────────────────────────────────────┘
         │ nvidia-smi not available
         ▼
┌─────────────────────────────────────────────────────────────────┐
│  Priority 3: psutil CPU% only                                  │
│  CPU + RAM estimate, no GPU component                           │
│  → is_estimated = True                                          │
└─────────────────────────────────────────────────────────────────┘
```

---

## RAPL + nvidia-smi (Linux GPU nodes)

When `energy_backend: rapl` is requested and both `/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj` and `nvidia-smi` are available, AgenticBench records:

```
cpu_energy_j = RAPL package energy delta
gpu_energy_j = average nvidia-smi power.draw * duration
total_energy_j = cpu_energy_j + gpu_energy_j
backend = rapl+nvidia-smi
is_estimated = False
```

This is the preferred path for Nautilus `--local-mode gpu-job` experiments. In that mode, the Job starts Ollama and runs the benchmark in the same GPU container, so the GPU power samples correspond to the local model inference workload for that experiment cell.

---

## RAPL (Linux, Intel CPUs)

RAPL (Running Average Power Limit) is a hardware energy counter built into Intel CPUs since Sandy Bridge (2011). It measures actual energy consumed by the CPU package.

**How it works:**
1. Read `/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj` at trial start
2. Read again at trial end
3. `delta_uj = end - start` (handles 32-bit counter wrap-around)
4. `total_energy_j = delta_uj / 1_000_000`

**Accuracy:** Hardware-accurate for CPU. Does not include GPU or RAM.

**When available:** Linux only, Intel CPUs, requires read access to the sysfs file (usually available without root on modern kernels).

---

## psutil + nvidia-smi (cross-platform)

Used on Windows, macOS, and Linux systems without RAPL access.

**CPU energy estimation:**
```
TDP = min(cpu_cores × cpu_freq_GHz × 5W, 200W)   # heuristic
avg_cpu_power = avg_utilisation% × TDP + TDP × 0.15  # 15% idle baseline
cpu_energy_j = avg_cpu_power × duration_s
```

The TDP heuristic is conservative. Actual TDP varies by CPU model. The 15% idle baseline accounts for background CPU activity.

**GPU energy (real measurement):**
```
nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits
```

Polled every 0.5 seconds during the trial. GPU energy is the average power draw × duration. This is a **real hardware measurement**, not an estimate.

**RAM energy estimation:**
```
ram_energy_j = RAM_GB × 3 W/GB × duration_s
```

3 W/GB is a standard DDR4 rule of thumb.

**Total:**
```
total_energy_j = cpu_energy_j + gpu_energy_j + ram_energy_j
```

---

## Energy metrics stored per trial

| Field | Description |
|---|---|
| `total_energy_j` | Total energy (CPU + GPU + RAM) in joules |
| `avg_power_w` | Average power draw in watts |
| `peak_power_w` | Peak power draw in watts |
| `cpu_energy_j` | CPU component |
| `gpu_energy_j` | GPU component (0 if nvidia-smi unavailable) |
| `memory_energy_j` | RAM component |
| `backend` | Which backend was used (e.g. `psutil+nvidia-smi`) |
| `is_estimated` | True if any component is estimated |

---

## Interpreting `is_estimated`

The `is_estimated` flag is `True` whenever **any** energy component is estimated rather than hardware-measured.

For Nautilus GPU-local jobs on Linux nodes with both RAPL and NVIDIA power sensors, the combined `rapl+nvidia-smi` backend sets `is_estimated = False` because both CPU package and GPU energy are hardware-backed. RAM energy is not estimated in that path.

| Platform | CPU | GPU | RAM | `is_estimated` |
|---|---|---|---|---|
| Linux + Intel RAPL | hardware (RAPL) | — | — | False |
| Windows/macOS + NVIDIA GPU | estimated (psutil×TDP) | **hardware (nvidia-smi)** | estimated | True |
| Windows/macOS, no GPU | estimated (psutil×TDP) | — | estimated | True |
| Linux + NVIDIA GPU (no RAPL) | estimated (psutil×TDP) | **hardware (nvidia-smi)** | estimated | True |

**Important:** `is_estimated = True` does not mean all energy values are guesses. On a system with an NVIDIA GPU, the GPU power draw is a real hardware measurement from nvidia-smi. Only the CPU component is estimated. The flag is conservative — it is set to `True` if any component is estimated.

**For the Windows campaign:** GPU energy is hardware-accurate (nvidia-smi). CPU energy is estimated (psutil × TDP). Since GPU dominates during LLM inference (typically 80–95% utilization), the GPU measurement is the most important component and it is real.

---

## GPU utilization note

During LLM inference, GPU utilization typically peaks at 80–95%. The nvidia-smi polling captures this accurately. CPU utilization during inference is low (the GPU does the heavy lifting), so the CPU estimate is a small fraction of total energy.

For local models (Ollama), the GPU handles inference only when Ollama runs in the measured process/container. On Nautilus, `--local-mode gpu-job` starts Ollama inside the benchmark Job and captures that GPU draw. `--local-mode service` calls a separate shared Ollama Deployment, so the experiment Job's energy does not include the server GPU. For API models, the GPU on the client machine is idle; energy reflects only client-side overhead (HTTP, JSON parsing, framework orchestration), not server-side inference cost.

---

## Configuring the energy backend

```yaml
energy_backend: psutil    # recommended for cross-platform use
# energy_backend: rapl    # Linux + Intel only; falls back to psutil
# energy_backend: nvidia-smi  # GPU-only; rarely used directly
```

The backend setting is a hint. If the requested backend is unavailable, the profiler falls back to psutil automatically and logs a warning.

---

## Performance-energy ratio

The `performance_energy_ratio` metric is defined as:

```
performance_energy_ratio = avg_score / total_energy_j
```

Higher is better — it represents accuracy per joule. This is the primary metric for Pareto frontier analysis.
