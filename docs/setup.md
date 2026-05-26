# Setup Guide

This guide covers installing AgenticBench from scratch on Windows, macOS, and Linux.

---

## Requirements

| Requirement | Version | Notes |
|---|---|---|
| Python | **3.10 – 3.13** | 3.14+ is not supported (crewai constraint) |
| Git | any | for cloning the repo |
| Ollama | 0.1+ | only needed for local model experiments |
| NVIDIA GPU + drivers | optional | enables real GPU energy measurement via nvidia-smi |

---

## 1. Clone the repository

```bash
git clone https://github.com/ljbarker/AgenticBench.git
cd AgenticBench
```

---

## 2. Create a virtual environment

AgenticBench must run on **Python 3.10–3.13**. The `crewai` package does not support 3.14+.

### Windows

```powershell
# Check available Python versions
py -0

# Create venv on 3.12 (recommended)
py -3.12 -m venv .venv

# Activate
.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
# Check version
python3 --version

# Create venv
python3.12 -m venv .venv

# Activate
source .venv/bin/activate
```

---

## 3. Install dependencies

```bash
pip install --upgrade pip
pip install -e .
```

This installs all required packages (LangChain, AutoGen, CrewAI, litellm, datasets, perun, etc.) and registers the `agenticbench-run` and `agenticbench-analyze` CLI entry points.

> **Note:** `litellm` is required for CrewAI to communicate with Ollama and other custom/OpenAI-compatible endpoints. It is included in `requirements.txt` and installed automatically via `pip install -e .`.

To verify the install:

```bash
python -c "import crewai, langchain, autogen_agentchat, litellm; print('All frameworks OK')"
```

---

## 4. Configure API keys

Copy the example env file and fill in your key:

```bash
cp .env.example .env   # or create .env manually
```

`.env` contents:

```
OPENAI_API_KEY=your_key_here
```

The config loader automatically finds `.env` by walking up from the config file's directory. You never need to export the variable manually.

For the NRP Nautilus endpoint used in this thesis:

```
OPENAI_API_KEY=<your NRP key>
```

The `api_base` in the config files already points to `https://ellm.nrp-nautilus.io/v1`.

---

## 5. Download benchmark data

```bash
python scripts/download_data.py
```

This downloads all six benchmarks from HuggingFace into `data/`:

| Benchmark | Source | Records | Size |
|---|---|---|---|
| GSM8K | openai/gsm8k (main, test) | 1,319 | ~3 MB |
| MATH | EleutherAI/hendrycks_math (test) | 5,000 | ~12 MB |
| HumanEval | openai/openai_humaneval (test) | 164 | ~1 MB |
| MBPP | google-research-datasets/mbpp (test) | 500 | ~1 MB |
| HotpotQA | hotpotqa/hotpot_qa (distractor, validation) | 7,405 | ~50 MB |
| 2WikiMultihopQA | voidful/2WikiMultiHopQA (validation, 1k sample) | 1,000 | ~5 MB |

> **Note:** 2WikiMultihopQA is downloaded as a 1,000-record streaming sample to avoid the 682 MB full download and keep the Nautilus data-staging Job within its memory request.

---

## 6. Set up Ollama (local models only)

Install Ollama from [ollama.com](https://ollama.com), then pull the models used in the thesis:

```bash
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
```

Start the Ollama server (it must be running before any local experiment):

```bash
ollama serve
```

Verify it's reachable:

```bash
curl http://localhost:11434/v1/models
```

---

## 7. Verify the installation

Run the full test suite:

```bash
pytest tests/ -q
```

Expected output: `119 passed`.

Run a quick smoke test (no API key needed):

```bash
python scripts/run_experiments.py \
  --config configs/thesis_baseline_empty.yaml \
  --benchmark gsm8k \
  --framework baseline_empty \
  --data-path ./data
```

Expected output:

```
Experiment Summary
  Accuracy      : 0.000
  Total energy  : X.XX J [ESTIMATED ENERGY]
```

---

## Platform notes

### Windows

- Use PowerShell or Windows Terminal. CMD works but is not recommended.
- The venv activate script is `.venv\Scripts\Activate.ps1`.
- If you see `ExecutionPolicy` errors: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
- RAPL energy measurement is Linux-only; Windows uses psutil + nvidia-smi.

### macOS

- Use the system Python 3.12 from Homebrew (`brew install python@3.12`) or pyenv.
- RAPL is not available; energy uses psutil + (nvidia-smi if NVIDIA GPU present).
- Apple Silicon GPUs are not measured by nvidia-smi; energy is CPU+RAM estimate only.

### Linux (WSL or native)

- RAPL is available on Intel CPUs: `/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj`.
- Set `energy_backend: rapl` in configs for hardware-accurate CPU energy.
- GPU energy via nvidia-smi works on native Linux with NVIDIA drivers.
- In WSL2, nvidia-smi works if the Windows NVIDIA driver is installed (no separate Linux driver needed).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `crewai` install fails | You are on Python 3.14+. Rebuild venv with `py -3.12 -m venv .venv` |
| `ModuleNotFoundError: litellm` | Run `pip install litellm` or reinstall with `pip install -e .` |
| `ModuleNotFoundError: agenticbench` | Run `pip install -e .` from the project root |
| `OPENAI_API_KEY not set` | Create a `.env` file with `OPENAI_API_KEY=your_key` |
| Ollama connection refused | Run `ollama serve` in a separate terminal |
| `FileNotFoundError` for benchmark data | Run `python scripts/download_data.py` |
| Tests fail on Windows with Unicode errors | Ensure terminal is UTF-8: `chcp 65001` |
