# AgenticBench Setup Guide

This document provides detailed instructions for setting up AgenticBench, including data downloads, dependencies, model configuration, and system requirements.

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Python Environment Setup](#python-environment-setup)
3. [Data Downloads](#data-downloads)
4. [Model Configuration](#model-configuration)
5. [Energy Profiling Setup](#energy-profiling-setup)
6. [External Code Dependencies](#external-code-dependencies)
7. [Verification](#verification)

---

## 1. System Requirements

### Hardware Requirements

**Minimum (Development & Testing):**
- CPU: Intel Core i7 or AMD Ryzen 7 (with RAPL support for energy measurement)
- RAM: 16GB
- Storage: 100GB SSD
- GPU: Optional, but recommended (NVIDIA GPU with CUDA support)

**Recommended (Full Experiments):**
- CPU: Intel Xeon or AMD EPYC with RAPL support
- RAM: 64GB+ (128GB for large models)
- Storage: 500GB+ NVMe SSD
- GPU: NVIDIA A100 40GB or equivalent

### Operating System

- **Linux**: Ubuntu 20.04+ (recommended for Perun energy profiling)
- **Windows**: Windows 10/11 (limited energy profiling support)
- **macOS**: macOS 11+ (limited energy profiling support)

### Software Prerequisites

- Python 3.10 or higher
- Git
- CUDA 11.8+ (if using GPU)
- Docker (optional, for isolated environments)

---

## 2. Python Environment Setup

### Step 1: Create Virtual Environment

```bash
# Using venv
python -m venv agenticbench_env
source agenticbench_env/bin/activate  # Linux/macOS
# OR
agenticbench_env\Scripts\activate  # Windows

# Using conda (alternative)
conda create -n agenticbench python=3.10
conda activate agenticbench
```

### Step 2: Install Dependencies

```bash
# Install core dependencies
pip install -r requirements.txt

# Install PyTorch with CUDA support (if using GPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install Perun for energy profiling
pip install perun
```

### Step 3: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import autogen; print('AutoGen installed')"
python -c "import langchain; print('LangChain installed')"
```

---

## 3. Data Downloads

### HotpotQA Dataset

**Source:** https://hotpotqa.github.io/

```bash
# Create data directory
mkdir -p data/hotpotqa

# Download HotpotQA dataset
cd data/hotpotqa
wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_train_v1.1.json
wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json

# Rename for consistency
mv hotpot_dev_distractor_v1.json hotpotqa_test.json
mv hotpot_train_v1.1.json hotpotqa_train.json
cd ../..
```

**Dataset Size:** ~500MB  
**Format:** JSON with question, answer, and supporting facts

### MATH Dataset

**Source:** https://github.com/hendrycks/math

```bash
# Create data directory
mkdir -p data/math

# Clone MATH dataset
cd data/math
git clone https://github.com/hendrycks/math.git
cd math

# Convert to JSONL format (you'll need to write a conversion script)
# The dataset comes in LaTeX format, needs preprocessing
cd ../../..
```

**Dataset Size:** ~200MB  
**Format:** LaTeX problems with solutions

**Preprocessing Required:** Convert LaTeX to plain text format

### HumanEval Dataset

**Source:** https://github.com/openai/human-eval

```bash
# Create data directory
mkdir -p data/humaneval

# Download HumanEval
cd data/humaneval
wget https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz
gunzip HumanEval.jsonl.gz
mv HumanEval.jsonl humaneval_test.jsonl
cd ../..
```

**Dataset Size:** ~2MB  
**Format:** JSONL with function signatures and test cases

### WebShop Dataset (Optional)

**Source:** https://github.com/princeton-nlp/WebShop

```bash
mkdir -p data/webshop
cd data/webshop
# Follow instructions at: https://github.com/princeton-nlp/WebShop
# Requires setting up WebShop environment
cd ../..
```

**Note:** WebShop requires additional setup including a web server

---

## 4. Model Configuration

### OpenAI API Setup

1. **Get API Key:**
   - Sign up at https://platform.openai.com/
   - Navigate to API Keys section
   - Create new secret key

2. **Configure API Key:**

```bash
# Option 1: Environment variable
export OPENAI_API_KEY='your-api-key-here'

# Option 2: In config file
cp configs/example_config.yaml configs/my_config.yaml
# Edit my_config.yaml and add your API key
```

3. **Supported Models:**
   - GPT-4: `gpt-4` (recommended for best performance)
   - GPT-4 Turbo: `gpt-4-turbo-preview`
   - GPT-3.5: `gpt-3.5-turbo` (faster, cheaper)

### Local Model Setup (Alternative)

For running models locally without API costs:

```bash
# Install vLLM for efficient inference
pip install vllm

# Download a model (example: Llama-2-7B)
# Models will be cached in ~/.cache/huggingface/
```

**Recommended Local Models:**
- Llama-2-7B-chat: `meta-llama/Llama-2-7b-chat-hf`
- Mistral-7B: `mistralai/Mistral-7B-Instruct-v0.1`
- CodeLlama-7B: `codellama/CodeLlama-7b-Instruct-hf`

**Note:** Local models require significant GPU memory (16GB+ for 7B models)

### Model Configuration File

Edit `configs/my_config.yaml`:

```yaml
framework: autogen  # or langchain
model: gpt-4  # or local model path
temperature: 0.7
max_iterations: 10
timeout: 300
num_trials: 3
energy_backend: rapl

api_key: YOUR_API_KEY_HERE  # or set via environment variable

tools:
  - wikipedia_search
  - wikipedia_lookup
  - python_calculator
```

---

## 5. Energy Profiling Setup

### Linux (RAPL - Recommended)

**Check RAPL Availability:**

```bash
# Check if RAPL is available
ls /sys/class/powercap/intel-rapl/

# If available, you should see directories like intel-rapl:0
```

**Grant Permissions:**

```bash
# Option 1: Run with sudo (not recommended for production)
sudo python scripts/run_experiments.py ...

# Option 2: Grant read permissions (recommended)
sudo chmod -R a+r /sys/class/powercap/intel-rapl/
```

**Install Perun:**

```bash
pip install perun

# Verify installation
perun --version
```

### NVIDIA GPU Energy Monitoring

**Install NVIDIA Management Library:**

```bash
# Usually comes with NVIDIA drivers
nvidia-smi

# Install Python bindings
pip install nvidia-ml-py3
```

### Windows/macOS (Limited Support)

Energy profiling on Windows/macOS is limited. The framework will use fallback estimation:

```bash
# Framework will automatically detect and use fallback
# Estimates based on typical power consumption
```

**Alternative:** Use Intel Power Gadget (Windows/macOS)
- Download: https://www.intel.com/content/www/us/en/developer/articles/tool/power-gadget.html

---

## 6. External Code Dependencies

### From Research Repositories

#### 1. SAILResearch/replication-25-agent-testing

**Purpose:** Test application repository list and testing patterns

```bash
mkdir -p external/sail-research
cd external/sail-research
git clone https://github.com/SAILResearch/replication-25-agent-testing.git
cd ../..
```

**Files Needed:**
- `data/repositories.csv` - List of 225+ agent repositories
- Test categorization framework

#### 2. invariantlabs-ai/testing

**Purpose:** Trace API and assertion library

```bash
mkdir -p external/invariant-labs
cd external/invariant-labs
git clone https://github.com/invariantlabs-ai/testing.git
cd ../..

# Install as package
pip install -e external/invariant-labs/testing
```

**Usage:** Import in validation code:
```python
from invariant_testing.testing import Trace, assert_equals
```

#### 3. uiuc-kang-lab/agentic-benchmarks

**Purpose:** ABC (Agentic Benchmark Checklist) validation

```bash
mkdir -p external/uiuc-kang-lab
cd external/uiuc-kang-lab
git clone https://github.com/uiuc-kang-lab/agentic-benchmarks.git
cd ../..
```

**Files Needed:**
- Benchmark validation framework
- Task validity assessment tools

---

## 7. Verification

### Run Test Suite

```bash
# Run unit tests
pytest tests/unit/ -v

# Run integration tests (requires API key)
pytest tests/integration/ -v
```

### Run Sample Experiment

```bash
# Create a small test dataset
mkdir -p data/hotpotqa
echo '[{"_id": "test1", "question": "What is 2+2?", "answer": "4"}]' > data/hotpotqa/hotpotqa_test.json

# Run experiment
python scripts/run_experiments.py \
    --config configs/my_config.yaml \
    --benchmark hotpotqa \
    --framework autogen \
    --data-path ./data
```

### Verify Energy Profiling

```bash
# Test energy profiling
python -c "
from core.energy_profiler import EnergyProfiler
import time

profiler = EnergyProfiler()
profiler.start()
time.sleep(2)
metrics = profiler.stop()
print(f'Energy consumed: {metrics.total_energy_j:.2f} J')
print(f'Average power: {metrics.avg_power_w:.2f} W')
"
```

---

## Troubleshooting

### Issue: RAPL Permission Denied

**Solution:**
```bash
sudo chmod -R a+r /sys/class/powercap/intel-rapl/
```

### Issue: CUDA Out of Memory

**Solution:**
- Use smaller models (7B instead of 70B)
- Reduce batch size
- Use model quantization (8-bit or 4-bit)

### Issue: API Rate Limits

**Solution:**
- Add delays between requests
- Use exponential backoff
- Consider local models

### Issue: Missing Dependencies

**Solution:**
```bash
pip install --upgrade -r requirements.txt
```

---

## Next Steps

1. **Configure your experiment:** Edit `configs/my_config.yaml`
2. **Download datasets:** Follow Section 3
3. **Run first experiment:** Use the sample command in Section 7
4. **Analyze results:** Use `scripts/analyze_results.py`
5. **Generate visualizations:** Results saved in `results/plots/`

---

## Additional Resources

- **Perun Documentation:** https://github.com/Helmholtz-AI-Energy/perun
- **AutoGen Documentation:** https://microsoft.github.io/autogen/
- **LangChain Documentation:** https://python.langchain.com/
- **HotpotQA Paper:** https://arxiv.org/abs/1809.09600
- **MATH Dataset Paper:** https://arxiv.org/abs/2103.03874
- **HumanEval Paper:** https://arxiv.org/abs/2107.03374

---

## Support

For issues and questions:
- Open an issue on GitHub
- Contact: lbarker@calpoly.edu
- Advisor: Dr. Franz Kurfess (fkurfess@calpoly.edu)
