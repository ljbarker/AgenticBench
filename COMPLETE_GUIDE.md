# 🎯 AgenticBench: Complete Setup & Next Steps Guide

## 📦 What Has Been Created

I've implemented the complete AgenticBench framework structure with 30+ files across 8 modules. Here's what you have:

### Core Implementation Files (✅ Complete)

```
AgenticBench/
├── core/                           # Core framework (5 files)
│   ├── __init__.py
│   ├── models.py                   # Data models & types
│   ├── benchmark_runner.py         # Main orchestrator
│   ├── energy_profiler.py          # Perun integration
│   ├── metrics_collector.py        # Metrics aggregation
│   └── result_analyzer.py          # Statistical analysis
│
├── frameworks/                     # Agent adapters (4 files)
│   ├── __init__.py
│   ├── base_adapter.py             # Abstract interface
│   ├── autogen_adapter.py          # AutoGen integration
│   └── langchain_adapter.py        # LangChain integration
│
├── benchmarks/                     # Benchmark suite (5 files)
│   ├── __init__.py
│   ├── base_benchmark.py           # Abstract benchmark
│   ├── hotpotqa.py                 # Multi-hop QA
│   ├── math.py                     # Math reasoning
│   └── humaneval.py                # Code generation
│
├── utils/                          # Utilities (4 files)
│   ├── __init__.py
│   ├── logging.py                  # Logging setup
│   ├── config.py                   # Config management
│   └── database.py                 # SQLite storage
│
├── analysis/                       # Analysis tools (2 files)
│   ├── __init__.py
│   └── visualization.py            # Plotting & viz
│
├── scripts/                        # Execution scripts (2 files)
│   ├── run_experiments.py          # Main runner
│   └── analyze_results.py          # Results analyzer
│
├── configs/                        # Configuration (1 file)
│   └── example_config.yaml         # Sample config
│
├── requirements.txt                # Python dependencies
├── setup.py                        # Package installer
├── README.md                       # Project overview
├── SETUP.md                        # Detailed setup guide
├── QUICKSTART.md                   # Quick start checklist
├── IMPLEMENTATION_SUMMARY.md       # Implementation details
└── .gitignore                      # Git ignore rules
```

**Total: 30+ files, ~3,500 lines of code**

---

## 🚀 IMMEDIATE NEXT STEPS (Priority Order)

### Step 1: Install Python Dependencies (15 min)

```bash
# Create and activate virtual environment
python -m venv agenticbench_env

# Windows:
agenticbench_env\Scripts\activate

# Linux/macOS:
source agenticbench_env/bin/activate

# Install all dependencies
pip install -r requirements.txt

# Verify installation
python -c "import core, frameworks, benchmarks; print('✓ All modules loaded')"
```

### Step 2: Download Benchmark Data (30-60 min)

#### HotpotQA (REQUIRED - Start Here)
```bash
mkdir -p data\hotpotqa
cd data\hotpotqa

# Download using PowerShell (Windows)
Invoke-WebRequest -Uri "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json" -OutFile "hotpotqa_test.json"

cd ..\..
```

**Alternative (if wget available):**
```bash
wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json -O data/hotpotqa/hotpotqa_test.json
```

**Size:** ~500MB  
**Time:** 10-20 minutes depending on connection

#### HumanEval (Quick Download)
```bash
mkdir -p data\humaneval
cd data\humaneval

# Download
Invoke-WebRequest -Uri "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz" -OutFile "HumanEval.jsonl.gz"

# Extract (requires 7-Zip or similar)
# Then rename to humaneval_test.jsonl

cd ..\..
```

**Size:** ~2MB  
**Time:** 1-2 minutes

#### MATH Dataset (Optional)
```bash
mkdir -p data\math
cd data\math
git clone https://github.com/hendrycks/math.git
cd ..\..
```

**Note:** Requires preprocessing script (not yet implemented)

### Step 3: Configure API Access (10 min)

#### Option A: OpenAI API (Recommended for Quick Start)

1. **Get API Key:**
   - Go to https://platform.openai.com/
   - Sign up / Log in
   - Navigate to API Keys
   - Create new secret key
   - Copy the key (starts with `sk-...`)

2. **Set Environment Variable:**
   ```bash
   # Windows (PowerShell)
   $env:OPENAI_API_KEY="sk-your-key-here"
   
   # Windows (CMD)
   set OPENAI_API_KEY=sk-your-key-here
   
   # Linux/macOS
   export OPENAI_API_KEY='sk-your-key-here'
   ```

3. **Create Config File:**
   ```bash
   copy configs\example_config.yaml configs\my_config.yaml
   ```
   
   Edit `configs\my_config.yaml`:
   ```yaml
   framework: autogen
   model: gpt-3.5-turbo  # Start with cheaper model
   temperature: 0.7
   max_iterations: 10
   timeout: 300
   num_trials: 1  # Start with 1 for testing
   energy_backend: rapl
   
   api_key: YOUR_API_KEY_HERE  # Or use environment variable
   
   tools:
     - wikipedia_search
     - wikipedia_lookup
   ```

#### Option B: Local Models (No API Costs, Requires GPU)

```bash
# Install vLLM
pip install vllm

# Update config to use local model
# model: meta-llama/Llama-2-7b-chat-hf
```

**Requirements:**
- NVIDIA GPU with 16GB+ VRAM for 7B models
- CUDA 11.8+ installed
- ~15GB disk space for model weights

### Step 4: Setup Energy Profiling (10 min)

#### Windows (Limited Support)
```bash
# Install Perun
pip install perun

# Will use fallback estimation
# For better measurements, install Intel Power Gadget:
# https://www.intel.com/content/www/us/en/developer/articles/tool/power-gadget.html
```

#### Linux (Best Support)
```bash
# Check RAPL availability
ls /sys/class/powercap/intel-rapl/

# Grant permissions
sudo chmod -R a+r /sys/class/powercap/intel-rapl/

# Install Perun
pip install perun
```

### Step 5: Run First Test (5 min)

```bash
# Quick test with minimal data
mkdir -p data\hotpotqa
echo [{"_id":"test1","question":"What is 2+2?","answer":"4","supporting_facts":[]}] > data\hotpotqa\hotpotqa_test.json

# Run experiment
python scripts\run_experiments.py --config configs\my_config.yaml --benchmark hotpotqa --framework autogen --data-path .\data
```

**Expected Output:**
```
INFO - Starting experiment: hotpotqa with autogen
INFO - Loaded 1 tasks
INFO - Starting trial 1/1
INFO - Experiment completed: HotpotQABenchmark_20260115_143022
INFO - Accuracy: 0.000
INFO - Total Energy: 150.23 J
INFO - Efficiency: 0.000000 acc/J
```

---

## 📊 DATA REQUIREMENTS SUMMARY

### Required Downloads

| Dataset | Size | Time | Priority | URL |
|---------|------|------|----------|-----|
| HotpotQA | 500MB | 10-20min | HIGH | http://curtis.ml.cmu.edu/datasets/hotpot/ |
| HumanEval | 2MB | 1-2min | MEDIUM | https://github.com/openai/human-eval |
| MATH | 200MB | 5-10min | LOW | https://github.com/hendrycks/math |

### Data Format Expected

**HotpotQA:** `data/hotpotqa/hotpotqa_test.json`
```json
[
  {
    "_id": "5a8b57f25542995d1e6f1371",
    "question": "What is the capital of France?",
    "answer": "Paris",
    "supporting_facts": [...]
  }
]
```

**HumanEval:** `data/humaneval/humaneval_test.jsonl`
```json
{"task_id": "HumanEval/0", "prompt": "def function():", "test": "assert ...", "entry_point": "function"}
```

**MATH:** `data/math/math_test.jsonl`
```json
{"id": "1", "problem": "Solve x+2=4", "solution": "x=2", "level": "1"}
```

---

## 🔧 EXTERNAL CODE TO DOWNLOAD (Optional)

### 1. SAILResearch Testing Patterns
```bash
mkdir external
cd external
git clone https://github.com/SAILResearch/replication-25-agent-testing.git
cd ..
```
**Purpose:** Reference for testing patterns and repository list  
**Size:** ~50MB  
**Required:** No (reference only)

### 2. Invariant Labs Testing Framework
```bash
cd external
git clone https://github.com/invariantlabs-ai/testing.git
pip install -e testing/
cd ..
```
**Purpose:** Trace API and assertion library  
**Size:** ~10MB  
**Required:** No (for advanced validation)

### 3. UIUC Agentic Benchmarks
```bash
cd external
git clone https://github.com/uiuc-kang-lab/agentic-benchmarks.git
cd ..
```
**Purpose:** ABC validation framework  
**Size:** ~100MB  
**Required:** No (for benchmark validation)

---

## 🤖 MODEL CONFIGURATION OPTIONS

### Cloud APIs (Easiest)

| Provider | Model | Cost/1K tokens | Speed | Quality |
|----------|-------|----------------|-------|---------|
| OpenAI | gpt-3.5-turbo | $0.0015 | Fast | Good |
| OpenAI | gpt-4 | $0.03 | Medium | Excellent |
| OpenAI | gpt-4-turbo | $0.01 | Fast | Excellent |
| Anthropic | claude-3-sonnet | $0.003 | Fast | Excellent |

**Setup:**
```yaml
# configs/my_config.yaml
model: gpt-3.5-turbo  # or gpt-4
api_key: YOUR_KEY_HERE
```

### Local Models (Free, Requires GPU)

| Model | Size | VRAM | Quality | Speed |
|-------|------|------|---------|-------|
| Llama-2-7B | 7B | 16GB | Good | Fast |
| Mistral-7B | 7B | 16GB | Very Good | Fast |
| CodeLlama-7B | 7B | 16GB | Good (code) | Fast |
| Llama-2-13B | 13B | 32GB | Very Good | Medium |
| Llama-2-70B | 70B | 80GB | Excellent | Slow |

**Setup:**
```bash
pip install vllm

# Config
model: meta-llama/Llama-2-7b-chat-hf
```

---

## 📦 PYTHON PACKAGES SUMMARY

### Core (Required)
```
python>=3.10
perun>=0.6.0          # Energy profiling
pydantic>=2.0.0       # Data validation
sqlalchemy>=2.0.0     # Database
pyyaml>=6.0           # Config files
```

### Agent Frameworks (Required)
```
pyautogen>=0.2.0      # Microsoft AutoGen
langchain>=0.1.0      # LangChain
langchain-openai>=0.0.5
```

### LLM Backends (Choose One)
```
# Option A: OpenAI API
openai>=1.0.0

# Option B: Local Models
transformers>=4.35.0
torch>=2.1.0
vllm>=0.2.0
```

### Data & Analysis (Required)
```
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scipy>=1.11.0
scikit-learn>=1.3.0
datasets>=2.14.0
```

### Testing (Optional)
```
pytest>=7.4.0
pytest-cov>=4.1.0
```

**Install All:**
```bash
pip install -r requirements.txt
```

---

## ⚙️ SYSTEM CONFIGURATION CHECKLIST

### Minimum System Requirements
- [ ] Python 3.10+ installed
- [ ] 8GB RAM available
- [ ] 50GB disk space
- [ ] Internet connection (for API/downloads)

### Recommended System Requirements
- [ ] Python 3.10+
- [ ] 16GB+ RAM
- [ ] 200GB SSD
- [ ] NVIDIA GPU with 16GB+ VRAM (for local models)
- [ ] Linux OS (for best energy profiling)

### Software Configuration
- [ ] Virtual environment created
- [ ] Dependencies installed
- [ ] API key configured
- [ ] Energy profiling setup
- [ ] Data downloaded

---

## 🎯 TESTING YOUR SETUP

### Quick Verification Script

Create `test_setup.py`:
```python
#!/usr/bin/env python
"""Verify AgenticBench setup"""

print("Testing AgenticBench setup...")

# Test 1: Module imports
try:
    import core
    import frameworks
    import benchmarks
    import utils
    import analysis
    print("✓ All modules imported successfully")
except ImportError as e:
    print(f"✗ Import error: {e}")
    exit(1)

# Test 2: Dependencies
try:
    import torch
    import numpy
    import pandas
    import matplotlib
    print("✓ All dependencies available")
except ImportError as e:
    print(f"✗ Missing dependency: {e}")
    exit(1)

# Test 3: Energy profiler
try:
    from core.energy_profiler import EnergyProfiler
    profiler = EnergyProfiler()
    print("✓ Energy profiler initialized")
except Exception as e:
    print(f"⚠ Energy profiler warning: {e}")

# Test 4: Data files
import os
if os.path.exists('data/hotpotqa/hotpotqa_test.json'):
    print("✓ HotpotQA data found")
else:
    print("⚠ HotpotQA data not found")

if os.path.exists('data/humaneval/humaneval_test.jsonl'):
    print("✓ HumanEval data found")
else:
    print("⚠ HumanEval data not found")

# Test 5: Config file
if os.path.exists('configs/my_config.yaml'):
    print("✓ Config file found")
else:
    print("⚠ Config file not found (copy from example_config.yaml)")

print("\nSetup verification complete!")
```

Run it:
```bash
python test_setup.py
```

---

## 📈 EXPECTED WORKFLOW

### 1. Initial Setup (One-time, 2-3 hours)
- Install dependencies
- Download datasets
- Configure API keys
- Test basic functionality

### 2. Run Experiments (Per experiment, 10-60 min)
```bash
python scripts/run_experiments.py \
    --config configs/my_config.yaml \
    --benchmark hotpotqa \
    --framework autogen \
    --data-path ./data
```

### 3. Analyze Results (5-10 min)
```bash
python scripts/analyze_results.py \
    --db-path results/experiments.db \
    --output-dir results/plots
```

### 4. Compare & Iterate
- Try different models
- Compare frameworks (autogen vs langchain)
- Analyze performance-energy trade-offs
- Generate visualizations

---

## 🐛 TROUBLESHOOTING GUIDE

### Issue: "Module not found"
```bash
pip install -r requirements.txt
```

### Issue: "OPENAI_API_KEY not set"
```bash
# Windows
$env:OPENAI_API_KEY="sk-..."

# Linux/macOS
export OPENAI_API_KEY='sk-...'
```

### Issue: "Data file not found"
- Verify file path matches expected location
- Check file was downloaded completely
- Ensure correct filename (case-sensitive on Linux)

### Issue: "CUDA out of memory"
- Use smaller model (7B instead of 13B/70B)
- Reduce batch size
- Close other GPU applications

### Issue: "Energy profiling not working"
- On Windows: Expected, will use fallback
- On Linux: Check RAPL permissions
- Verify Perun installed: `pip show perun`

---

## 📚 DOCUMENTATION FILES

| File | Purpose | When to Read |
|------|---------|--------------|
| `README.md` | Project overview | First |
| `QUICKSTART.md` | Quick setup checklist | Setup phase |
| `SETUP.md` | Detailed setup guide | During setup |
| `IMPLEMENTATION_SUMMARY.md` | What's implemented | Development |
| `IMPLEMENTATIONPLAN.md` | Original design doc | Reference |
| `THIS_FILE.md` | Complete guide | Now! |

---

## ✅ SUCCESS CRITERIA

Your setup is complete when:

1. ✓ `python test_setup.py` passes all checks
2. ✓ Can run `scripts/run_experiments.py` without errors
3. ✓ Results appear in `results/experiments.db`
4. ✓ Energy measurements are non-zero
5. ✓ Can generate plots with `scripts/analyze_results.py`

---

## 🎓 LEARNING PATH

### Week 1: Setup & Familiarization
- Complete setup checklist
- Run first experiment
- Understand data flow
- Read documentation

### Week 2: Experimentation
- Test different models
- Compare frameworks
- Analyze results
- Generate visualizations

### Week 3: Customization
- Implement custom benchmarks
- Add new tools
- Improve energy profiling
- Write tests

### Week 4: Analysis & Writing
- Run comprehensive experiments
- Statistical analysis
- Generate publication plots
- Write thesis sections

---

## 📞 SUPPORT & RESOURCES

### Documentation
- Implementation Plan: `IMPLEMENTATIONPLAN.md`
- Setup Guide: `SETUP.md`
- Quick Start: `QUICKSTART.md`

### External Resources
- Perun: https://github.com/Helmholtz-AI-Energy/perun
- AutoGen: https://microsoft.github.io/autogen/
- LangChain: https://python.langchain.com/

### Contact
- Author: Logan Barker (lbarker@calpoly.edu)
- Advisor: Dr. Franz Kurfess (fkurfess@calpoly.edu)

---

## 🚀 YOU'RE READY TO START!

Follow the steps in order:
1. ✅ Install Python dependencies (15 min)
2. ✅ Download HotpotQA data (20 min)
3. ✅ Configure OpenAI API (10 min)
4. ✅ Run first test (5 min)
5. ✅ Verify results (5 min)

**Total time to first working experiment: ~1 hour**

Good luck with your thesis! 🎓
