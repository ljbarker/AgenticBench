# AgenticBench Quick Start Checklist

Use this checklist to get AgenticBench up and running quickly.

## ☐ Phase 1: Environment Setup (30 minutes)

### Python Environment
- [ ] Install Python 3.10+ (`python --version`)
- [ ] Create virtual environment (`python -m venv agenticbench_env`)
- [ ] Activate environment (`source agenticbench_env/bin/activate` or `agenticbench_env\Scripts\activate`)
- [ ] Install dependencies (`pip install -r requirements.txt`)
- [ ] Verify installation (`python -c "import core, frameworks, benchmarks"`)

### GPU Setup (Optional)
- [ ] Install CUDA 11.8+ (`nvidia-smi`)
- [ ] Install PyTorch with CUDA (`pip install torch --index-url https://download.pytorch.org/whl/cu118`)
- [ ] Verify GPU access (`python -c "import torch; print(torch.cuda.is_available())"`)

## ☐ Phase 2: Data Downloads (1-2 hours)

### HotpotQA (Required for basic testing)
```bash
mkdir -p data/hotpotqa && cd data/hotpotqa
wget http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json
mv hotpot_dev_distractor_v1.json hotpotqa_test.json
cd ../..
```
- [ ] Downloaded HotpotQA (~500MB)
- [ ] Verified file exists: `data/hotpotqa/hotpotqa_test.json`

### HumanEval (Quick download)
```bash
mkdir -p data/humaneval && cd data/humaneval
wget https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz
gunzip HumanEval.jsonl.gz && mv HumanEval.jsonl humaneval_test.jsonl
cd ../..
```
- [ ] Downloaded HumanEval (~2MB)
- [ ] Verified file exists: `data/humaneval/humaneval_test.jsonl`

### MATH (Optional, requires preprocessing)
```bash
mkdir -p data/math && cd data/math
git clone https://github.com/hendrycks/math.git
cd ../..
```
- [ ] Downloaded MATH dataset (~200MB)
- [ ] Created preprocessing script (TODO)

## ☐ Phase 3: Model Configuration (15 minutes)

### Option A: OpenAI API (Easiest)
- [ ] Sign up at https://platform.openai.com/
- [ ] Create API key
- [ ] Set environment variable: `export OPENAI_API_KEY='sk-...'`
- [ ] Copy config: `cp configs/example_config.yaml configs/my_config.yaml`
- [ ] Edit `configs/my_config.yaml` with your API key

### Option B: Local Models (No API costs)
- [ ] Install vLLM: `pip install vllm`
- [ ] Choose model (e.g., `meta-llama/Llama-2-7b-chat-hf`)
- [ ] Update config with model path
- [ ] Verify GPU memory (16GB+ for 7B models)

## ☐ Phase 4: Energy Profiling Setup (10 minutes)

### Linux (Recommended)
- [ ] Check RAPL: `ls /sys/class/powercap/intel-rapl/`
- [ ] Grant permissions: `sudo chmod -R a+r /sys/class/powercap/intel-rapl/`
- [ ] Install Perun: `pip install perun`
- [ ] Test: `python -c "from core.energy_profiler import EnergyProfiler; print('OK')"`

### Windows/macOS
- [ ] Install Perun: `pip install perun`
- [ ] Note: Will use fallback estimation
- [ ] Optional: Install Intel Power Gadget

### NVIDIA GPU
- [ ] Verify nvidia-smi: `nvidia-smi`
- [ ] Install bindings: `pip install nvidia-ml-py3`

## ☐ Phase 5: First Test Run (5 minutes)

### Quick Test
```bash
# Create minimal test data
mkdir -p data/hotpotqa
echo '[{"_id":"test1","question":"What is 2+2?","answer":"4","supporting_facts":[]}]' > data/hotpotqa/hotpotqa_test.json

# Run experiment
python scripts/run_experiments.py \
    --config configs/my_config.yaml \
    --benchmark hotpotqa \
    --framework autogen \
    --data-path ./data
```

- [ ] Script runs without errors
- [ ] Results saved to `results/experiments.db`
- [ ] Log file created: `results/experiment.log`
- [ ] Energy measurements recorded (non-zero)

## ☐ Phase 6: Verification (5 minutes)

### Check Results
- [ ] Database exists: `ls results/experiments.db`
- [ ] View results: `python scripts/analyze_results.py`
- [ ] Check logs: `cat results/experiment.log`

### Verify Metrics
- [ ] Accuracy value between 0-1
- [ ] Energy value > 0 (Joules)
- [ ] Latency value > 0 (seconds)
- [ ] No error messages in logs

## ☐ Phase 7: External Dependencies (Optional, 30 minutes)

### Research Code Repositories
```bash
mkdir -p external && cd external

# SAILResearch testing patterns
git clone https://github.com/SAILResearch/replication-25-agent-testing.git

# Invariant Labs testing framework
git clone https://github.com/invariantlabs-ai/testing.git
pip install -e testing/

# UIUC agentic benchmarks
git clone https://github.com/uiuc-kang-lab/agentic-benchmarks.git

cd ..
```

- [ ] Cloned SAILResearch repo
- [ ] Cloned and installed Invariant Labs testing
- [ ] Cloned UIUC agentic benchmarks

## 🎉 You're Ready!

Once all checkboxes are complete, you can:

1. **Run full experiments:**
   ```bash
   python scripts/run_experiments.py \
       --config configs/my_config.yaml \
       --benchmark hotpotqa \
       --framework autogen \
       --data-path ./data
   ```

2. **Analyze results:**
   ```bash
   python scripts/analyze_results.py \
       --db-path results/experiments.db \
       --output-dir results/plots
   ```

3. **Compare frameworks:**
   - Run with `--framework autogen`
   - Run with `--framework langchain`
   - Compare results in database

## 📋 Common Issues & Solutions

### Issue: "Module not found"
**Solution:** `pip install -r requirements.txt`

### Issue: "RAPL permission denied"
**Solution:** `sudo chmod -R a+r /sys/class/powercap/intel-rapl/`

### Issue: "CUDA out of memory"
**Solution:** Use smaller model or reduce batch size

### Issue: "API rate limit"
**Solution:** Add delays or use local models

### Issue: "Data file not found"
**Solution:** Verify data downloaded to correct path

## 📚 Next Steps

After completing setup:

1. **Read Documentation:**
   - [ ] `SETUP.md` - Detailed setup guide
   - [ ] `IMPLEMENTATION_SUMMARY.md` - What's implemented
   - [ ] `README.md` - Project overview

2. **Customize Configuration:**
   - [ ] Adjust temperature, max_iterations
   - [ ] Add/remove tools
   - [ ] Configure energy backend

3. **Run Experiments:**
   - [ ] Test different models
   - [ ] Compare frameworks
   - [ ] Analyze trade-offs

4. **Contribute:**
   - [ ] Implement missing features
   - [ ] Add new benchmarks
   - [ ] Write tests
   - [ ] Improve documentation

## ⏱️ Estimated Time

- **Minimum Setup** (OpenAI API + HotpotQA): ~1 hour
- **Full Setup** (All datasets + local models): ~3-4 hours
- **With External Dependencies**: ~4-5 hours

## 🆘 Need Help?

- Check `SETUP.md` for detailed instructions
- Review `IMPLEMENTATION_SUMMARY.md` for known issues
- Contact: lbarker@calpoly.edu

---

**Pro Tip:** Start with OpenAI API and HotpotQA for quickest results, then expand to other benchmarks and local models.
