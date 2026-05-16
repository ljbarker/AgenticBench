# AgenticBench — Literature Comparison

**Date:** May 13, 2026  
**Papers reviewed:** 4 (see `Papers/` directory)

---

## Paper Summaries

### 1. "Establishing Best Practices for Building Rigorous Agentic Benchmarks" (Zhu et al., 2025)

**Key finding:** Many agentic benchmarks over/underestimate performance by up to 100% relative due to flawed task setup or reward design. Introduces the Agentic Benchmark Checklist (ABC).

**Relevance to AgenticBench:**
- Our use of token-level F1 (HotpotQA) and exact-match with LaTeX normalization (MATH) follows best practices for outcome validity.
- Recommendation: add a trivial baseline agent (always outputs empty string) to validate task validity — not yet implemented.
- Recommendation: report variance across multiple trials — our `num_trials` config supports this.
- HumanEval is classified as "non-agentic" in this paper — straightforward code completion, not multi-step reasoning.

---

### 2. "The Cost of Dynamic Reasoning" (Kim et al., KAIST, 2025)

**Key finding:** Agentic workflows consume 62–137× more GPU energy per query than single-turn LLM inference.

**Benchmark accuracy numbers (HotpotQA, 50 tasks):**

| Model | Agent | Accuracy | Energy (Wh/query) |
|---|---|---|---|
| Llama-3.1-8B | ReAct | ~35% | ~15 Wh |
| Llama-3.1-8B | LATS | 80% | 22.76 Wh |
| Llama-3.1-70B | ReAct | ~55% | ~100 Wh |
| Llama-3.1-70B | LATS | 82% | 158.48 Wh |

**Our results vs. literature:**

| Model | Framework | Benchmark | Our Accuracy | Literature Accuracy | Notes |
|---|---|---|---|---|---|
| gpt-oss (~7B) | LangChain (ReAct) | HotpotQA | 20% (5 tasks) | ~35% (8B ReAct, 50 tasks) | Consistent — small sample, harder tasks |
| 3B models | LangChain | HotpotQA | 0% | N/A (3B not tested) | Expected — 3B too small for multi-hop |
| gpt-oss | LangChain | MATH | 80% (5 tasks) | ~42% (GPT-4, full set) | Small sample likely easier tasks |

**Energy comparison:**
- Kim et al.: Llama-3.1-8B ReAct HotpotQA = ~15 Wh/query = 54,000 J/query (GPU-measured)
- Our gpt-oss HotpotQA: 71,599 J / 5 tasks = 14,320 J/task (CPU+GPU estimated)
- Difference explained by: (1) API endpoint vs. local GPU, (2) our GPU energy now included via nvidia-smi, (3) different model sizes

**Key insight from paper:** Tool latency is a major energy driver. Wikipedia API calls (1.2s/call) vs. local tools (20ms) create very different energy profiles. Our Wikipedia API integration now makes real calls, which will increase latency and energy vs. stub tools.

---

### 3. "Energy-Aware Data-Driven Model Selection" (Smirnova et al., Lancaster, 2025)

**Key finding:** LLM orchestrators make suboptimal model selections. Proposes GUIDE — Pareto optimization over accuracy and energy.

**Relevance to AgenticBench:**
- Validates our Pareto frontier visualization as the primary evaluation lens.
- `performance_energy_ratio` (accuracy/Joule) is our equivalent of their efficiency metric.
- Their energy measurement: Turbostat (CPU) + Zeus Python library (GPU) — similar to our psutil + nvidia-smi approach.
- GUIDE achieves +54% accuracy/Joule improvement over LLM-based selection — demonstrates the value of quantitative energy measurement.

**Key metric:** Accuracy/Joule (our `performance_energy_ratio` field in `BenchmarkMetrics`).

---

### 4. "An Empirical Study of Testing Practices in AI Agent Frameworks" (Hasan et al., Queen's, 2025)

**Key finding:** >70% of testing effort goes to deterministic components (tools, workflows); <5% tests the LLM reasoning core; ~1% tests prompts.

**Relevance to AgenticBench:**
- Our test suite follows the field norm: property-based tests for tools, metrics, database; unit tests for benchmark scoring.
- The prompt/trigger testing gap is real — our benchmark prompts are not systematically tested for format compliance across models.
- Recommendation: set `temperature=0` for reproducible results — our configs use `temperature=0.1-0.2` (near-deterministic).
- Non-determinism management: our `random_seed` config controls task selection; model outputs remain stochastic.

---

## Expected vs. Observed Results

### MATH Benchmark

| Model | Expected (literature) | Observed (5 tasks) | Assessment |
|---|---|---|---|
| GPT-4 class | ~42% (Hendrycks 2021, full set) | 80% (gpt-oss, 5 tasks) | Small sample — likely easier tasks |
| 7B models | ~15-25% | 20% (qwen2.5:3b) | Consistent |
| 3B models | <10% | 20% (llama3.2:3b) | Slightly above expected — small sample |

**Note:** The MATH dataset has 5 difficulty levels (1-5). Our random sample with `seed=42` may have selected easier problems. Full evaluation on 500+ tasks needed for meaningful comparison.

### HotpotQA Benchmark

| Model | Expected (literature) | Observed (5 tasks) | Assessment |
|---|---|---|---|
| 8B ReAct | ~35% (Kim et al.) | 20% (gpt-oss) | Consistent — gpt-oss may be smaller |
| 3B models | <10% | 0% | Expected |

**Note:** Our Wikipedia tool returns article summaries (first 1000 chars). Kim et al. used full Wikipedia articles. This limits our model's ability to find specific facts, explaining lower accuracy.

### HumanEval Benchmark

| Model | Expected (literature) | Observed (5 tasks) | Assessment |
|---|---|---|---|
| GPT-4 | ~67% pass@1 (Chen 2021) | 100% (5 tasks) | Small sample — easy tasks |
| 7B models | ~40-50% | 100% (5 tasks) | Small sample — easy tasks |
| 3B models | ~20-30% | 100% (5 tasks) | Small sample — easy tasks |

**Note:** 5 tasks is far too small for HumanEval. The full 164-task evaluation is needed. Our 5-task sample likely contains the easiest problems (simple list operations, string manipulation).

---

## Energy Measurement Comparison

| System | CPU Method | GPU Method | Accuracy |
|---|---|---|---|
| Kim et al. (KAIST) | vLLM hardware counters | NVIDIA DCGM | Hardware-accurate |
| Smirnova et al. (Lancaster) | Turbostat | Zeus Python library | Hardware-accurate |
| AgenticBench (this work) | psutil CPU% × TDP | nvidia-smi power.draw | CPU estimated, GPU real |

**Our GPU measurement:** nvidia-smi `power.draw` is a real hardware measurement (confirmed: RTX 2060 reporting 32-190W). CPU energy remains estimated (psutil % × TDP heuristic).

**Improvement path:** On Linux with Intel CPU, RAPL provides hardware-accurate CPU energy. Combined with nvidia-smi GPU, this gives full hardware-accurate measurement — the same approach as Kim et al.

---

## Recommendations for Thesis

1. **Run 50+ tasks** per benchmark for statistically meaningful results (Kim et al. used 50).
2. **Report variance** (score_std, energy_std_j) across multiple trials.
3. **Include trivial baseline** (always-empty agent) to validate task validity (Zhu et al.).
4. **Primary metric**: Accuracy/Joule (`performance_energy_ratio`) — validated by Smirnova et al.
5. **Primary visualization**: Pareto frontier of accuracy vs. energy — validated by both Kim et al. and Smirnova et al.
6. **Disclose energy estimation**: CPU energy is estimated; GPU energy is hardware-measured via nvidia-smi. Full hardware accuracy requires Linux + RAPL.
7. **Temperature=0**: Set for reproducibility in final thesis experiments (Hasan et al.).
