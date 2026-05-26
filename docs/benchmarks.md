# Benchmarks

AgenticBench includes six benchmarks covering mathematical reasoning, code generation, and multi-hop question answering.

---

## Benchmark matrix

| Name | Key | Domain | Metric | Answer type | Tools used |
|---|---|---|---|---|---|
| GSM8K | `gsm8k` | Grade-school math | Exact numeric match | Integer | `python_calculator` |
| MATH | `math` | Competition math | Normalized symbolic match | LaTeX expression | `python_calculator` |
| HumanEval | `humaneval` | Code generation | Pass@1 (exec tests) | Python function | — |
| MBPP | `mbpp` | Code generation | Pass@1 (exec asserts) | Python function | — |
| HotpotQA | `hotpotqa` | Multi-hop QA | Token F1 + exact match | Short phrase | `wikipedia_search`, `wikipedia_lookup` |
| 2WikiMultihopQA | `2wikimultihop` | Multi-hop QA | Token F1 + exact match | Short phrase | `wikipedia_search`, `wikipedia_lookup` |

---

## GSM8K

**Source:** Cobbe et al. (2021) — 8,500 grade-school math word problems  
**Data file:** `data/gsm8k/gsm8k_test.jsonl`  
**Records used:** 1,319 (full test split)

Each problem requires 2–8 arithmetic reasoning steps. Ground truth is always an integer extracted from the `#### <answer>` marker in the solution string.

**Prompt format:**
```
Solve the following math word problem step by step.

Problem: <question>

Work through the problem carefully, showing each step.
Use the python_calculator tool for arithmetic if needed.
On the LAST LINE write ONLY:
[ANSWER] <your numeric answer>
```

**Scoring:** Exact numeric match with tolerance (1e-6 relative error). Commas and dollar signs are stripped before comparison.

**Expected performance (literature):**
- GPT-4: ~92%
- GPT-3.5: ~57%
- LLaMA 3.2 3B: ~55–65%
- Qwen 2.5 3B: ~65–75%

---

## MATH

**Source:** Hendrycks et al. (2021) — competition mathematics  
**Data file:** `data/math/math_test.jsonl`  
**Records used:** 5,000 (full test split, 7 subjects)

Subjects: algebra, counting & probability, geometry, intermediate algebra, number theory, prealgebra, precalculus. Difficulty levels 1–5.

Ground truth is extracted from the last `\boxed{...}` in the solution string.

**Prompt format:**
```
Solve the following math problem. Show your work step by step.

Problem: <problem>

Instructions:
1. Work through the problem carefully.
2. On the LAST LINE of your response, write ONLY:
   [ANSWER] <your final answer>
```

**Scoring:** Normalized symbolic comparison. The normalizer handles:
- LaTeX fractions: `\frac{a}{b}` → `(a)/(b)`
- LaTeX sqrt: `\sqrt{x}` → `sqrt(x)`
- Greek letters: `\pi` → `pi`, `\infty` → `inf`
- Numeric comparison with 1e-6 tolerance
- Fraction comparison via Python `Fraction`
- Symbolic evaluation (e.g. `pi-2`, `sqrt(3)/2`)

**Expected performance (literature):**
- GPT-4: ~42–52%
- GPT-3.5: ~34%
- LLaMA 3.2 3B: ~5–15%
- Qwen 2.5 3B: ~30–40%

> **Note on qwen3:** qwen3 uses extended chain-of-thought reasoning and generates long responses. `max_tokens: 8192` and `timeout: 300` are required to avoid premature truncation.

---

## HumanEval

**Source:** Chen et al. (2021) — OpenAI HumanEval  
**Data file:** `data/humaneval/humaneval_test.jsonl`  
**Records used:** 164 (full test split)

Each task provides a Python function signature with docstring. The model must complete the function body. Evaluation executes the model's code against hidden test cases.

**Prompt format:**
```
Complete the following Python function.

<function signature and docstring>

Provide your complete implementation after the [CODE] tag:

[CODE]
```python
# your implementation here
```
```

**Scoring:** Pass@1 — the generated function is executed against the provided test suite. Score is 1.0 if all tests pass, 0.0 otherwise. Uses a 10-second execution timeout per function.

> **Security note:** HumanEval code execution is **not sandboxed**. Do not run untrusted model outputs in production environments.

**Expected performance (literature):**
- GPT-4: ~85–90%
- GPT-3.5: ~48%
- LLaMA 3.2 3B: ~25–35%
- Qwen 2.5 3B: ~55–65%

---

## MBPP

**Source:** Austin et al. (2021) — Mostly Basic Python Problems  
**Data file:** `data/mbpp/mbpp_test.jsonl`  
**Records used:** 500 (full test split)

Each task provides a natural-language problem description and a set of `assert`-based test cases. The model must produce a Python function that passes all tests.

**Prompt format:**
```
Implement the following Python function.

Problem: <text>

Your function must pass these test cases:
```python
<test_list>
```

Provide your complete implementation after the [CODE] tag:
```

**Scoring:** All assert statements in `test_list` must pass. The entry point function name is validated to prevent trivially passing tests with an unrelated function.

**Expected performance (literature):**
- GPT-4: ~75–80%
- GPT-3.5: ~50–60%
- LLaMA 3.2 3B: ~30–40%

---

## HotpotQA

**Source:** `hotpotqa/hotpot_qa` distractor validation split (Yang et al., 2018) — multi-hop QA  
**Data file:** `data/hotpotqa/hotpotqa_test.json`  
**Records used:** 7,405 (full distractor validation split)

Questions require chaining information across two Wikipedia articles. Question types: bridge, comparison.

**Prompt format:**
```
Answer the following multi-hop question by searching Wikipedia.

Question: <question>

Strategy:
1. Identify the key entities in the question.
2. Use wikipedia_search to find information about each entity.
3. Use wikipedia_lookup for specific article titles you identify.
4. Chain the information to answer the question.
5. End your response with exactly:
   [ANSWER] <your concise answer>
```

**Scoring:** SQuAD-style token F1 + exact match. Articles, punctuation, and case are normalized before comparison. Score is `max(exact_match, token_f1)`.

**Expected performance (literature):**
- GPT-4: ~60–70% F1
- GPT-3.5: ~45–55% F1
- LLaMA 3.2 3B: ~25–35% F1

---

## 2WikiMultihopQA

**Source:** Ho et al. (2020) — 2WikiMultihopQA  
**Data file:** `data/2wikimultihop/2wikimultihop_test.json`  
**Records used:** 1,000 (streaming sample from validation split)

More challenging than HotpotQA. Includes bridge, comparison, inference, and compositional question types requiring evidence from two Wikipedia articles.

**Prompt format:** Same structure as HotpotQA.

**Scoring:** Same SQuAD-style token F1 + exact match as HotpotQA.

---

## Adding a new benchmark

1. Create `benchmarks/mybenchmark.py` extending `BaseBenchmark`
2. Implement `_load_tasks()`, `evaluate()`, and optionally `normalize_prediction()`
3. Register it in `benchmarks/__init__.py`:
   ```python
   from .mybenchmark import MyBenchmark
   BENCHMARK_REGISTRY["mybenchmark"] = MyBenchmark
   ```
4. Add data to `data/mybenchmark/`
5. Add a config file in `configs/`

See [extending.md](extending.md) for a full walkthrough.
