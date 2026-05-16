# AgenticBench — Spec Compliance Analysis

**Date:** May 13, 2026  
**Spec version:** requirements.md + design.md (`.kiro/specs/agentic-bench/`)

---

## Requirements Compliance Summary

| Req | Title | Status | Notes |
|---|---|---|---|
| 1 | Experiment Configuration | ✅ Complete | YAML → BenchmarkConfig, placeholder key substitution, .env loading |
| 2 | Benchmark Registry | ✅ Complete | hotpotqa, math, humaneval registered; FileNotFoundError on missing data |
| 3 | Framework Adapter Registry | ✅ Complete | autogen, langchain registered; abstract interface enforced |
| 4 | Tool Registry | ✅ Complete | 4 tools; resolve_tools raises on unknown names; wikipedia-api real calls |
| 5 | Multi-Trial Execution | ✅ Complete | num_trials, reset() between tasks, exception catch-and-continue |
| 6 | Benchmark-Owned Evaluation | ✅ Complete | evaluate_task in BaseBenchmark; [ANSWER]/[CODE] extraction |
| 7 | Energy Profiling | ✅ Complete | RAPL (Linux), psutil+nvidia-smi (cross-platform), is_estimated flag |
| 8 | Metrics Collection | ✅ Complete | All BenchmarkMetrics fields computed; zero-division guards |
| 9 | SQLite Persistence | ✅ Complete | 4 tables; INSERT OR REPLACE; get_experiment_detail raises on missing |
| 10 | CLI Entry Points | ✅ Complete | run_experiments.py + analyze_results.py; stdout summary |
| 11 | Pareto Visualization | ✅ Complete | Agg backend; scatter + frontier; labeled points |
| 12 | HotpotQA Benchmark | ✅ Complete | F1 scoring; [ANSWER] extraction; SQuAD normalization |
| 13 | MATH Benchmark | ✅ Complete | LaTeX normalization; numeric/fraction comparison; [ANSWER] extraction |
| 14 | HumanEval Benchmark | ✅ Complete | Code extraction; exec with timeout; thread-based (cross-platform) |
| 15 | Reproducibility | ✅ Complete | random.Random(seed) for task shuffling; config stored in BenchmarkResult |
| 16 | Logging | ✅ Complete | Per-module loggers; no print() in library code |
| 17 | Extensibility — Benchmarks | ✅ Complete | BaseBenchmark ABC; registry pattern |
| 18 | Extensibility — Adapters | ✅ Complete | BaseAdapter ABC; registry pattern |
| 19 | Benchmark Parsers | ✅ Complete | normalize_prediction + evaluate are pure functions |
| 20 | Known Limitations | ✅ Complete | is_estimated flag; [ESTIMATED ENERGY] in CLI output |

---

## Design Document Gaps — Resolution Status

The design.md identified several gaps. All have been addressed:

| Gap | Design Note | Resolution |
|---|---|---|
| `resolve_tools` silently skips unknown names | Req 4.3 | Fixed: now raises `ValueError` with available names |
| `stop()` raises if `start()` not called | Req 7.3 | Fixed: returns zero EnergyMetrics gracefully |
| Visualizer missing `Agg` backend | Req 11.5 | Fixed: `matplotlib.use('Agg')` set before pyplot import |
| CLI missing stdout summary | Req 10.2 | Fixed: `print()` summary block in run_experiments.py |
| `analyze_results.py` missing `estimated_energy` warning | Req 20.4 | Fixed: `[ESTIMATED]` marker in summary table |
| Pareto plot missing framework/model labels | Req 11.2 | Fixed: labels added to scatter points |
| LangChain adapter state leakage between tasks | Req 3.6 | Fixed: `reset()` clears trace; `teardown()` releases agent |

---

## Correctness Properties — Test Coverage

All 10 design properties have corresponding tests in `tests/unit/test_properties.py`:

| Property | Test | Status |
|---|---|---|
| 1: Task selection determinism | `test_property_1_task_selection_determinism` | ✅ |
| 2: Task limit respected | `test_property_2_task_limit_respected` | ✅ |
| 3: Score in [0.0, 1.0] | `test_property_3_score_in_range` | ✅ |
| 4: Evaluate is pure | `test_property_4_evaluate_is_pure` | ✅ |
| 5: Normalize-then-evaluate round trip | `test_property_5_normalize_evaluate_round_trip` | ✅ |
| 6: Metrics computation correctness | `test_property_6_metrics_computation` | ✅ |
| 7: Aggregate metrics are means | `test_property_7_aggregate_metrics` | ✅ |
| 8: Database round trip | `test_property_8_database_round_trip` | ✅ |
| 9: FallbackMonitor energy estimate | `test_property_9_fallback_monitor_energy_estimate` | ✅ (updated for psutil) |
| 10: Safe calculator correctness | `test_property_10_safe_calculator` | ✅ |

---

## Platform Agnosticism

Tested on:
- **Windows 11** (primary development): All 119 tests pass ✅
- **WSL Ubuntu 22.04 (Linux)**: 109/109 tests pass (LangChain adapter tests excluded — langchain not installed in minimal venv) ✅

Cross-platform design decisions:
- `threading.Thread` for exec timeout (no `signal.SIGALRM` which is Linux-only)
- `pathlib.Path` for all file paths (no hardcoded separators)
- `tempfile.gettempdir()` for AutoGen work_dir
- `psutil` for CPU monitoring (works on Windows, macOS, Linux)
- `nvidia-smi` subprocess call (works on Windows and Linux with NVIDIA GPU)
- RAPL sysfs only activated on Linux (guarded by `platform.system()`)

**macOS notes:**
- RAPL not available (Apple Silicon uses different power management)
- nvidia-smi not available (Apple Silicon GPU)
- psutil CPU% monitoring works
- All tests expected to pass (no macOS-specific code paths)

---

## Known Limitations (per Req 20)

1. **Energy estimation**: CPU energy is estimated from psutil CPU% × TDP. GPU energy is measured via nvidia-smi when available (RTX 2060 confirmed working). RAPL hardware-accurate measurement only on Linux with Intel CPU.

2. **HumanEval sandboxing**: Code execution uses direct Python `exec()` — not sandboxed. Research prototype only.

3. **Wikipedia tools**: Real API calls via `wikipedia-api` library. Requires internet access. Falls back to stub messages if unavailable.

4. **Small sample sizes**: Default `task_limit=5` is for smoke testing. Statistically meaningful results require 50+ tasks per benchmark (per Kim et al. 2025).

5. **AutoGen TERMINATE format**: AutoGen's loop may terminate before writing `[ANSWER]` tag. Improved system prompt added but not fully reliable for all models.
