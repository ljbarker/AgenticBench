# Framework Adapters

AgenticBench supports three production agent frameworks plus two trivial baselines.

---

## Supported frameworks

| Key | Class | Library | Python constraint |
|---|---|---|---|
| `langchain` | `LangChainAdapter` | LangChain 1.x (LangGraph) | 3.10+ |
| `autogen` | `AutoGenAdapter` | AutoGen 0.4.x | 3.10+ |
| `crewai` | `CrewAIAdapter` | CrewAI 1.x | **3.10–3.13 only** |
| `baseline_empty` | `EmptyBaselineAdapter` | — | 3.10+ |
| `baseline_random` | `RandomBaselineAdapter` | — | 3.10+ |

> **crewai requires Python < 3.14.** If your system Python is 3.14+, rebuild the venv with `py -3.12 -m venv .venv`.

---

## LangChain (`langchain`)

Uses LangChain 1.x with LangGraph's `create_react_agent` as the primary path, falling back to LangChain 0.x `AgentExecutor` if the newer API is unavailable.

**Agent pattern:** ReAct (Reasoning + Acting) — the agent alternates between reasoning steps and tool calls until it produces a final answer.

**Execution flow:**
```
LangChainAdapter.execute_task(task)
  └── daemon thread (timeout enforced via thread.join)
        └── agent.invoke({"messages": [{"role": "user", "content": prompt}]})
              └── LangGraph StateGraph
                    ├── LLM reasoning step
                    ├── tool call (if needed)
                    ├── tool result
                    └── ... (up to max_iterations × 4 + 10 recursion steps)
```

**Output extraction:** The last AI message with non-empty content is used as the task output.

**Config keys used:**
- `model` — model identifier
- `api_key` / `api_base` — OpenAI-compatible endpoint
- `temperature`
- `max_tokens` (default: 4096)
- `max_iterations` — controls LangGraph recursion limit
- `timeout` — per-task wall-clock timeout in seconds
- `tools` — list of tool names from the registry

---

## AutoGen (`autogen`)

Uses AutoGen 0.4.x (`autogen-agentchat` + `autogen-ext`). The API is async-first; AgenticBench bridges to the synchronous runner via `asyncio.run()`.

**Agent pattern:** `AssistantAgent` in a `RoundRobinGroupChat` with termination on `TERMINATE` keyword or `MaxMessageTermination`.

**Execution flow:**
```
AutoGenAdapter.execute_task(task)
  └── asyncio.run(_execute_task_async)
        └── asyncio.wait_for(RoundRobinGroupChat.run(...), timeout=task_timeout)
              ├── AssistantAgent (LLM + tools)
              └── terminates on "TERMINATE", max_turns, or timeout
```

**Output extraction:** Searches all assistant messages for `[ANSWER]` tag first, then falls back to the last assistant message with `TERMINATE` stripped.

**Timeout and cancellation handling:** Each task is wrapped in `asyncio.wait_for` using the `timeout` config value (default: 120 s). A `TimeoutError` or `asyncio.TimeoutError` returns a graceful `TaskResult` with `success=False` and an `error` field describing the timeout. `asyncio.CancelledError` is handled the same way. Both are logged at `WARNING` level rather than `ERROR` since they are expected for hard problems.

**Client teardown:** `teardown()` calls `_close_client_sync()` to explicitly run `aclose()` on the underlying httpx `AsyncClient` before dropping the reference. This prevents `RuntimeError: Event loop is closed` from the GC's `__del__` path.

**Config keys used:** Same as LangChain plus `max_tokens` (default: 4096).

**Note on non-standard models:** AutoGen requires model capability info for models not in its built-in registry. AgenticBench injects `_DEFAULT_MODEL_INFO` (function calling enabled, no vision) for all models. The "Resolved model mismatch" `UserWarning` is suppressed globally since it is cosmetic — the fallback model info is already supplied.

---

## CrewAI (`crewai`)

Uses CrewAI 1.x with a single-agent crew (one `Agent` + one `Task` per benchmark task). This keeps execution comparable to the single-agent LangChain and AutoGen setups.

**Agent pattern:** Single-agent crew with `allow_delegation=False`.

**Execution flow:**
```
CrewAIAdapter.execute_task(task)
  └── daemon thread (timeout enforced via thread.join)
        └── Crew.kickoff()
              └── Agent (LLM + tools)
                    └── CrewTask (benchmark prompt)
```

**Output extraction:** Tries `result.raw`, then `str(result)`, then `result.tasks_output[0].raw`.

**LiteLLM routing:** CrewAI uses LiteLLM under the hood. For OpenAI-compatible endpoints (Ollama, NRP), the model name is prefixed with `openai/` (e.g. `openai/qwen2.5:3b`). Standard OpenAI model names are passed as-is.

**Tracing disabled:** `CREWAI_TRACING_ENABLED=false` is set at import time to prevent interactive prompts during automated runs.

**Config keys used:** Same as LangChain.

---

## Baseline adapters

### `baseline_empty`

Always returns an empty string. Used to validate benchmark floor — scores should be ~0.0 on all benchmarks.

### `baseline_random`

Returns a random plausible-looking answer from a fixed pool:
- Math benchmarks: random number from `["0", "1", "2", ..., "1/2", "pi", ...]`
- Code benchmarks: `return None` stub
- QA benchmarks: random short answer from `["yes", "no", "1990", "Paris", ...]`

Used to validate that benchmarks are not trivially solvable by chance.

---

## Tool support

All three production adapters support the same tool registry. Tools are specified by name in the config and resolved at initialization:

```yaml
tools:
  - wikipedia_search
  - wikipedia_lookup
  - python_calculator
```

| Tool | Description |
|---|---|
| `wikipedia_search` | Search Wikipedia by query, returns article summary (up to 2000 chars) |
| `wikipedia_lookup` | Look up a specific Wikipedia article by exact title |
| `python_calculator` | Evaluate a safe arithmetic expression (no imports, no exec) |
| `python_executor` | Stub — signals the agent to return code in a fenced block |

Wikipedia tools have an 8-second timeout per call to prevent hanging on slow network responses.

---

## Adding a new framework

1. Create `frameworks/myadapter.py` extending `BaseAdapter`
2. Implement `initialize_agent()`, `execute_task()`, `reset()`, `teardown()`
3. Register it in `frameworks/__init__.py`:
   ```python
   from .myadapter import MyAdapter
   FRAMEWORK_REGISTRY["myframework"] = MyAdapter
   ```
4. Add config files in `configs/`
5. Add the framework key to `run_stratified_experiments.py` if it should be part of the campaign

See [extending.md](extending.md) for a full walkthrough.
