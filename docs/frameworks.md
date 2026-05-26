# Framework Adapters

AgenticBench supports three production agent frameworks plus two trivial baselines.

---

## Supported frameworks

| Key | Class | Library | Python constraint |
|---|---|---|---|
| `langchain` | `LangChainAdapter` | LangChain 1.x (LangGraph) | 3.10+ |
| `autogen` | `AutoGenAdapter` | AutoGen 0.4.x | 3.10+ |
| `autogen_multiagent` | `MultiAgentAutoGenAdapter` | AutoGen 0.4.x | 3.10+ |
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
                    └── ... (up to max_iterations × 6 + 10 recursion steps)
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

Uses AutoGen 0.4.x (`autogen-agentchat` + `autogen-ext`). The API is async-first; AgenticBench bridges to the synchronous runner via a **persistent event-loop thread**.

**Agent pattern:** `AssistantAgent` in a `RoundRobinGroupChat` with termination on `TERMINATE` keyword or `MaxMessageTermination`.

**Async/sync bridge — persistent loop thread:**
AutoGen's `OpenAIChatCompletionClient` wraps an `httpx.AsyncClient` whose connection pool is bound to the event loop that is running when the first HTTP request is made. The naive approach of calling `asyncio.run()` once per task creates a new event loop each time and closes it afterwards; on the second task the httpx pool is still bound to the first (now-closed) loop and hangs indefinitely.

The fix is a `_LoopThread` — a daemon thread that owns a single `asyncio` event loop for the entire lifetime of the adapter. Every coroutine is dispatched to that thread via `asyncio.run_coroutine_threadsafe`, and the synchronous caller blocks on the resulting `concurrent.futures.Future` with a wall-clock timeout. Because the loop is never closed between tasks, the httpx connection pool remains valid throughout.

**Adapter lifecycle:**
- `initialize_agent()` — starts the `_LoopThread`, then creates the `OpenAIChatCompletionClient` *inside* the loop (so httpx binds to it), then builds the `AssistantAgent`.
- `execute_task()` — posts `_execute_task_async` to the loop thread with a `timeout + 10 s` outer deadline; handles `TimeoutError` gracefully.
- `reset()` — rebuilds the `AssistantAgent` (clears accumulated message history) while reusing the existing client and loop thread.
- `teardown()` — calls `client.aclose()` inside the loop for a clean httpx drain, then stops the loop thread.

**Execution flow:**
```
AutoGenAdapter.execute_task(task)
  └── _LoopThread.run(_execute_task_async, timeout=task_timeout+10)
        └── RoundRobinGroupChat.run(..., cancellation_token=cancel_token)
              ├── AssistantAgent (LLM + tools)
              └── terminates on "TERMINATE", max_turns, or CancellationToken
```

**Output extraction:** Searches all assistant messages for `[ANSWER]` tag first, then falls back to the last non-empty assistant message with `TERMINATE` stripped.

**Timeout and cancellation handling:** Two timeout layers exist:

1. **HTTP-level** — `OpenAIChatCompletionClient` is constructed with `timeout=task_timeout` so the underlying `httpx` connection is closed at the SDK level before the model response can hold the connection open past the task budget.
2. **Token-level** — A `CancellationToken` is passed to `RoundRobinGroupChat.run()`. A `loop.call_later(task_timeout, cancel_token.cancel)` timer fires after the deadline and propagates cancellation through AutoGen's own runtime. This avoids the `asyncio.wait_for` approach, which injected a raw `CancelledError` into the middle of the runtime's `_process_publish` coroutine and caused `task_done()` to be called twice, corrupting the internal queue.
3. **Thread-level** — `concurrent.futures.Future.result(timeout=task_timeout+10)` as a final safety net on the synchronous side.

When the token fires, AutoGen raises `asyncio.CancelledError`. The handler checks elapsed time: if it is within one second of the deadline the result is logged as a timeout; otherwise it is logged as a cancellation. Both paths return a graceful `TaskResult` with `success=False` and a descriptive `error` field.

**Config keys used:** Same as LangChain plus `max_tokens` (default: 4096). The `timeout` value is also applied as the HTTP-level deadline on the `OpenAIChatCompletionClient` (default: 120 s).

**Note on non-standard models:** AutoGen requires model capability info for models not in its built-in registry. AgenticBench injects `_DEFAULT_MODEL_INFO` (function calling enabled, no vision) for all models. The "Resolved model mismatch" `UserWarning` is suppressed globally since it is cosmetic — the fallback model info is already supplied.

---

## AutoGen Multi-Agent (`autogen_multiagent`)

Implements a **Planner + Executor** two-agent pattern using AutoGen 0.4.x. This is the primary multi-agent comparison point for the thesis — it uses the same model, tools, and benchmarks as the single-agent `autogen` adapter, so any performance or energy difference is attributable to multi-agent coordination overhead and role specialisation.

**Agent pattern:** Two `AssistantAgent` instances in a `RoundRobinGroupChat`:
- **Planner** — decomposes the task into steps, specifies which tools to use, verifies results, and produces the final `[ANSWER]`. Has no direct tool access.
- **Executor** — follows the planner's instructions, invokes tools, and reports findings. Does not produce a final answer.

**Execution flow:**
```
MultiAgentAutoGenAdapter.execute_task(task)
  └── _LoopThread.run(_execute_task_async, timeout=task_timeout+60)
        └── RoundRobinGroupChat.run([planner, executor], ...)
              ├── Planner: analyse task, produce step-by-step plan
              ├── Executor: execute steps, call tools, report results
              ├── Planner: verify results, produce [ANSWER] + TERMINATE
              └── terminates on "TERMINATE" or max_turns
```

**Output extraction:** Searches Planner messages for `[ANSWER]` tag first, then falls back to the last non-empty message from any source.

**Config keys used:** Same as `autogen`. Use `agent_pattern: autogen_planner_executor` to label results.

**Config files:** `configs/multiagent_gptoss.yaml`, `configs/multiagent_qwen25.yaml`, `configs/multiagent_qwen3.yaml`

**Running multi-agent cells:**
```bash
python scripts/run_stratified_experiments.py \
  --include-multiagent \
  --models gpt-oss qwen2.5:3b \
  --db-path results/experiments_stratified.db
```

On Nautilus, the submitter can include available multi-agent cells:

```bash
python k8s/submit_jobs.py --model-set all --include-multiagent --benchmarks math gsm8k
```

For local multi-agent energy evidence, use `--local-mode gpu-job` so Ollama and the Planner+Executor benchmark run in the same GPU Job.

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

**LiteLLM startup noise suppressed:** `LITELLM_LOG=ERROR` is set at import time. LiteLLM attempts to pre-load optional AWS/SageMaker response shapes at startup and emits INFO/WARNING messages about missing `boto3`/`botocore` dependencies. Since AgenticBench does not use AWS backends, these messages are noise; setting the log level to `ERROR` silences them without hiding genuine errors.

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
