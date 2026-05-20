# Extending AgenticBench

This guide covers adding new benchmarks, framework adapters, and tools.

---

## Adding a new benchmark

### 1. Create the benchmark class

```python
# benchmarks/mybenchmark.py
from __future__ import annotations
from typing import Any, List
from .base_benchmark import BaseBenchmark
from core.models import BenchmarkTask


class MyBenchmark(BaseBenchmark):
    benchmark_name = "mybenchmark"

    def _load_tasks(self) -> List[BenchmarkTask]:
        tasks = []
        try:
            data_file = self.resolve_data_file(
                f"mybenchmark_{self.subset}.jsonl",
                "mybenchmark_test.jsonl",
            )
        except FileNotFoundError:
            return tasks

        with data_file.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                item = json.loads(line)
                tasks.append(BenchmarkTask(
                    id=item.get("id", str(i)),
                    prompt=self._format_prompt(item["question"]),
                    ground_truth=item["answer"],
                    tools=["python_calculator"],  # or [] if no tools needed
                    metadata={"source": "MyBenchmark"},
                ))
        return tasks

    def _format_prompt(self, question: str) -> str:
        return (
            f"Answer the following question:\n\n{question}\n\n"
            "End your response with:\n[ANSWER] <your answer>"
        )

    def normalize_prediction(self, prediction: str) -> str:
        import re
        m = re.search(r"\[ANSWER\]\s*(.+?)(?:\n|$)", prediction, re.IGNORECASE)
        return m.group(1).strip() if m else prediction.strip()

    def evaluate(self, prediction: str, ground_truth: Any) -> float:
        return 1.0 if prediction.lower() == str(ground_truth).lower() else 0.0
```

### 2. Register it

```python
# benchmarks/__init__.py
from .mybenchmark import MyBenchmark

BENCHMARK_REGISTRY["mybenchmark"] = MyBenchmark
```

### 3. Add data

Place data files in `data/mybenchmark/mybenchmark_test.jsonl`.

### 4. Add a config

```yaml
# configs/mybenchmark_gptoss.yaml
framework: langchain
model: gpt-oss
task_limit: 20
# ... other fields
```

### 5. Run it

```bash
python scripts/run_experiments.py \
  --config configs/mybenchmark_gptoss.yaml \
  --benchmark mybenchmark \
  --framework langchain \
  --data-path ./data
```

---

## Adding a new framework adapter

### 1. Create the adapter class

```python
# frameworks/myadapter.py
from __future__ import annotations
import time
import threading
from typing import Any, Dict, List
from .base_adapter import BaseAdapter
from core.models import BenchmarkTask, TaskResult


class MyAdapter(BaseAdapter):

    def __init__(self) -> None:
        self._client = None
        self._config: Dict[str, Any] = {}
        self.trace: List[Dict[str, Any]] = []

    def initialize_agent(self, config: Dict[str, Any]) -> None:
        self._config = config
        # Initialize your LLM client here
        # self._client = MyLLMClient(
        #     model=config.get("model"),
        #     api_key=config.get("api_key"),
        #     base_url=config.get("api_base"),
        # )

    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        start_time = time.time()
        timeout = self._config.get("timeout", 120)

        result_holder: list = []
        error_holder: list = []

        def _run():
            try:
                # Call your LLM here
                output = self._client.complete(task.prompt)
                result_holder.append(output)
            except Exception as exc:
                error_holder.append(exc)

        # Always use daemon=True to prevent hanging on process exit
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout=timeout)

        if t.is_alive():
            return TaskResult(
                task_id=task.id, output="", success=False, score=0.0,
                num_turns=0, trace=[], latency=time.time() - start_time,
                error=f"Task timed out after {timeout}s",
            )

        if error_holder:
            return TaskResult(
                task_id=task.id, output="", success=False, score=0.0,
                num_turns=0, trace=[], latency=time.time() - start_time,
                error=str(error_holder[0]),
            )

        output = result_holder[0] if result_holder else ""
        return TaskResult(
            task_id=task.id, output=output, success=False, score=0.0,
            num_turns=1, trace=[], latency=time.time() - start_time,
            tokens=len(output) // 4,
        )

    def get_trace(self) -> List[Dict[str, Any]]:
        return list(self.trace)

    def reset(self) -> None:
        self.trace = []

    def teardown(self) -> None:
        self.trace = []
        self._client = None
```

### 2. Register it

```python
# frameworks/__init__.py
from .myadapter import MyAdapter

FRAMEWORK_REGISTRY["myframework"] = MyAdapter
```

### 3. Add to the campaign (optional)

```python
# scripts/run_stratified_experiments.py
ALL_FRAMEWORKS = ["langchain", "autogen", "crewai", "myframework"]

CONFIG_MAP[("gpt-oss", "myframework")] = "configs/macos_gptoss_myframework.yaml"
# ... add entries for all model × myframework combinations
```

---

## Adding a new tool

Tools are registered in `utils/tool_registry.py`:

```python
def _my_tool(query: str) -> str:
    """Your tool implementation."""
    # Must return a string
    # Must never raise (return error string instead)
    try:
        result = do_something(query)
        return str(result)
    except Exception as exc:
        return f"Tool error: {exc}"


TOOL_REGISTRY["my_tool"] = ToolSpec(
    name="my_tool",
    description=(
        "Description shown to the LLM. Be specific about input format. "
        "Input: a search query string. Returns: relevant information."
    ),
    func=_my_tool,
)
```

Then reference it in configs:

```yaml
tools:
  - wikipedia_search
  - my_tool
```

**Tool contract:**
- Input is always a single string
- Output is always a string
- Never raises — return an error string on failure
- Should complete within a few seconds (use timeouts for network calls)

---

## BaseAdapter contract

All adapters must implement these methods:

```python
class BaseAdapter(ABC):

    @abstractmethod
    def initialize_agent(self, config: Dict[str, Any]) -> None:
        """Create LLM client and agent. Called once before the first trial."""

    @abstractmethod
    def execute_task(self, task: BenchmarkTask) -> TaskResult:
        """Execute a single task. Returns raw output (not scored)."""

    @abstractmethod
    def get_trace(self) -> List[Dict[str, Any]]:
        """Return tool-call trace from the last task."""

    @abstractmethod
    def reset(self) -> None:
        """Clear per-task state. Called between tasks within a trial."""

    @abstractmethod
    def teardown(self) -> None:
        """Release resources. Called at the end of each trial."""
```

**Important:** `reset()` must clear any accumulated message history. Adapters that maintain conversation state (like AutoGen's `AssistantAgent`) must rebuild the agent in `reset()` to prevent context from one task contaminating the next.

---

## BaseBenchmark contract

```python
class BaseBenchmark(ABC):

    @abstractmethod
    def _load_tasks(self) -> List[BenchmarkTask]:
        """Load tasks from data files. Called once at construction."""

    @abstractmethod
    def evaluate(self, prediction: str, ground_truth: Any) -> float:
        """Score a normalized prediction. Returns 0.0–1.0."""

    def normalize_prediction(self, prediction: str) -> Any:
        """Extract the answer from raw model output. Default: strip whitespace."""
        return prediction.strip()
```

The `evaluate_task()` method in `BaseBenchmark` calls `normalize_prediction()` then `evaluate()` in sequence. You only need to override `evaluate()` and optionally `normalize_prediction()`.
