#!/usr/bin/env python3
"""Submit AgenticBench experiment cells as Kubernetes Jobs on NRP Nautilus.

Two local-model execution modes are supported:

* gpu-job (default): each local-model cell runs as a finite GPU Job, starts
  Ollama inside the same container, and writes to experiments_nautilus_gpu.db.
  This is the preferred mode for thesis energy measurements because RAPL and
  nvidia-smi run in the same process namespace as the benchmark.
* service: experiment jobs run on CPU nodes and call the shared ollama-service
  Deployment. This is useful for throughput/correctness, but per-cell energy
  excludes the GPU server and should not be used as local-model energy evidence.

Nautilus policy notes baked into generated manifests:
* use finite Jobs rather than sleep/manual pods;
* keep CPU, memory, and ephemeral-storage limits within 20% of requests;
* request nvidia.com/gpu: 1 for GPU-local jobs;
* request ephemeral-storage for the per-job Ollama model cache emptyDir.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import textwrap
from pathlib import Path

NAMESPACE = "cal-poly-kurfess-ljbarker"

LOCAL_3B_MODELS = ["qwen2.5:3b", "llama3.2:3b"]
LOCAL_7B_MODELS = ["qwen2.5:7b", "llama3.1:8b"]
API_MODELS = ["gpt-oss", "qwen3"]
LOCAL_MODELS = LOCAL_3B_MODELS + LOCAL_7B_MODELS

ALL_FRAMEWORKS = ["langchain", "autogen", "crewai"]
MULTIAGENT_FRAMEWORKS = ["autogen_multiagent"]
ALL_BENCHMARKS = ["math", "gsm8k", "humaneval", "mbpp", "hotpotqa", "2wikimultihop"]

CONFIG_MAP: dict[tuple[str, str], str] = {
    # 3B local models: all three single-agent frameworks.
    ("qwen2.5:3b", "langchain"): "configs/nautilus_qwen25_3b_langchain.yaml",
    ("qwen2.5:3b", "autogen"): "configs/nautilus_qwen25_3b_autogen.yaml",
    ("qwen2.5:3b", "crewai"): "configs/nautilus_qwen25_3b_crewai.yaml",
    ("llama3.2:3b", "langchain"): "configs/nautilus_llama32_3b_langchain.yaml",
    ("llama3.2:3b", "autogen"): "configs/nautilus_llama32_3b_autogen.yaml",
    ("llama3.2:3b", "crewai"): "configs/nautilus_llama32_3b_crewai.yaml",
    # 7B/8B local models: LangChain first to keep the initial GPU campaign bounded.
    ("qwen2.5:7b", "langchain"): "configs/nautilus_qwen25_7b_langchain.yaml",
    ("llama3.1:8b", "langchain"): "configs/nautilus_llama31_8b_langchain.yaml",
    # Multi-agent local/API cells.
    ("qwen2.5:3b", "autogen_multiagent"): "configs/multiagent_qwen25.yaml",
    ("gpt-oss", "autogen_multiagent"): "configs/multiagent_gptoss.yaml",
    ("qwen3", "autogen_multiagent"): "configs/multiagent_qwen3.yaml",
    # API models.
    ("gpt-oss", "langchain"): "configs/macos_gptoss_langchain.yaml",
    ("gpt-oss", "autogen"): "configs/macos_gptoss_autogen.yaml",
    ("gpt-oss", "crewai"): "configs/macos_gptoss_crewai.yaml",
    ("qwen3", "langchain"): "configs/macos_qwen3_langchain.yaml",
    ("qwen3", "autogen"): "configs/macos_qwen3_autogen.yaml",
    ("qwen3", "crewai"): "configs/macos_qwen3_crewai.yaml",
}


def safe(value: str) -> str:
    return value.lower().replace(".", "-").replace(":", "-").replace("_", "-")


def is_local_model(model: str) -> bool:
    return model in LOCAL_MODELS


def job_name(model: str, framework: str, benchmark: str, local_mode: str) -> str:
    prefix = "abg" if local_mode == "gpu-job" and is_local_model(model) else "ab"
    return f"{prefix}-{safe(model)}-{safe(framework)}-{safe(benchmark)}"


def local_gpu_resources(model: str) -> str:
    if model in LOCAL_7B_MODELS:
        cpu_request = "6"
        cpu_limit = "7200m"
        memory_request = "24Gi"
        memory_limit = "28800Mi"
        ephemeral_request = "45Gi"
        ephemeral_limit = "54Gi"
    else:
        cpu_request = "4"
        cpu_limit = "4800m"
        memory_request = "16Gi"
        memory_limit = "19200Mi"
        ephemeral_request = "30Gi"
        ephemeral_limit = "36Gi"

    return textwrap.dedent(f"""\
        requests:
          memory: "{memory_request}"
          cpu: "{cpu_request}"
          ephemeral-storage: "{ephemeral_request}"
          nvidia.com/gpu: "1"
        limits:
          memory: "{memory_limit}"
          cpu: "{cpu_limit}"
          ephemeral-storage: "{ephemeral_limit}"
          nvidia.com/gpu: "1"
    """)


def cpu_job_resources() -> str:
    return textwrap.dedent("""\
        requests:
          memory: "4Gi"
          cpu: "2"
        limits:
          memory: "4800Mi"
          cpu: "2400m"
    """)


def wait_for_data_script() -> str:
    return textwrap.dedent("""\
                    echo "Waiting for benchmark data on /results/data ..."
                    for i in $(seq 1 60); do
                      if [ -f /results/data/math/math_test.jsonl ] && [ -f /results/data/gsm8k/gsm8k_test.jsonl ]; then
                        echo "Data ready."; break
                      fi
                      echo "  Waiting for data... ($i/60)"; sleep 30
                    done
    """).rstrip()


def make_config_patch_script(
    config: str,
    *,
    gpu_local: bool,
    task_limit: int | None,
    num_trials: int | None,
    timeout: int | None,
) -> str:
    task_limit_literal = "None" if task_limit is None else str(task_limit)
    num_trials_literal = "None" if num_trials is None else str(num_trials)
    timeout_literal = "None" if timeout is None else str(timeout)
    gpu_local_literal = "True" if gpu_local else "False"

    return textwrap.dedent(f"""\
        python - <<'PY'
        from pathlib import Path
        import yaml

        path = Path("{config}")
        data = yaml.safe_load(path.read_text()) or {{}}
        task_limit_override = {task_limit_literal}
        num_trials_override = {num_trials_literal}
        timeout_override = {timeout_literal}

        if {gpu_local_literal}:
            data["api_base"] = "http://localhost:11434/v1"
            data["energy_backend"] = "rapl"
        if task_limit_override is not None:
            data["task_limit"] = task_limit_override
        if num_trials_override is not None:
            data["num_trials"] = num_trials_override
        if timeout_override is not None:
            data["timeout"] = timeout_override

        path.write_text(yaml.safe_dump(data, sort_keys=False))
        print("Runtime config:", {{
            "config": str(path),
            "gpu_local": {gpu_local_literal},
            "task_limit": data.get("task_limit"),
            "num_trials": data.get("num_trials"),
            "timeout": data.get("timeout"),
            "energy_backend": data.get("energy_backend"),
            "api_base": data.get("api_base"),
        }})
        PY
    """).rstrip()


def make_gpu_local_job(
    model: str,
    framework: str,
    benchmark: str,
    *,
    task_limit: int | None,
    num_trials: int | None,
    timeout: int | None,
) -> str:
    name = job_name(model, framework, benchmark, "gpu-job")
    config = CONFIG_MAP[(model, framework)]
    resources = local_gpu_resources(model)
    data_wait = textwrap.indent(wait_for_data_script(), " " * 12)
    resource_yaml = textwrap.indent(resources.rstrip(), " " * 10)
    config_patch = textwrap.indent(
        make_config_patch_script(
            config,
            gpu_local=True,
            task_limit=task_limit,
            num_trials=num_trials,
            timeout=timeout,
        ),
        " " * 12,
    )

    manifest = textwrap.dedent(f"""\
        apiVersion: batch/v1
        kind: Job
        metadata:
          name: {name}
          namespace: {NAMESPACE}
          labels:
            app: agenticbench
            execution: gpu-job
            model: {safe(model)}
            framework: {safe(framework)}
            benchmark: {safe(benchmark)}
        spec:
          ttlSecondsAfterFinished: 259200
          backoffLimit: 0
          template:
            metadata:
              labels:
                app: agenticbench
                execution: gpu-job
                model: {safe(model)}
                framework: {safe(framework)}
                benchmark: {safe(benchmark)}
            spec:
              restartPolicy: Never
              volumes:
              - name: results-pvc
                persistentVolumeClaim:
                  claimName: agenticbench-results
              - name: model-cache
                emptyDir: {{}}
              containers:
              - name: agenticbench
                image: ollama/ollama:latest
                command: ["/bin/bash", "-c"]
                args:
                  - |
                    set -euo pipefail
                    echo "=== GPU-local AgenticBench cell: {model} / {framework} / {benchmark} ==="
                    echo "Node: $(hostname)"
                    apt-get update -qq
                    apt-get install -y -qq ca-certificates curl git python3 python3-pip python3-venv 2>/dev/null

                    export OLLAMA_MODELS=/models
                    export OLLAMA_HOST=0.0.0.0:11434
                    export OLLAMA_NUM_PARALLEL=1
                    export OLLAMA_KEEP_ALIVE=-1

                    ollama serve > /tmp/ollama.log 2>&1 &
                    OLLAMA_PID=$!
                    trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT

                    echo "Waiting for Ollama API..."
                    for i in $(seq 1 60); do
                      if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null; then
                        echo "Ollama ready."; break
                      fi
                      sleep 5
                    done

                    echo "Pulling {model} into per-job model cache..."
                    ollama pull {model}

                    git clone --depth 1 https://${{GITHUB_PAT}}@github.com/ljbarker/AgenticBench.git /app
                    cd /app
                    python3 -m venv /tmp/agenticbench-venv
                    . /tmp/agenticbench-venv/bin/activate
                    export PIP_DEFAULT_TIMEOUT=120
                    export PIP_RETRIES=10
                    export PIP_DISABLE_PIP_VERSION_CHECK=1
                    pip install --quiet --timeout 120 --retries 10 --upgrade pip
                    pip install --quiet --timeout 120 --retries 10 -r requirements.txt
                    pip install --quiet --timeout 120 --retries 10 -e .
                    pip install --quiet --timeout 120 --retries 10 "crewai>=1.0.0" litellm

        __CONFIG_PATCH__
        __WAIT_FOR_DATA__
                    mkdir -p /results/logs
                    python scripts/run_experiments.py \\
                      --config {config} \\
                      --benchmark {benchmark} \\
                      --framework {framework} \\
                      --data-path /results/data \\
                      --db-path /results/experiments_nautilus_gpu.db \\
                      --log-file /results/logs/{name}.log
                    echo "GPU-local cell complete."
                env:
                - name: GITHUB_PAT
                  valueFrom:
                    secretKeyRef:
                      name: github-pat
                      key: token
                - name: OPENAI_API_KEY
                  valueFrom:
                    secretKeyRef:
                      name: agenticbench-api-key
                      key: OPENAI_API_KEY
                      optional: true
                volumeMounts:
                - name: results-pvc
                  mountPath: /results
                - name: model-cache
                  mountPath: /models
                resources:
        __RESOURCES__
    """)
    return (
        manifest
        .replace("__CONFIG_PATCH__", config_patch)
        .replace("__WAIT_FOR_DATA__", data_wait)
        .replace("__RESOURCES__", resource_yaml)
    )


def make_cpu_or_service_job(
    model: str,
    framework: str,
    benchmark: str,
    local_mode: str,
    *,
    task_limit: int | None,
    num_trials: int | None,
    timeout: int | None,
) -> str:
    name = job_name(model, framework, benchmark, local_mode)
    config = CONFIG_MAP[(model, framework)]
    execution = "service" if is_local_model(model) else "api"
    db_path = "/results/experiments_nautilus_service.db" if execution == "service" else "/results/experiments_nautilus.db"
    resources = cpu_job_resources()
    data_wait = textwrap.indent(wait_for_data_script(), " " * 12)
    resource_yaml = textwrap.indent(resources.rstrip(), " " * 10)
    config_patch = textwrap.indent(
        make_config_patch_script(
            config,
            gpu_local=False,
            task_limit=task_limit,
            num_trials=num_trials,
            timeout=timeout,
        ),
        " " * 12,
    )

    manifest = textwrap.dedent(f"""\
        apiVersion: batch/v1
        kind: Job
        metadata:
          name: {name}
          namespace: {NAMESPACE}
          labels:
            app: agenticbench
            execution: {execution}
            model: {safe(model)}
            framework: {safe(framework)}
            benchmark: {safe(benchmark)}
        spec:
          ttlSecondsAfterFinished: 259200
          backoffLimit: 0
          template:
            metadata:
              labels:
                app: agenticbench
                execution: {execution}
                model: {safe(model)}
                framework: {safe(framework)}
                benchmark: {safe(benchmark)}
            spec:
              restartPolicy: Never
              volumes:
              - name: results-pvc
                persistentVolumeClaim:
                  claimName: agenticbench-results
              containers:
              - name: agenticbench
                image: python:3.12-slim
                command: ["/bin/bash", "-c"]
                args:
                  - |
                    set -euo pipefail
                    echo "=== {execution} AgenticBench cell: {model} / {framework} / {benchmark} ==="
                    echo "Node: $(hostname)"
                    apt-get update -qq
                    apt-get install -y -qq git 2>/dev/null
                    git clone --depth 1 https://${{GITHUB_PAT}}@github.com/ljbarker/AgenticBench.git /app
                    cd /app
                    export PIP_DEFAULT_TIMEOUT=120
                    export PIP_RETRIES=10
                    export PIP_DISABLE_PIP_VERSION_CHECK=1
                    pip install --quiet --timeout 120 --retries 10 -r requirements.txt
                    pip install --quiet --timeout 120 --retries 10 -e .
                    pip install --quiet --timeout 120 --retries 10 "crewai>=1.0.0" litellm
        __CONFIG_PATCH__
        __WAIT_FOR_DATA__
                    mkdir -p /results/logs
                    python scripts/run_experiments.py \\
                      --config {config} \\
                      --benchmark {benchmark} \\
                      --framework {framework} \\
                      --data-path /results/data \\
                      --db-path {db_path} \\
                      --log-file /results/logs/{name}.log
                    echo "Cell complete."
                env:
                - name: OPENAI_API_KEY
                  valueFrom:
                    secretKeyRef:
                      name: agenticbench-api-key
                      key: OPENAI_API_KEY
                - name: GITHUB_PAT
                  valueFrom:
                    secretKeyRef:
                      name: github-pat
                      key: token
                volumeMounts:
                - name: results-pvc
                  mountPath: /results
                resources:
        __RESOURCES__
    """)
    return (
        manifest
        .replace("__CONFIG_PATCH__", config_patch)
        .replace("__WAIT_FOR_DATA__", data_wait)
        .replace("__RESOURCES__", resource_yaml)
    )


def make_job(
    model: str,
    framework: str,
    benchmark: str,
    local_mode: str,
    *,
    task_limit: int | None,
    num_trials: int | None,
    timeout: int | None,
) -> str:
    if is_local_model(model) and local_mode == "gpu-job":
        return make_gpu_local_job(
            model,
            framework,
            benchmark,
            task_limit=task_limit,
            num_trials=num_trials,
            timeout=timeout,
        )
    return make_cpu_or_service_job(
        model,
        framework,
        benchmark,
        local_mode,
        task_limit=task_limit,
        num_trials=num_trials,
        timeout=timeout,
    )


def kubectl_binary() -> str:
    found = shutil.which("kubectl")
    if found:
        return found
    windows_winget = Path(r"C:\Users\Logan\AppData\Local\Microsoft\WinGet\Links\kubectl.exe")
    if windows_winget.exists():
        return str(windows_winget)
    return "kubectl"


def kubectl_env() -> dict[str, str]:
    env = os.environ.copy()
    krew_path = str(Path.home() / ".krew" / "bin")
    if Path(krew_path).exists():
        env["PATH"] = krew_path + os.pathsep + env.get("PATH", "")
    return env


def kubectl_apply(manifest: str, dry_run: bool) -> bool:
    name_line = next((line.strip() for line in manifest.splitlines() if line.strip().startswith("name:")), "")
    if dry_run:
        print(f"    {name_line} ...")
        return True

    result = subprocess.run(
        [kubectl_binary(), "apply", "--validate=false", "-f", "-"],
        input=manifest.encode(),
        capture_output=True,
        env=kubectl_env(),
    )
    output = (result.stdout + result.stderr).decode().strip()
    print(f"    {output}")
    return result.returncode == 0 or "unchanged" in output or "created" in output


def delete_jobs(execution: str | None) -> None:
    selector = "app=agenticbench"
    if execution:
        selector += f",execution={execution}"
    result = subprocess.run(
        [kubectl_binary(), "delete", "jobs", "-n", NAMESPACE, "-l", selector],
        capture_output=True,
        text=True,
        env=kubectl_env(),
    )
    print(result.stdout or result.stderr)


def resolve_models(model_set: str, explicit_models: list[str] | None) -> list[str]:
    if explicit_models:
        return explicit_models
    if model_set == "local3b":
        return LOCAL_3B_MODELS
    if model_set == "local7b":
        return LOCAL_7B_MODELS
    if model_set == "api":
        return API_MODELS
    return LOCAL_3B_MODELS + LOCAL_7B_MODELS + API_MODELS


def build_cells(
    models: list[str],
    frameworks: list[str],
    benchmarks: list[str],
    include_multiagent: bool,
) -> list[tuple[str, str, str]]:
    selected_frameworks = list(frameworks)
    if include_multiagent:
        selected_frameworks.extend(MULTIAGENT_FRAMEWORKS)

    return [
        (model, framework, benchmark)
        for model in models
        for framework in selected_frameworks
        for benchmark in benchmarks
        if (model, framework) in CONFIG_MAP
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--delete", action="store_true")
    parser.add_argument(
        "--delete-execution",
        choices=["gpu-job", "service", "api"],
        help="When deleting, restrict to one execution mode.",
    )
    parser.add_argument(
        "--model-set",
        default="local3b",
        choices=["local3b", "local7b", "api", "all"],
        help="Which model set to submit.",
    )
    parser.add_argument(
        "--local-mode",
        default="gpu-job",
        choices=["gpu-job", "service"],
        help="How to run local Ollama models on Nautilus.",
    )
    parser.add_argument("--include-multiagent", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--frameworks", nargs="+", default=ALL_FRAMEWORKS)
    parser.add_argument("--benchmarks", nargs="+", default=ALL_BENCHMARKS)
    parser.add_argument("--task-limit", type=int, help="Override config task_limit for submitted jobs.")
    parser.add_argument("--num-trials", type=int, help="Override config num_trials for submitted jobs.")
    parser.add_argument("--timeout", type=int, help="Override per-task timeout seconds for submitted jobs.")
    args = parser.parse_args()

    if args.delete:
        delete_jobs(args.delete_execution)
        return

    models = resolve_models(args.model_set, args.models)
    if args.model_set == "local7b" and not args.models:
        args.frameworks = ["langchain"]

    cells = build_cells(
        models=models,
        frameworks=args.frameworks,
        benchmarks=args.benchmarks,
        include_multiagent=args.include_multiagent,
    )

    print(f"Submitting {len(cells)} jobs to '{NAMESPACE}'")
    print(f"  local mode: {args.local_mode}")
    overrides = {
        "task_limit": args.task_limit,
        "num_trials": args.num_trials,
        "timeout": args.timeout,
    }
    if any(value is not None for value in overrides.values()):
        print(f"  overrides: {overrides}")
    if args.dry_run:
        print("[DRY RUN]\n")

    ok = failed = 0
    for model, framework, benchmark in cells:
        print(f"  {safe(model)}-{safe(framework)}-{safe(benchmark)}", end=" ")
        manifest = make_job(
            model,
            framework,
            benchmark,
            args.local_mode,
            task_limit=args.task_limit,
            num_trials=args.num_trials,
            timeout=args.timeout,
        )
        if kubectl_apply(manifest, args.dry_run):
            ok += 1
        else:
            failed += 1

    print(f"\nSubmitted: {ok}  Failed: {failed}")
    if not args.dry_run:
        print("\nMonitor:")
        print(f"  kubectl get jobs -n {NAMESPACE} -l app=agenticbench")
        print(f"  kubectl get pods -n {NAMESPACE} -l app=agenticbench")


if __name__ == "__main__":
    main()
