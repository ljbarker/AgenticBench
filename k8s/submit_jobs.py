#!/usr/bin/env python3
"""Submit AgenticBench experiment cells as Kubernetes Jobs on NRP Nautilus.

Architecture
------------
- An Ollama Deployment runs on a GPU node, serving local models.
- Experiment Jobs run on CPU nodes, connecting to Ollama via ClusterIP Service.
- All jobs write to a shared PVC (agenticbench-results).

Nautilus resource policy: limit/request ratio must be <= 1.2 for CPU and memory.

Usage
-----
    # Dry run
    python k8s/submit_jobs.py --dry-run

    # Submit all local model cells (3b models, all frameworks, all benchmarks)
    python k8s/submit_jobs.py --model-set local3b

    # Submit larger local models (7b/8b, langchain only)
    python k8s/submit_jobs.py --model-set local7b

    # Submit API model cells (gpt-oss, qwen3)
    python k8s/submit_jobs.py --model-set api

    # Submit everything
    python k8s/submit_jobs.py --model-set all

    # Delete all agenticbench jobs
    python k8s/submit_jobs.py --delete
"""
from __future__ import annotations

import argparse
import subprocess
import textwrap

NAMESPACE = "cal-poly-kurfess-ljbarker"

# ── Model sets ────────────────────────────────────────────────────────────────

LOCAL_3B_MODELS  = ["qwen2.5:3b", "llama3.2:3b"]
LOCAL_7B_MODELS  = ["qwen2.5:7b", "llama3.1:8b"]
API_MODELS       = ["gpt-oss", "qwen3"]

ALL_FRAMEWORKS   = ["langchain", "autogen", "crewai"]
ALL_BENCHMARKS   = ["math", "gsm8k", "humaneval", "mbpp", "hotpotqa", "2wikimultihop"]

# ── Config map ────────────────────────────────────────────────────────────────
# Local models use nautilus_* configs (api_base = http://ollama-service:11434/v1)
# API models use macos_* configs (api_base = https://ellm.nrp-nautilus.io/v1)

CONFIG_MAP: dict[tuple[str, str], str] = {
    # 3B local models — all three frameworks
    ("qwen2.5:3b",  "langchain"): "configs/nautilus_qwen25_3b_langchain.yaml",
    ("qwen2.5:3b",  "autogen"):   "configs/nautilus_qwen25_3b_autogen.yaml",
    ("qwen2.5:3b",  "crewai"):    "configs/nautilus_qwen25_3b_crewai.yaml",
    ("llama3.2:3b", "langchain"): "configs/nautilus_llama32_3b_langchain.yaml",
    ("llama3.2:3b", "autogen"):   "configs/nautilus_llama32_3b_autogen.yaml",
    ("llama3.2:3b", "crewai"):    "configs/nautilus_llama32_3b_crewai.yaml",
    # 7B/8B local models — langchain only (for efficiency)
    ("qwen2.5:7b",  "langchain"): "configs/nautilus_qwen25_7b_langchain.yaml",
    ("llama3.1:8b", "langchain"): "configs/nautilus_llama31_8b_langchain.yaml",
    # API models
    ("gpt-oss", "langchain"): "configs/macos_gptoss_langchain.yaml",
    ("gpt-oss", "autogen"):   "configs/macos_gptoss_autogen.yaml",
    ("gpt-oss", "crewai"):    "configs/macos_gptoss_crewai.yaml",
    ("qwen3",   "langchain"): "configs/macos_qwen3_langchain.yaml",
    ("qwen3",   "autogen"):   "configs/macos_qwen3_autogen.yaml",
    ("qwen3",   "crewai"):    "configs/macos_qwen3_crewai.yaml",
}

LOCAL_MODELS = LOCAL_3B_MODELS + LOCAL_7B_MODELS


def safe(s: str) -> str:
    return s.lower().replace(".", "-").replace(":", "-").replace("_", "-")


def make_job(model: str, framework: str, benchmark: str) -> str:
    job_name   = f"ab-{safe(model)}-{safe(framework)}-{safe(benchmark)}"
    config     = CONFIG_MAP[(model, framework)]
    is_local   = model in LOCAL_MODELS

    # Local model jobs need to reach the Ollama service — no GPU needed on the
    # experiment runner itself (Ollama handles GPU inference separately).
    # API model jobs just need network access.
    resources = textwrap.dedent("""\
                resources:
                  requests:
                    memory: "4Gi"
                    cpu: "2"
                  limits:
                    memory: "4800Mi"
                    cpu: "2400m"
    """)

    return textwrap.dedent(f"""\
        apiVersion: batch/v1
        kind: Job
        metadata:
          name: {job_name}
          namespace: {NAMESPACE}
          labels:
            app: agenticbench
            model: {safe(model)}
            framework: {safe(framework)}
            benchmark: {safe(benchmark)}
        spec:
          ttlSecondsAfterFinished: 259200
          backoffLimit: 0
          template:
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
                    set -e
                    echo "=== {model} / {framework} / {benchmark} on $(hostname) ==="
                    apt-get update -qq && apt-get install -y -qq git 2>/dev/null
                    git clone --depth 1 https://${{GITHUB_PAT}}@github.com/ljbarker/AgenticBench.git /app
                    cd /app
                    pip install --quiet -r requirements.txt
                    pip install --quiet -e .
                    pip install --quiet "crewai>=1.0.0" litellm
                    # Wait for benchmark data to be available on the PVC
                    echo "Waiting for benchmark data..."
                    for i in $(seq 1 60); do
                      if [ -f /results/data/math/math_test.jsonl ] && [ -f /results/data/gsm8k/gsm8k_test.jsonl ]; then
                        echo "Data ready."; break
                      fi
                      echo "  Waiting... ($i/60)"; sleep 30
                    done
                    mkdir -p /results/logs
                    python scripts/run_experiments.py \\
                      --config {config} \\
                      --benchmark {benchmark} \\
                      --framework {framework} \\
                      --data-path /results/data \\
                      --db-path /results/experiments_nautilus.db \\
                      --log-file /results/logs/{job_name}.log
                    echo "Done."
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
                  requests:
                    memory: "4Gi"
                    cpu: "2"
                  limits:
                    memory: "4800Mi"
                    cpu: "2400m"
    """)


def kubectl_apply(manifest: str, dry_run: bool) -> bool:
    if dry_run:
        lines = manifest.strip().splitlines()
        print(f"    {lines[3].strip()} ...")  # print the name line
        return True
    # Include kubelogin plugin path and skip schema validation to avoid
    # auth token refresh issues when called from a subprocess.
    kubectl_path = r"C:\Users\Logan\AppData\Local\Microsoft\WinGet\Links\kubectl.exe"
    krew_path = r"C:\Users\Logan\.krew\bin"
    import os
    env = os.environ.copy()
    env["PATH"] = krew_path + ";" + env.get("PATH", "")
    r = subprocess.run(
        [kubectl_path, "apply", "--validate=false", "-f", "-"],
        input=manifest.encode(),
        capture_output=True,
        env=env,
    )
    out = (r.stdout + r.stderr).decode().strip()
    print(f"    {out}")
    # "created" or "unchanged" both mean success
    return r.returncode == 0 or "unchanged" in out or "created" in out


def delete_jobs() -> None:
    r = subprocess.run(
        ["kubectl", "delete", "jobs", "-n", NAMESPACE, "-l", "app=agenticbench"],
        capture_output=True, text=True,
    )
    print(r.stdout or r.stderr)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--delete",  action="store_true")
    parser.add_argument("--model-set", default="local3b",
                        choices=["local3b", "local7b", "api", "all"],
                        help="Which model set to submit")
    parser.add_argument("--models",     nargs="+")
    parser.add_argument("--frameworks", nargs="+", default=ALL_FRAMEWORKS)
    parser.add_argument("--benchmarks", nargs="+", default=ALL_BENCHMARKS)
    args = parser.parse_args()

    if args.delete:
        delete_jobs(); return

    # Resolve model list
    if args.models:
        models = args.models
    elif args.model_set == "local3b":
        models = LOCAL_3B_MODELS
    elif args.model_set == "local7b":
        models = LOCAL_7B_MODELS
        args.frameworks = ["langchain"]   # 7b only tested with langchain
    elif args.model_set == "api":
        models = API_MODELS
    else:  # all
        models = LOCAL_3B_MODELS + LOCAL_7B_MODELS + API_MODELS

    cells = [
        (m, f, b)
        for m in models
        for f in args.frameworks
        for b in args.benchmarks
        if (m, f) in CONFIG_MAP
    ]

    print(f"Submitting {len(cells)} jobs to '{NAMESPACE}'")
    if args.dry_run:
        print("[DRY RUN]\n")

    ok = failed = 0
    for model, fw, bench in cells:
        print(f"  {safe(model)}-{safe(fw)}-{safe(bench)}", end=" ")
        if kubectl_apply(make_job(model, fw, bench), args.dry_run):
            ok += 1
        else:
            failed += 1

    print(f"\nSubmitted: {ok}  Failed: {failed}")
    if not args.dry_run:
        print(f"\nMonitor:")
        print(f"  kubectl get jobs -n {NAMESPACE} -l app=agenticbench")
        print(f"  kubectl get pods -n {NAMESPACE} -l app=agenticbench")


if __name__ == "__main__":
    main()
