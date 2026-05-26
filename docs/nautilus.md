# NRP Nautilus — Kubernetes & kubectl Guide

> Compiled from the official NRP Nautilus documentation: https://nrp.ai/documentation/

---

## Table of Contents

1. [What is NRP Nautilus?](#1-what-is-nrp-nautilus)
2. [Initial Setup & Access](#2-initial-setup--access)
   - 2.1 [Install kubectl](#21-install-kubectl)
   - 2.2 [Install kubelogin](#22-install-kubelogin)
   - 2.3 [Download the Nautilus kubeconfig](#23-download-the-nautilus-kubeconfig)
   - 2.4 [Authenticate and verify access](#24-authenticate-and-verify-access)
3. [Core Kubernetes Concepts](#3-core-kubernetes-concepts)
   - 3.1 [Namespaces](#31-namespaces)
   - 3.2 [Pods, Jobs, Deployments](#32-pods-jobs-deployments)
   - 3.3 [Resource Requests vs. Limits](#33-resource-requests-vs-limits)
   - 3.4 [Storage](#34-storage)
4. [Essential kubectl Commands](#4-essential-kubectl-commands)
5. [Running a Simple Pod](#5-running-a-simple-pod)
6. [Running Batch Jobs (Recommended)](#6-running-batch-jobs-recommended)
   - 6.1 [Minimal Job Example](#61-minimal-job-example)
   - 6.2 [Job Pulling Code from GitLab](#62-job-pulling-code-from-gitlab)
   - 6.3 [Job with Private GitLab Repo](#63-job-with-private-gitlab-repo)
   - 6.4 [Job with GPU Resources](#64-job-with-gpu-resources)
   - 6.5 [CPU-Only Jobs](#65-cpu-only-jobs)
7. [Persistent Storage (PVCs)](#7-persistent-storage-pvcs)
   - 7.1 [Temporary Storage (emptyDir)](#71-temporary-storage-emptydir)
   - 7.2 [Persistent Volume Claims (PVC)](#72-persistent-volume-claims-pvc)
   - 7.3 [Attaching a PVC to a Pod/Job](#73-attaching-a-pvc-to-a-podjob)
8. [Deployments (Long-Running Processes)](#8-deployments-long-running-processes)
9. [Debugging & Monitoring](#9-debugging--monitoring)
10. [Policies & Best Practices](#10-policies--best-practices)
11. [Running AgenticBench on Nautilus](#11-running-agenticbench-on-nautilus)
    - 11.1 [One-time cluster setup](#111-one-time-cluster-setup)
    - 11.2 [Submitting experiment jobs](#112-submitting-experiment-jobs)
    - 11.3 [Monitoring jobs](#113-monitoring-jobs)
    - 11.4 [Collecting results](#114-collecting-results)
    - 11.5 [Troubleshooting](#115-troubleshooting)

---

## 1. What is NRP Nautilus?

NRP Nautilus is a distributed Kubernetes (k8s) cluster spanning 75+ sites across the US (with additional sites in Asia and Europe). It provides shared HPC resources for research use, including:

| Resource        | Range                     |
|-----------------|---------------------------|
| CPUs            | 16–384 cores/node         |
| GPUs            | Up to 16/node             |
| FPGAs           | Up to 4/node              |
| RAM             | 16 GB–1.6 TB/node         |
| Local Disk      | 107 GB–17.8 TB/node       |

- Real-time resource availability: https://nrp.ai/viz/resources
- Cluster Grafana dashboard: https://grafana.nrp-nautilus.io

---

## 2. Initial Setup & Access

### 2.1 Install kubectl

Install `kubectl` from the official Kubernetes instructions for your OS:
https://kubernetes.io/docs/tasks/tools/install-kubectl/

### 2.2 Install kubelogin

`kubelogin` is **required** — the Nautilus kubeconfig will not work without it.

**Linux / macOS (using curl, jq, unzip):**

```bash
# Set architecture (amd64 or arm64)
OS_ARCHITECTURE="$(dpkg --print-architecture)"   # Ubuntu/Debian
# OS_ARCHITECTURE="arm64"                        # Apple Silicon
OS_NAME="linux"                                  # Change to "darwin" for macOS

KUBELOGIN_VERSION="$(curl -fsSL "https://api.github.com/repos/int128/kubelogin/releases/latest" | jq -r '.tag_name')"

curl -o kubelogin.zip -fSL \
  "https://github.com/int128/kubelogin/releases/download/${KUBELOGIN_VERSION}/kubelogin_${OS_NAME}_${OS_ARCHITECTURE}.zip"

unzip kubelogin.zip kubelogin
chmod +x ./kubelogin
sudo mv ./kubelogin /usr/local/bin/kubectl-oidc_login
sudo chown root: /usr/local/bin/kubectl-oidc_login
rm -f kubelogin.zip
```

### 2.3 Download the Nautilus kubeconfig

Create the `~/.kube` directory if it doesn't exist, then download the config:

```bash
mkdir -p ~/.kube
curl -o ~/.kube/config -fSL "https://nrp.ai/config"
```

### 2.4 Authenticate and verify access

```bash
# List available contexts — you should see "nautilus"
kubectl config get-contexts

# Switch to nautilus context (if you have multiple clusters)
kubectl config use-context nautilus

# Set your default namespace (replace <your-namespace>)
kubectl config set-context nautilus --namespace=<your-namespace>

# Trigger authentication (opens browser via CILogon)
kubectl get nodes

# Verify namespace access
kubectl get pods -n <your-namespace>
# Expected: "No resources found in <namespace>." if nothing is running
```

**Common kubelogin fixes:**

```bash
# No local browser (e.g., remote SSH):
--grant-type=device-code --skip-open-browser

# WSL (Windows Subsystem for Linux) — point to Windows Chrome:
--browser-command="/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"

# Port already in use:
--listen-address=0.0.0.0:18000
```

**Example kubeconfig args snippet for WSL:**
```yaml
args:
  - oidc-login
  - get-token
  - --browser-command="/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
  - --listen-address=0.0.0.0:18000
  - --token-cache-storage=disk
```

**Refresh your access token** (e.g., after being added to a new namespace):
```bash
kubectl oidc-login clean
kubectl get nodes   # triggers new token fetch
```

---

## 3. Core Kubernetes Concepts

### 3.1 Namespaces

A **namespace** is an isolated environment in the cluster in which your pods run. You must be a member of at least one namespace to use Nautilus.

- Students: ask your supervisor to add you to their namespace via the [Namespaces Manager](https://nrp.ai/namespaces).
- Faculty/researchers/postdocs: request namespace admin status via [Matrix](https://nrp.ai/contact).

```bash
# List pods in a specific namespace
kubectl get pods -n <namespace>

# Set a default namespace for your context
kubectl config set-context nautilus --namespace=<namespace>
```

### 3.2 Pods, Jobs, Deployments

| Feature        | Job                         | Pod                         | Deployment                          |
|----------------|-----------------------------|-----------------------------|-------------------------------------|
| Description    | Runs to completion          | Single container instance   | Manages replicated, long-lived pods |
| Failure handling | Retries up to backoffLimit | Not restarted automatically | Auto-restarts failed pods           |
| Max runtime    | Unlimited (to completion)   | 6 hours max                 | 2 weeks                             |
| Max resources  | Specified in spec           | 2 GPUs, 32 GB RAM, 16 CPU   | Specified in spec                   |
| Best for       | Batch compute, experiments  | Quick interactive testing   | Long-running idle services          |

> **In almost every case, Jobs are the preferred way to run work on Nautilus.**

### 3.3 Resource Requests vs. Limits

Every pod/job spec must include both `requests` and `limits`:

- **`requests`**: Minimum guaranteed resources (used by the scheduler to place your pod on a node)
- **`limits`**: Maximum resources allowed (exceeding memory limit → OOMKilled; exceeding CPU limit → throttled)

```yaml
resources:
  requests:
    memory: "2Gi"
    cpu: "1"
    nvidia.com/gpu: "1"      # for GPU jobs
  limits:
    memory: "8Gi"
    cpu: "4"
    nvidia.com/gpu: "1"
```

### 3.4 Storage

| Type              | Description                                                   | Persistence          |
|-------------------|---------------------------------------------------------------|----------------------|
| `emptyDir`        | Temporary scratch space shared between containers in a pod    | Lost when pod stops  |
| PersistentVolumeClaim (PVC) | Durable Ceph-backed network storage                | Survives pod restarts|
| Local Storage     | Node-local disk (fast, but not portable or durable)           | Lost if node fails   |
| Object Storage    | S3-compatible via MinIO (not covered here)                    | Durable              |

> **Warning:** Pods writing more than **50Gi** to an `emptyDir` without declaring `ephemeral-storage` in their resource spec may be **evicted**.

---

## 4. Essential kubectl Commands

```bash
# --- Context / Namespace ---
kubectl config get-contexts                    # List contexts
kubectl config use-context nautilus           # Switch to Nautilus context
kubectl config set-context nautilus --namespace=<ns>  # Set default namespace

# --- Inspect cluster ---
kubectl get nodes                             # List all cluster nodes
kubectl get nodes -o wide                     # Nodes with extra info (IPs, OS, etc.)

# --- Pods ---
kubectl get pods                              # List pods in current namespace
kubectl get pods -n <namespace>              # List pods in specific namespace
kubectl get pods -o wide                     # Pods with node placement info
kubectl describe pod <pod-name>             # Full details + events for a pod
kubectl logs <pod-name>                      # Stdout/stderr logs
kubectl logs <pod-name> -c tainer>      # Logs from a specific container
kubectl logs -f <pod-name>                  # Stream logs in real time
kubectl exec -it <pod-name> -- /bin/bash    # Open interactive shell in pod
kubectl exec -it <pod-name> -- /bin/ash     # For Alpine-based images
kubectl delete pod <pod-name>               # Delete a pod

# --- Jobs ---
kubectl get jobs                             # List all jobs
kubectl get jobs -o wide
kubectl describe job <job-name>
kubectl logs <job-pod-name>                  # Logs from the job's pod
kubectl delete job <job-name>               # Delete job + its pods

# --- Deployments ---
kubectl get deployments
kubectl describe deployment <dep-name>
kubectl delete deployment <dep-name>

# --- Events ---
kubectl get events --sort-by=.metadata.creationTimestamp

# --- Apply / Create / Delete from YAML ---
kubectl create -f <file.yaml>               # Create resource from YAML
kubectl apply -f <file.yaml>                # Create or update resource
kubectl delete -f <file.yaml>               # Delete resources defined in YAML

# --- PVCs ---
kubectl get pvc                              # List Persistent Volume Claims
kubectl get pvc -o wide
kubectl delete pvc <pvc-name>

# --- Secrets ---
kubectl get secrets
kubectl create secret generic <name> --from-literal=key=value
```

---

## 5. Running a Simple Pod

Use pods for **quick interactive debugging only**. Single pods are deleted after **6 hours**.

**`pod1.yaml`:**
```yaml
apiVersion: v1
kind: Pod
metadata:
  name: test-pod
spec:
  containers:
  - name: mypod
    image: ubuntu
    resources:
      limits:
        memory: 100Mi
        cpu: 100m
      requests:
        memory: 100Mi
        cpu: 100m
    command: ["sh", "-c", "echo 'Im a new pod' && sleep infinity"]
```

```bash
# Launch the pod
kubectl create -f pod1.yaml

# Check status
kubectl get pods
kubectl describe pod test-pod

# View logs
kubectl logs test-pod

# Open a shell inside the pod
kubectl exec -it test-pod -- /bin/bash

# Clean up
kubectl delete pod test-pod
# OR
kubectl delete -f pod1.yaml
```

> **Remember:** All data inside a pod is **lost** when the pod stops. This is by design — pods are stateless. Use PVCs for persistent data.

---

## 6. Running Batch Jobs (Recommended)

Jobs are the **primary workload type** on Nautilus. A job runs a pod to completion, retries on failure, and preserves logs after finishing. Completed pods are kept for **1 week** (604800 seconds) by default.

> **CRITICAL:** Never use `sleep infinity` or any command that runs indefinitely inside a Job. This is against cluster policy and can result in a ban.

### 6.1 Minimal Job Example

**`job.yaml`:**
```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: pi
spec:
  template:
    spec:
      containers:
      - name: pi
        image: perl
        command: ["perl", "-Mbignum=bpi", "-wle", "print bpi(2000)"]
        resources:
          limits:
            memory: 200Mi
            cpu: 1
          requests:
            memory: 50Mi
            cpu: 50m
      restartPolicy: Never
  backoffLimit: 4
```

```bash
kubectl create -f job.yaml

# Monitor the job
kubectl get jobs
kubectl get pods

# View output once completed
kubectl logs pi-<pod-hash>

# Clean up
kubectl delete job pi
```

### 6.2 Job Pulling Code from GitLab

This pattern uses an **initContainer** to clone your code from GitLab before the main container runs. Both containers share a temporary `emptyDir` volume.

**`git-job.yaml`:**
```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: myapp
spec:
  template:
    spec:
      containers:
      - name: demo
        image: gitlab-registry.nrp-nautilus.io/prp/jupyter-stack/prp
        command:
          - "python"
        args:
          - "/opt/repo/REPONAME/my_script.py"
          - "arg_job_to_run"
        volumeMounts:
        - name: git-repo
          mountPath: /opt/repo
        resources:
          limits:
            memory: 6Gi
            cpu: "6"
            nvidia.com/gpu: "1"
          requests:
            memory: 4Gi
            cpu: "1"
            nvidia.com/gpu: "1"
      initContainers:
      - name: init-clone-repo
        image: alpine/git
        args:
          - clone
          - --single-branch
          - https://gitlab.nrp-nautilus.io/USERNAME/REPONAME
          - /opt/repo/REPONAME
        volumeMounts:
        - name: git-repo
          mountPath: /


---

## 11. Running AgenticBench on Nautilus

AgenticBench ships a `k8s/` directory with everything needed to run API, local Ollama, and multi-agent experiment cells on NRP Nautilus. Each `(model, framework, benchmark)` cell becomes a finite Kubernetes Job that writes results to a shared PVC.

The cluster workflow follows the current NRP guidance:

- Use Jobs for batch computation and avoid `sleep`/manual-interactive jobs: https://nrp.ai/documentation/userdocs/running/jobs
- Request GPUs with `nvidia.com/gpu: "1"` unless a special GPU type is required: https://nrp.ai/documentation/userdocs/running/gpu-pods
- Keep CPU, memory, and ephemeral-storage limits within 20% of requests: https://nrp.ai/documentation/userdocs/start/policies/
- Use CephFS (`ReadWriteMany`) for shared results/data and RBD (`ReadWriteOnce`) for single-pod model caches: https://nrp.ai/documentation/userdocs/storage/ceph/

### Local-model execution modes

`k8s/submit_jobs.py` supports two local Ollama modes:

| Mode | Use for | Energy interpretation |
|---|---|---|
| `--local-mode gpu-job` | Thesis local-model energy measurements | Starts Ollama inside each GPU Job, requests one GPU, and measures the same container with RAPL + `nvidia-smi` when available. Results go to `/results/experiments_nautilus_gpu.db`. |
| `--local-mode service` | Throughput/correctness smoke runs | CPU experiment Jobs call the shared `ollama-service` Deployment. Per-cell energy excludes the Ollama GPU server, so do not use these rows as local-model energy evidence. Results go to `/results/experiments_nautilus_service.db`. |

API-model jobs continue to use the NRP OpenAI-compatible endpoint and write to `/results/experiments_nautilus.db`.

### 11.1 One-time cluster setup

**Step 1 — Create the results PVC**

```bash
kubectl apply -f k8s/pvc-results.yaml
```

This creates a 5 Gi `ReadWriteMany` Ceph volume (`agenticbench-results`) that all experiment jobs mount at `/results`. The SQLite database, benchmark data, and per-job logs all live here.

**Optional - Create the shared service-mode model PVC**

```bash
kubectl apply -f k8s/pvc-models.yaml
```

This creates a 50 Gi `ReadWriteOnce` RBD volume (`agenticbench-models`) used only by the shared `ollama` Deployment in service mode. GPU-local Jobs instead use per-job `emptyDir` model caches with explicit `ephemeral-storage` requests.

**Step 2 — Create the API key secret**

```bash
kubectl create secret generic agenticbench-api-key \
  --from-literal=OPENAI_API_KEY=<your-key> \
  -n cal-poly-kurfess-ljbarker
```

All experiment jobs read `OPENAI_API_KEY` from this secret via `secretKeyRef`. Never put the key directly in a manifest.

**Step 3 — Create the GitHub PAT secret**

```bash
kubectl create secret generic github-pat \
  --from-literal=token=<your-github-pat> \
  -n cal-poly-kurfess-ljbarker
```

Each experiment job clones the private `ljbarker/AgenticBench` repository at runtime using this token. The token is injected as the `GITHUB_PAT` environment variable via `secretKeyRef` and embedded in the clone URL (`https://$GITHUB_PAT@github.com/...`). Never put the token directly in a manifest.

The PAT needs at minimum `repo` (read) scope. Generate one at GitHub → Settings → Developer settings → Personal access tokens.

**Step 4 — Download benchmark data to the PVC**

```bash
kubectl apply -f k8s/job-download-data.yaml

# Wait for it to complete
kubectl get jobs -n cal-poly-kurfess-ljbarker -w

# Check logs
kubectl logs -n cal-poly-kurfess-ljbarker -l job-name=agenticbench-download-data
```

This one-time job clones the repo, runs `scripts/download_data.py`, and copies all benchmark data to `/results/data` on the PVC. The 2WikiMultihopQA step intentionally streams only the first 1,000 validation records so the data-staging Job can stay within modest NRP memory limits instead of materializing the full 682 MB dataset. Experiment jobs poll for `/results/data/math/math_test.jsonl` and `/results/data/gsm8k/gsm8k_test.jsonl` before starting.

**Optional - Start shared Ollama service mode**

```bash
kubectl apply -f k8s/ollama-deployment.yaml
kubectl get deployment,svc -n cal-poly-kurfess-ljbarker -l app=ollama
```

Use this only with `--local-mode service`. GPU-local jobs start their own temporary Ollama server and do not need the shared Deployment.

### 11.2 Submitting experiment jobs

`k8s/submit_jobs.py` generates and submits one Kubernetes Job manifest per experiment cell using `kubectl apply`.

```bash
# Dry run — print what would be submitted (no cluster changes)
python k8s/submit_jobs.py --dry-run

# Submit all local 3B single-agent cells as GPU-local energy jobs
python k8s/submit_jobs.py --model-set local3b --local-mode gpu-job

# Submit a small smoke run before spending a full GPU allocation
python k8s/submit_jobs.py --models qwen2.5:3b --frameworks langchain \
  --benchmarks humaneval --local-mode gpu-job --task-limit 5 --num-trials 1 --timeout 90

# Submit 7B/8B LangChain local cells as GPU-local energy jobs
python k8s/submit_jobs.py --model-set local7b --local-mode gpu-job

# Submit API-model cells
python k8s/submit_jobs.py --model-set api

# Submit a subset
python k8s/submit_jobs.py --models qwen2.5:3b --frameworks langchain --benchmarks math gsm8k

# Include AutoGen Planner+Executor multi-agent cells where configs exist
python k8s/submit_jobs.py --model-set all --include-multiagent --benchmarks math gsm8k

# Delete all running/completed agenticbench jobs
python k8s/submit_jobs.py --delete

# Delete only GPU-local jobs
python k8s/submit_jobs.py --delete --delete-execution gpu-job
```

**CLI flags:**

| Flag | Default | Description |
| --- | --- | --- |
| `--dry-run` | false | Print manifests without submitting |
| `--delete` | false | Delete all jobs with `app=agenticbench` label |
| `--delete-execution` | none | Restrict deletion to `gpu-job`, `service`, or `api` jobs |
| `--model-set` | `local3b` | Select `local3b`, `local7b`, `api`, or `all` |
| `--local-mode` | `gpu-job` | Select `gpu-job` or `service` for local Ollama models |
| `--include-multiagent` | false | Include `autogen_multiagent` cells where configs exist |
| `--models` | from `--model-set` | Restrict to specific models |
| `--frameworks` | all | Restrict to specific frameworks |
| `--benchmarks` | all | Restrict to specific benchmarks |
| `--task-limit` | config value | Override `task_limit` in the cloned config for submitted jobs |
| `--num-trials` | config value | Override `num_trials` in the cloned config for submitted jobs |
| `--timeout` | config value | Override per-task timeout seconds in the cloned config for submitted jobs |

Each submitted API/service job:

- Clones the repo from GitHub at runtime (`python:3.12-slim` base image)
- Installs all dependencies from `requirements.txt`, then installs the package in editable mode (`pip install -e .`), then installs `crewai` and `litellm`
- Waits up to 30 minutes for benchmark data to appear on the PVC
- Runs `scripts/run_experiments.py` for its assigned cell
- Writes API results to `/results/experiments_nautilus.db` or service-mode local results to `/results/experiments_nautilus_service.db`
- Writes a per-job log to `/results/logs/<job-name>.log`
- Is labelled `app=agenticbench` for easy bulk selection
- Has `backoffLimit: 0` so failures are inspected and re-submitted manually
- Keeps completed pod logs for 3 days (`ttlSecondsAfterFinished: 259200`)

Each submitted GPU-local job:

- Uses `ollama/ollama:latest`, starts `ollama serve`, pulls exactly the requested model, then runs AgenticBench in the same container
- Requests one GPU (`nvidia.com/gpu: "1"`), 16-24 Gi RAM, and 30-45 Gi ephemeral storage depending on model size
- Uses a per-job `emptyDir` model cache so multiple GPU Jobs do not fight over a `ReadWriteOnce` model PVC
- Rewrites the cloned config to use `api_base: http://localhost:11434/v1`; runtime override flags are applied to the cloned config only
- Prints the effective runtime config before execution, which is useful for confirming smoke-test overrides in pod logs
- Writes results to `/results/experiments_nautilus_gpu.db`
- Allows the profiler to capture RAPL CPU package energy plus `nvidia-smi` GPU power when both are available; if the node/container does not expose RAPL powercap, the row records `psutil+nvidia-smi` and keeps `is_estimated=True`

### 11.3 Monitoring jobs

```bash
# List all agenticbench jobs and their status
kubectl get jobs -n cal-poly-kurfess-ljbarker -l app=agenticbench

# List pods (shows Running / Completed / Error)
kubectl get pods -n cal-poly-kurfess-ljbarker -l app=agenticbench -o wide

# Stream logs from a specific job's pod
kubectl logs -n cal-poly-kurfess-ljbarker -l job-name=ab-gpt-oss-langchain-math -f

# GPU-local job names use abg-...
kubectl logs -n cal-poly-kurfess-ljbarker -l job-name=abg-qwen2-5-3b-langchain-math -f

# Describe a job for events and status
kubectl describe job ab-gpt-oss-langchain-math -n cal-poly-kurfess-ljbarker

# Watch all events (useful for debugging scheduling failures)
kubectl get events -n cal-poly-kurfess-ljbarker --sort-by=.metadata.creationTimestamp
```

API and service-mode job names follow `ab-<model>-<framework>-<benchmark>`. GPU-local job names use `abg-<model>-<framework>-<benchmark>`. Dots, colons, and underscores are replaced by hyphens.

### 11.4 Collecting results

When jobs are complete, copy the SQLite database from the PVC to your local machine using the collector pod:

```bash
# 1. Spin up a lightweight pod that mounts the PVC
kubectl apply -f k8s/collect_results.yaml

# 2. Wait for it to be Running
kubectl get pod agenticbench-collector -n cal-poly-kurfess-ljbarker -w

# 3. Copy the database
kubectl cp cal-poly-kurfess-ljbarker/agenticbench-collector:/results/experiments_nautilus_gpu.db \
  results/experiments_nautilus_gpu.db

kubectl cp cal-poly-kurfess-ljbarker/agenticbench-collector:/results/experiments_nautilus.db \
  results/experiments_nautilus.db

# 4. Clean up the collector pod
kubectl delete pod agenticbench-collector -n cal-poly-kurfess-ljbarker
```

Once you have a database locally, use the standard analysis tools:

```bash
python scripts/analyze_results.py --db-path results/experiments_nautilus_gpu.db
python scripts/analyze_results.py --db-path results/experiments_nautilus.db
python scripts/_extract_results.py  # flat results table for thesis analysis
```

### 11.5 Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| Pod stuck in `Pending` | Insufficient cluster resources | Check [resource availability](https://nrp.ai/viz/resources); reduce CPU/memory requests |
| `ImagePullBackOff` | Base image unavailable | Switch to a mirror or pre-pull the image |
| `OOMKilled` | Job exceeded memory limit | Increase `limits.memory` in the manifest |
| `Error: secret not found` | API key secret missing | Run the `kubectl create secret` command in step 2 |
| DB write conflicts | Multiple jobs writing simultaneously | The PVC uses `ReadWriteMany` (CephFS); SQLite WAL mode handles concurrent writes |
| Job completed but no DB row | `run_experiments.py` error | Check `/results/logs/<job-name>.log` via the collector pod |
| Job stuck in `Running` for 30+ min before experiment starts | `job-download-data` hasn't finished yet | Check its logs; jobs poll for data up to 30 min then proceed regardless |
| Pip download timeout | Transient PyPI/files.pythonhosted.org read timeout | Re-submit the job; generated manifests set `PIP_DEFAULT_TIMEOUT=120` and `--retries 10` to reduce this failure mode |
| GPU-local job evicted | Model cache or pip installs exceeded ephemeral storage | Increase the `ephemeral-storage` request/limit in `k8s/submit_jobs.py` while keeping limit <= 1.2x request |
| GPU-local job has low GPU energy | Ollama did not use the assigned GPU or `nvidia-smi` is unavailable | Check the pod log for `nvidia-smi`, Ollama model loading, and GPU scheduling events |
