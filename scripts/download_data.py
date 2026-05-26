"""Download all benchmark datasets from HuggingFace and write them in the
exact formats expected by the AgenticBench benchmark loaders.

Outputs
-------
data/hotpotqa/hotpotqa_test.json
    JSON array. Each item: {_id, question, answer}
    Source: hotpotqa/hotpot_qa (distractor config), validation split

data/math/math_test.jsonl
    JSONL. Each item: {id, problem, solution, level}
    Source: hendrycks/competition_mathematics, test split

data/humaneval/humaneval_test.jsonl
    JSONL. Each item: {task_id, prompt, entry_point, test}
    Source: openai/openai_humaneval, test split
"""
from __future__ import annotations

from itertools import islice
import json
import os
from pathlib import Path

from datasets import load_dataset  # type: ignore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _file_size_kb(path: Path) -> float:
    return path.stat().st_size / 1024


# ---------------------------------------------------------------------------
# HotpotQA
# ---------------------------------------------------------------------------

def download_hotpotqa(data_root: Path) -> None:
    print("=== HotpotQA ===")
    print("Loading hotpotqa/hotpot_qa (distractor, validation split) from HuggingFace …")

    # The legacy un-namespaced dataset id ("hotpot_qa") now fails with newer
    # huggingface_hub releases, which require namespace/name repository ids.
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")

    out_dir = data_root / "hotpotqa"
    _mkdir(out_dir)
    out_file = out_dir / "hotpotqa_test.json"

    records = []
    for item in dataset:
        records.append(
            {
                "_id": item["id"],
                "question": item["question"],
                "answer": item["answer"],
            }
        )

    with out_file.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)

    print(f"  Written: {out_file}")
    print(f"  Records: {len(records):,}")
    print(f"  Size:    {_file_size_kb(out_file):.1f} KB")
    print()


# ---------------------------------------------------------------------------
# MATH
# ---------------------------------------------------------------------------

_MATH_CONFIGS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]


def download_math(data_root: Path) -> None:
    print("=== MATH ===")
    print("Loading EleutherAI/hendrycks_math (all subjects, test split) from HuggingFace …")
    print("  Note: hendrycks/competition_mathematics was renamed; using EleutherAI/hendrycks_math")

    out_dir = data_root / "math"
    _mkdir(out_dir)
    out_file = out_dir / "math_test.jsonl"

    count = 0
    with out_file.open("w", encoding="utf-8") as fh:
        for config in _MATH_CONFIGS:
            print(f"  Downloading subject: {config} …")
            dataset = load_dataset("EleutherAI/hendrycks_math", config, split="test")
            for item in dataset:
                record = {
                    "id": f"math_{count}",
                    "problem": item["problem"],
                    "solution": item["solution"],
                    "level": item["level"],
                    "type": item.get("type", config),
                }
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1

    print(f"  Written: {out_file}")
    print(f"  Records: {count:,}")
    print(f"  Size:    {_file_size_kb(out_file):.1f} KB")
    print()


# ---------------------------------------------------------------------------
# HumanEval
# ---------------------------------------------------------------------------

def download_humaneval(data_root: Path) -> None:
    print("=== HumanEval ===")
    print("Loading openai/openai_humaneval (test split) from HuggingFace …")

    dataset = load_dataset("openai/openai_humaneval", split="test")

    out_dir = data_root / "humaneval"
    _mkdir(out_dir)
    out_file = out_dir / "humaneval_test.jsonl"

    count = 0
    with out_file.open("w", encoding="utf-8") as fh:
        for item in dataset:
            record = {
                "task_id": item["task_id"],
                "prompt": item["prompt"],
                "entry_point": item["entry_point"],
                "test": item["test"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"  Written: {out_file}")
    print(f"  Records: {count:,}")
    print(f"  Size:    {_file_size_kb(out_file):.1f} KB")
    print()


# ---------------------------------------------------------------------------
# GSM8K
# ---------------------------------------------------------------------------

def download_gsm8k(data_root: Path) -> None:
    print("=== GSM8K ===")
    print("Loading openai/gsm8k (main config, test split) from HuggingFace …")

    dataset = load_dataset("openai/gsm8k", "main", split="test")

    out_dir = data_root / "gsm8k"
    _mkdir(out_dir)
    out_file = out_dir / "gsm8k_test.jsonl"

    count = 0
    with out_file.open("w", encoding="utf-8") as fh:
        for i, item in enumerate(dataset):
            record = {
                "id": f"gsm8k_{i}",
                "question": item["question"],
                "answer": item["answer"],
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"  Written: {out_file}")
    print(f"  Records: {count:,}")
    print(f"  Size:    {_file_size_kb(out_file):.1f} KB")
    print()


# ---------------------------------------------------------------------------
# MBPP
# ---------------------------------------------------------------------------

def download_mbpp(data_root: Path) -> None:
    print("=== MBPP ===")
    print("Loading google-research-datasets/mbpp (test split) from HuggingFace …")

    dataset = load_dataset("google-research-datasets/mbpp", split="test")

    out_dir = data_root / "mbpp"
    _mkdir(out_dir)
    out_file = out_dir / "mbpp_test.jsonl"

    count = 0
    with out_file.open("w", encoding="utf-8") as fh:
        for item in dataset:
            test_list = item.get("test_list", [])
            # HF dataset may store test_list as a list already; ensure it is
            if isinstance(test_list, str):
                test_list = [test_list]
            record = {
                "task_id": item["task_id"],
                "text": item["text"],
                "code": item["code"],
                "test_list": test_list,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"  Written: {out_file}")
    print(f"  Records: {count:,}")
    print(f"  Size:    {_file_size_kb(out_file):.1f} KB")
    print()


# ---------------------------------------------------------------------------
# 2WikiMultihopQA
# ---------------------------------------------------------------------------

_TWOWIKI_SAMPLE_SIZE = 1_000


def download_2wikimultihop(data_root: Path) -> None:
    print("=== 2WikiMultihopQA ===")
    print(
        "Streaming voidful/2WikiMultiHopQA "
        f"(first {_TWOWIKI_SAMPLE_SIZE:,} validation records) from HuggingFace ..."
    )

    dataset = load_dataset(
        "voidful/2WikiMultiHopQA",
        split="validation",
        streaming=True,
    )

    out_dir = data_root / "2wikimultihop"
    _mkdir(out_dir)
    out_file = out_dir / "2wikimultihop_test.json"

    records = []
    for item in islice(dataset, _TWOWIKI_SAMPLE_SIZE):
        records.append(
            {
                "_id": item.get("_id") or item.get("id", ""),
                "question": item["question"],
                "answer": item["answer"],
                "type": item.get("type", ""),
            }
        )

    with out_file.open("w", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False, indent=2)

    print(f"  Written: {out_file}")
    print(f"  Records: {len(records):,}")
    if len(records) < _TWOWIKI_SAMPLE_SIZE:
        print(f"  Warning: expected {_TWOWIKI_SAMPLE_SIZE:,} records from stream")
    print(f"  Size:    {_file_size_kb(out_file):.1f} KB")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # Resolve data/ relative to the AgenticBench project root (one level up from scripts/)
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    data_root = project_root / "data"

    print(f"Project root : {project_root}")
    print(f"Data root    : {data_root}")
    print()

    download_hotpotqa(data_root)
    download_math(data_root)
    download_humaneval(data_root)
    download_gsm8k(data_root)
    download_mbpp(data_root)
    download_2wikimultihop(data_root)

    print("=== Summary ===")
    files = [
        data_root / "hotpotqa" / "hotpotqa_test.json",
        data_root / "math" / "math_test.jsonl",
        data_root / "humaneval" / "humaneval_test.jsonl",
        data_root / "gsm8k" / "gsm8k_test.jsonl",
        data_root / "mbpp" / "mbpp_test.jsonl",
        data_root / "2wikimultihop" / "2wikimultihop_test.json",
    ]
    for f in files:
        if f.exists():
            # Count records
            if f.suffix == ".json":
                with f.open("r", encoding="utf-8") as fh:
                    n = len(json.load(fh))
            else:
                with f.open("r", encoding="utf-8") as fh:
                    n = sum(1 for line in fh if line.strip())
            print(f"  {f.relative_to(project_root)}  —  {n:,} records  ({_file_size_kb(f):.1f} KB)")
        else:
            print(f"  MISSING: {f.relative_to(project_root)}")

    print()
    print("All benchmark data files are ready.")


if __name__ == "__main__":
    main()
