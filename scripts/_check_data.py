"""Check what data files exist and their formats."""
import json
from pathlib import Path

data_root = Path("data")

# Check hotpotqa
f = data_root / "hotpotqa" / "hotpot_dev_distractor_v1.json"
if f.exists():
    with f.open() as fh:
        data = json.load(fh)
    print(f"hotpotqa (distractor): {len(data)} records")
    print(f"  keys: {list(data[0].keys())}")
    print(f"  _id: {data[0].get('_id', 'MISSING')}")
    print(f"  answer: {data[0].get('answer', 'MISSING')}")
else:
    print("hotpotqa: MISSING")

# Check gsm8k
f2 = data_root / "gsm8k" / "gsm8k_test.jsonl"
if f2.exists():
    with f2.open() as fh:
        lines = [json.loads(l) for l in fh if l.strip()]
    print(f"\ngsm8k: {len(lines)} records")
    print(f"  keys: {list(lines[0].keys())}")
else:
    print("\ngsm8k: MISSING")

# Check math
f3 = data_root / "math" / "math_test.jsonl"
if f3.exists():
    with f3.open() as fh:
        lines = [json.loads(l) for l in fh if l.strip()]
    print(f"\nmath: {len(lines)} records")
    print(f"  keys: {list(lines[0].keys())}")
else:
    print("\nmath: MISSING")

# Check humaneval
f4 = data_root / "humaneval" / "humaneval_test.jsonl"
if f4.exists():
    with f4.open() as fh:
        lines = [json.loads(l) for l in fh if l.strip()]
    print(f"\nhumaneval: {len(lines)} records")
    print(f"  keys: {list(lines[0].keys())}")
else:
    print("\nhumaneval: MISSING")

# Check mbpp
f5 = data_root / "mbpp" / "mbpp_test.jsonl"
if f5.exists():
    with f5.open() as fh:
        lines = [json.loads(l) for l in fh if l.strip()]
    print(f"\nmbpp: {len(lines)} records")
else:
    print("\nmbpp: MISSING")

# Check 2wikimultihop
f6 = data_root / "2wikimultihop" / "2wikimultihop_test.json"
if f6.exists():
    with f6.open(encoding="utf-8") as fh:
        data = json.load(fh)
    print(f"\n2wikimultihop: {len(data)} records")
else:
    print("\n2wikimultihop: MISSING")
