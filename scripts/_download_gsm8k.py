"""Download GSM8K test data."""
import json
import pathlib
import urllib.request

out = pathlib.Path("data/gsm8k")
out.mkdir(parents=True, exist_ok=True)

url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
print(f"Downloading GSM8K from {url}...")
try:
    req = urllib.request.Request(url, headers={"User-Agent": "AgenticBench/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read().decode()
    (out / "gsm8k_test.jsonl").write_text(data, encoding="utf-8")
    lines = [l for l in data.splitlines() if l.strip()]
    print(f"Downloaded {len(lines)} GSM8K test items to data/gsm8k/gsm8k_test.jsonl")
except Exception as e:
    print(f"Download failed: {e}")
    print("Creating sample data for testing...")
    samples = [
        {"id": "0", "question": "Janet has 3 apples. She buys 5 more. How many does she have?",
         "answer": "Janet starts with 3 apples.\nShe buys 5 more.\n3 + 5 = 8\n#### 8"},
        {"id": "1", "question": "A store has 24 items. They sell 9. How many remain?",
         "answer": "24 - 9 = 15\n#### 15"},
        {"id": "2", "question": "Tom earns 12 dollars per hour. He works 8 hours. How much does he earn?",
         "answer": "12 * 8 = 96\n#### 96"},
        {"id": "3", "question": "A box has 6 rows of 7 eggs. How many eggs total?",
         "answer": "6 * 7 = 42\n#### 42"},
        {"id": "4", "question": "Maria has 50 dollars. She spends 23. How much is left?",
         "answer": "50 - 23 = 27\n#### 27"},
        {"id": "5", "question": "A train travels 60 mph for 3 hours. How far does it go?",
         "answer": "60 * 3 = 180\n#### 180"},
        {"id": "6", "question": "There are 5 classes with 28 students each. How many students total?",
         "answer": "5 * 28 = 140\n#### 140"},
        {"id": "7", "question": "A recipe needs 2.5 cups of flour per batch. How much for 4 batches?",
         "answer": "2.5 * 4 = 10\n#### 10"},
        {"id": "8", "question": "John has 100 dollars. He spends 35 on food and 20 on transport. How much is left?",
         "answer": "100 - 35 - 20 = 45\n#### 45"},
        {"id": "9", "question": "A garden is 15 meters long and 8 meters wide. What is its area?",
         "answer": "15 * 8 = 120\n#### 120"},
    ]
    with open(out / "gsm8k_test.jsonl", "w", encoding="utf-8") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(f"Created {len(samples)} sample GSM8K items")
