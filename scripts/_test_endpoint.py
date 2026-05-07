"""Smoke-test a single chat completion against the custom endpoint."""
import json
import os
import sys
import urllib.request
from pathlib import Path

# Load .env if present
_env = Path(".env")
if _env.exists():
    for line in _env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            v = v.strip().strip('"').strip("'")
            os.environ.setdefault(k.strip(), v)

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gpt-oss"
endpoint = "https://ellm.nrp-nautilus.io/v1/chat/completions"
key = os.environ.get("OPENAI_API_KEY", "")

payload = json.dumps({
    "model": MODEL,
    "messages": [{"role": "user", "content": "Reply with exactly the word: OK"}],
    "max_tokens": 64,
    "temperature": 0.0,
}).encode()

req = urllib.request.Request(
    endpoint,
    data=payload,
    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    choice = data["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or msg.get("reasoning_content") or "(no content)"
    finish = choice.get("finish_reason", "?")
    print(f"Model       : {MODEL}")
    print(f"Finish      : {finish}")
    print(f"Reply       : {content[:200]}")
except urllib.error.HTTPError as e:
    body = e.read().decode("utf-8", errors="replace")
    print(f"HTTP {e.code}: {e.reason}")
    print(f"Body: {body[:400]}")
