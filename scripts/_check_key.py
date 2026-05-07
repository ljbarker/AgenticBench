import os
k = os.environ.get("OPENAI_API_KEY", "")
print(f"Key set: {bool(k)}")
print(f"Length: {len(k)}")
print(f"Prefix: {k[:12] if k else '(empty)'}")
