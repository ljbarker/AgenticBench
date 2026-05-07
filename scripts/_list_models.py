"""Quick script to list models available at a custom endpoint."""
import json
import os
import urllib.request

endpoint = "https://ellm.nrp-nautilus.io/v1/models"
key = os.environ.get("OPENAI_API_KEY", "")

req = urllib.request.Request(endpoint, headers={"Authorization": f"Bearer {key}"})
with urllib.request.urlopen(req) as r:
    data = json.load(r)

models = data.get("data", [])
print(f"Found {len(models)} model(s):")
for m in sorted(models, key=lambda x: x["id"]):
    print(f"  {m['id']}")
