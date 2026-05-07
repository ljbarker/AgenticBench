"""Check .env file contents (key names only, no values)."""
from pathlib import Path

env_file = Path(".env")
if not env_file.exists():
    print(".env not found")
else:
    lines = env_file.read_text(encoding="utf-8").splitlines()
    keys = [line.split("=")[0].strip() for line in lines if "=" in line and not line.startswith("#")]
    print(f".env found with {len(keys)} key(s): {keys}")
