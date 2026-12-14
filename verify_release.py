"""Check the exact release files offline using Python's standard library."""
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    files = json.loads((root / "SHA256.json").read_bytes())
    missing, changed = [], []
    for name, expected in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            missing.append(name)
            continue
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            changed.append(name)
    if missing or changed:
        raise SystemExit(f"Missing files {missing}. Changed files {changed}.")
    print(f"PASS   Verified {len(files)} release files against SHA256.json.")


if __name__ == "__main__":
    main()
