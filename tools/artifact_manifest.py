"""Create or verify a SHA-256 manifest of the versioned research artifacts."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "ARTIFACT_MANIFEST.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "verify"])
    args = parser.parse_args()
    if args.action == "create":
        result = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
        )
        names = sorted(p for p in result.stdout.decode().split("\0")
                       if p and p != MANIFEST.name)
        if not names:
            parser.error("Stage the package files before creating its manifest.")
        files = {name: digest(ROOT / name) for name in names}
        MANIFEST.write_text(json.dumps(
            {"algorithm": "sha256", "files": files}, indent=2
        ) + "\n")
        print(f"Recorded {len(files)} files.")
        return
    expected = json.loads(MANIFEST.read_text())["files"]
    failures = [name for name, value in expected.items()
                if not (ROOT / name).is_file() or digest(ROOT / name) != value]
    if failures:
        print("Missing or changed files:\n" + "\n".join(failures), file=sys.stderr)
        raise SystemExit(1)
    print(f"PASS: {len(expected)} archived file hashes match.")


if __name__ == "__main__":
    main()
