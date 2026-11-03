"""Check versioned files for common credentials and machine-specific artifacts."""
import argparse
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "private key": re.compile(r"-{5}BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-{5}"),
    "GitHub credential": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{20,255})\b"),
    "API credential": re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}\b"),
    "AWS access key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "personal absolute path": re.compile(r"/(?:Users|home)/[^/\s\"']+/"),
}
EXCLUDED_PARTS = {
    ".venv", ".venv311", ".conda", ".cache", ".tools", ".git", ".vscode",
    ".idea", "__pycache__", "vendor", "archive", "notebooks", "docs",
}
EXCLUDED_FILES = {
    "RELEASE_CHECKLIST.md", "validation/revision_validation/verification.json",
    "experiments/run_llm_poc.py", "experiments/plot_decoder_comparison.py",
    "experiments/plot_schedule_theory.py", "experiments/update_schedule_summary.py",
}
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz"}


def findings(data):
    text = data.decode("utf-8", errors="replace")
    return [(text.count("\n", 0, match.start()) + 1, name)
            for name, pattern in PATTERNS.items()
            for match in pattern.finditer(text)]


def excluded(name):
    path = Path(name)
    return (bool(set(path.parts) & EXCLUDED_PARTS)
            or name in EXCLUDED_FILES or path.parts[0] == "paper"
            or path.name.startswith(".env") and path.name != ".env.example"
            or path.suffix in {".pem", ".key", ".pyc"}
            or path.name.startswith(("id_rsa", "id_ed25519", "notes_"))
            or path.name == ".DS_Store")


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True,
                          capture_output=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true",
                        help="Also scan committed text blobs for credential/path patterns.")
    args = parser.parse_args()
    paths = [p for p in git("ls-files", "-z").decode().split("\0") if p]
    issues = []
    for name in paths:
        path = ROOT / name
        if excluded(name):
            issues.append(f"{name}: excluded release artifact")
        elif not path.is_file() or path.is_symlink():
            issues.append(f"{name}: missing file or unsupported symlink")
        elif path.suffix.lower() not in BINARY_SUFFIXES:
            issues.extend(f"{name}:{line}: {kind}" for line, kind in findings(path.read_bytes()))
    blobs = set()
    if args.history:
        for commit in git("rev-list", "--all").decode().splitlines():
            for entry in git("ls-tree", "-r", "-z", commit).split(b"\0"):
                if not entry:
                    continue
                metadata, name = entry.decode().split("\t", 1)
                _, kind, oid = metadata.split()
                if kind != "blob" or oid in blobs or Path(name).suffix.lower() in BINARY_SUFFIXES:
                    continue
                blobs.add(oid)
                issues.extend(f"{name}@{commit[:8]}:{line}: {category}"
                              for line, category in findings(git("cat-file", "blob", oid)))
    if issues:
        print("\n".join(issues))
        raise SystemExit(1)
    print(f"PASS: {len(paths)} versioned files; no excluded artifacts or matching credential/path patterns."
          + (f" Scanned {len(blobs)} historical text blobs." if args.history else ""))


if __name__ == "__main__":
    main()
