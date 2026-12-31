"""Scan release files and reachable Git objects for sensitive identifiers."""

import argparse
import gzip
import io
import zipfile
from pathlib import Path
import re
import subprocess

PATTERNS = {
    "personal_email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "home_path": re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+/"),
    "internal_path": re.compile(r"/(?:share|private|tmp)/[A-Za-z0-9_.-]+/"),
    "private_key": re.compile(r"-----BEGIN (?:OPENSSH|RSA|EC|DSA|PRIVATE)"),
    "github_token": re.compile(
        r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    ),
    "cloud_access_key": re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "internal_address": re.compile(
        r"(?<![\w.])(?:10|192\.168|172\.(?:1[6-9]|2[0-9]|3[01]))(?:\.\d{1,3}){2,3}(?![\w.])"
    ),
}


def matches(data):
    text = data.decode("utf-8", errors="replace")
    found = []
    for name, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            if name == "personal_email" and match.group().endswith(".invalid"):
                continue
            found.append(name)
            break
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--git-history", action="store_true")
    parser.add_argument(
        "--deny-pattern",
        action="append",
        default=[],
        help="Additional private identifiers; matched values are not printed",
    )
    args = parser.parse_args()
    for index, value in enumerate(args.deny_pattern):
        PATTERNS[f"custom_identifier_{index + 1}"] = re.compile(value, re.I)
    problems = []

    def inspect(data, label):
        if data[:2] == b"PK":
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                for entry in archive.infolist():
                    for kind in matches(entry.filename.encode()):
                        problems.append((label, kind))
                    if not entry.is_dir():
                        inspect(archive.read(entry), label + ":" + entry.filename)
            return
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        for kind in matches(data):
            problems.append((label, kind))

    count = 0
    for path in args.root.rglob("*"):
        if not path.is_file() or any(
            part in {".git", "__pycache__", "build", "dist"}
            or part.endswith(".egg-info")
            for part in path.relative_to(args.root).parts
        ):
            continue
        data = path.read_bytes()
        label = str(path.relative_to(args.root))
        for kind in matches(label.encode()):
            problems.append((label, kind))
        inspect(data, label)
        count += 1
    objects = 0
    if args.git_history:
        records = subprocess.check_output(
            ["git", "-C", str(args.root), "rev-list", "--objects", "--all"], text=True
        )
        for line in records.splitlines():
            oid = line.split(" ", 1)[0]
            kind = subprocess.check_output(
                ["git", "-C", str(args.root), "cat-file", "-t", oid], text=True
            ).strip()
            if kind not in {"blob", "commit", "tag"}:
                continue
            data = subprocess.check_output(
                ["git", "-C", str(args.root), "cat-file", "-p", oid]
            )
            inspect(data, oid[:12])
            objects += 1
    for name, kind in problems:
        print(f"{name}: {kind}")
    print(f"Scanned {count} files and {objects} Git objects; {len(problems)} findings")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
