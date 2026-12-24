#!/usr/bin/env python3
"""Benchmark versions, from each folder's CHANGELOG.md.

    python3 bin/versions.py check         # CHANGELOG.md, results.json files and the README table agree
    python3 bin/versions.py tag [--push]  # tag each benchmark's newest version <folder>-vX.Y (CI, on main)
"""
import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENTRY = re.compile(r"^## (v(\d+)\.(\d+)) · (.+)$", re.M)
RUN_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def changelogs() -> dict[str, tuple[str | None, list[re.Match]]]:
    """{folder: (code, entries newest first)} for every folder with a CHANGELOG.md."""
    out = {}
    for path in sorted(ROOT.glob("*/CHANGELOG.md")):
        text = path.read_text()
        code = re.match(r"# (.+) changelog\n", text)
        out[path.parent.name] = (code and code[1], list(ENTRY.finditer(text)))
    return out


def check() -> list[str]:
    errors = []
    readme = (ROOT / "README.md").read_text()
    for folder, (code, entries) in changelogs().items():
        where = f"{folder}/CHANGELOG.md"
        if not code or not entries:
            errors.append(f"{where}: needs a '# <code> changelog' title and at least one '## vX.Y · D Month YYYY' entry")
            continue
        numbers = [(int(e[2]), int(e[3])) for e in entries]
        if numbers != sorted(set(numbers), reverse=True):
            errors.append(f"{where}: versions must be unique and newest first")
        try:
            dates = [datetime.strptime(e[4], "%d %B %Y") for e in entries]
            if dates != sorted(dates, reverse=True):
                errors.append(f"{where}: dates must run newest first")
        except ValueError:
            errors.append(f"{where}: dates must read like '9 December 2026'")
        current, listed = entries[0][1], {e[1] for e in entries}
        if f"| {code} | [{current}]({where}) |" not in readme:
            errors.append(f"README.md: the {code} row must show [{current}]({where})")
        dated = []
        for path in sorted((ROOT / folder).glob("results/**/results.json")):
            version = json.loads(path.read_text()).get("version")
            if version not in listed:
                errors.append(f"{path.relative_to(ROOT)}: version {version!r} is not in {where}")
            if run := RUN_DATE.search(str(path.parent.relative_to(ROOT / folder))):
                dated.append((run[0], version, path))
        if dated and (newest := max(dated))[1] != current:
            errors.append(f"{newest[2].relative_to(ROOT)}: the newest results must be scored on {current}")
    return errors


def tag(push: bool) -> None:
    """Tag each benchmark's newest version on the commit that added its CHANGELOG.md entry."""
    existing = set(git("tag", "--list").split())
    for folder, (code, entries) in changelogs().items():
        version = entries[0][1]
        name = f"{folder}-{version}"
        if name in existing:
            continue
        commit = git("log", "-1", "--format=%H", "-S", f"## {version} ·", "--", f"{folder}/CHANGELOG.md")
        print(f"{name} -> {commit[:7]}" + ("" if push else " (dry run)"))
        if push:
            git("tag", "-a", name, commit, "-m", f"{code} {version}")
            git("push", "origin", f"refs/tags/{name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "tag"])
    parser.add_argument("--push", action="store_true", help="tag: create and push the tags")
    args = parser.parse_args()
    problems = check()
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        sys.exit(1)
    if args.command == "tag":
        tag(args.push)
    else:
        print(f"ok: {len(changelogs())} benchmarks")
