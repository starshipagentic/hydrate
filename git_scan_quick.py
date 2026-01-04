#!/usr/bin/env python3
"""
git_scan_quick.py
================

Purpose
-------
Fast scan of recent CLI logs for commit hashes, with adjustable verbosity.

What it does
------------
- Locates recent logs for Codex/Claude/Gemini (or a provided file list).
- Extracts commit hashes (optionally requiring commit-context words).
- Resolves hashes in local git repos and prints:
  - sha / oneline / stat / name-only / patch

Common usage
------------
python3 git_scan_quick.py
python3 git_scan_quick.py --claude --recent 2 --mode oneline
python3 git_scan_quick.py --tour
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path


COMMIT_CONTEXT_RE = re.compile(r"\b(commit|committed|pushed|push|merge|sha|hash)\b", re.IGNORECASE)
COMMIT_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
COLOR = {
    "reset": "\033[0m",
    "title": "\033[95m",
    "label": "\033[96m",
    "sep": "\033[90m",
}


def colorize(text, key):
    return f"{COLOR.get(key, '')}{text}{COLOR['reset']}"


def list_logs(root, pattern):
    logs = []
    if not root.exists():
        return logs
    for path in root.rglob(pattern):
        try:
            stat = path.stat()
        except OSError:
            continue
        logs.append((path, stat.st_mtime))
    logs.sort(key=lambda x: x[1])
    return logs


def select_recent(logs, count):
    if count <= 0:
        return []
    return [path for path, _ in logs[-count:]]


def detect_latest(provider, recent):
    home = Path.home()
    if provider == "codex":
        root = Path(os.environ.get("CODEX_HOME", home / ".codex")) / "sessions"
        return select_recent(list_logs(root, "*.jsonl"), recent)
    if provider == "claude":
        root = Path(os.environ.get("CLAUDE_CONFIG_DIR", home / ".claude")) / "projects"
        return select_recent(list_logs(root, "*.jsonl"), recent)
    if provider == "gemini":
        root = home / ".gemini" / "tmp"
        return select_recent(list_logs(root, "chats/*.json"), recent)
    return []


def collect_git_roots(paths):
    roots = []
    seen = set()
    for base in paths:
        if not base or not base.exists():
            continue
        if (base / ".git").exists():
            key = str(base.resolve())
            if key not in seen:
                roots.append(base)
                seen.add(key)
        for child in base.iterdir():
            if not child.is_dir():
                continue
            if (child / ".git").exists():
                key = str(child.resolve())
                if key not in seen:
                    roots.append(child)
                    seen.add(key)
    return roots


def git_commit_exists(repo, sha):
    cmd = ["git", "-C", str(repo), "cat-file", "-e", f"{sha}^{{commit}}"]
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def git_show(repo, sha, mode):
    if mode == "sha":
        return f"{sha}"
    if mode == "oneline":
        cmd = ["git", "-C", str(repo), "show", "--oneline", "--no-color", "-1", sha]
    elif mode == "stat":
        cmd = ["git", "-C", str(repo), "show", "--stat", "--oneline", "--no-color", "-1", sha]
    elif mode == "name-only":
        cmd = ["git", "-C", str(repo), "show", "--name-only", "--pretty=format:%h %s", "--no-color", "-1", sha]
    elif mode == "patch":
        cmd = ["git", "-C", str(repo), "show", "--no-color", "-1", sha]
    else:
        cmd = ["git", "-C", str(repo), "show", "--oneline", "--no-color", "-1", sha]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def extract_commits(text, require_context=True):
    commits = []
    for line in text.splitlines():
        if require_context and not COMMIT_CONTEXT_RE.search(line):
            continue
        for match in COMMIT_RE.findall(line):
            commits.append(match)
    return commits


def main():
    parser = argparse.ArgumentParser(
        description="Quickly scan logs for commit hashes and show git info.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--codex", action="store_true", help="Use Codex logs.")
    parser.add_argument("--claude", action="store_true", help="Use Claude logs.")
    parser.add_argument("--gemini", action="store_true", help="Use Gemini logs.")
    parser.add_argument("--all", action="store_true", help="Use all providers.")
    parser.add_argument("--recent", type=int, default=1, help="How many logs per provider (default: 1).")
    parser.add_argument("--file", action="append", help="Log file path (repeatable).")
    parser.add_argument("--mode", choices=["sha", "oneline", "stat", "name-only", "patch"], default="stat")
    parser.add_argument("--limit", type=int, default=10, help="Max commits to show.")
    parser.add_argument("--any-hash", action="store_true", help="Do not require commit context words.")
    parser.add_argument("--git-root", action="append", help="Git repo root (repeatable).")
    parser.add_argument("--timing", action="store_true", help="Show timing summary.")
    parser.add_argument(
        "--tour",
        action="store_true",
        help="Run a guided demo of all output modes with colorized separators.",
    )
    args = parser.parse_args()

    if args.tour:
        demo_modes = ["stat", "oneline", "name-only", "sha"]
        for idx, mode in enumerate(demo_modes, start=1):
            print(colorize("=" * 72, "sep"))
            print(colorize(f"[{idx}/{len(demo_modes)}] MODE = {mode}", "title"))
            print(colorize("=" * 72, "sep"))
            cmd = [
                sys.executable,
                __file__,
                "--mode",
                mode,
                "--recent",
                str(args.recent),
                "--limit",
                str(args.limit),
            ]
            if args.codex:
                cmd.append("--codex")
            if args.claude:
                cmd.append("--claude")
            if args.gemini:
                cmd.append("--gemini")
            if args.all:
                cmd.append("--all")
            if args.any_hash:
                cmd.append("--any-hash")
            if args.git_root:
                for root in args.git_root:
                    cmd.extend(["--git-root", root])
            subprocess.run(cmd, check=False)
            print()
        return 0

    start = time.time()
    providers = []
    if args.all:
        providers = ["codex", "claude", "gemini"]
    else:
        if args.codex:
            providers.append("codex")
        if args.claude:
            providers.append("claude")
        if args.gemini:
            providers.append("gemini")
    if not providers:
        providers = ["codex", "claude", "gemini"]

    files = []
    if args.file:
        files.extend([Path(p).expanduser() for p in args.file])
    else:
        for provider in providers:
            files.extend(detect_latest(provider, args.recent))

    if not files:
        print("No log files found.")
        return 1

    commits = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        commits.extend(extract_commits(text, require_context=not args.any_hash))

    seen = set()
    deduped = []
    for sha in commits:
        if sha in seen:
            continue
        seen.add(sha)
        deduped.append(sha)

    git_roots = []
    if args.git_root:
        git_roots = [Path(p).expanduser() for p in args.git_root]
    else:
        git_roots = collect_git_roots([Path.cwd(), Path.cwd().parent])

    shown = 0
    for sha in deduped:
        if shown >= args.limit:
            break
        for repo in git_roots:
            if git_commit_exists(repo, sha):
                info = git_show(repo, sha, args.mode)
                if info:
                    print(f"repo: {repo} {sha}")
                    print(info)
                    print()
                shown += 1
                break

    if args.timing:
        duration = time.time() - start
        print(f"timing: {duration:.2f}s (files={len(files)} commits={len(deduped)} shown={shown})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
