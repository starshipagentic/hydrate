#!/usr/bin/env python3
"""
autodetectlastcli.py
====================

Purpose
-------
Print the most recently active CLI log among Codex, Claude, and Gemini.
This is a tiny helper to auto-detect which provider was used last.

How it works
------------
- Codex: scans ~/.codex/sessions for the newest .jsonl, then reads the last line timestamp.
- Claude: scans ~/.claude/projects for the newest .jsonl, then reads the last line timestamp.
- Gemini: scans ~/.gemini/tmp/**/chats/*.json and uses lastUpdated or last message timestamp.

Output
------
One line per provider with timestamp + path, then a final:
  detected: <provider>

Examples
--------
python3 autodetectlastcli.py
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_ts(value):
    if not value:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00"))
        except Exception:
            return None
    return None


def latest_jsonl_timestamp(path):
    try:
        data = path.read_bytes()
    except Exception:
        return None
    if not data:
        return None
    idx = data.rfind(b"\n")
    if idx == -1:
        line = data
    else:
        line = data[idx + 1 :] or data[:idx]
    try:
        obj = json.loads(line.decode("utf-8", errors="replace"))
    except Exception:
        return None
    return parse_ts(obj.get("timestamp"))


def latest_gemini_timestamp(path):
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    ts = parse_ts(obj.get("lastUpdated"))
    if ts:
        return ts
    messages = obj.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, dict):
            ts = parse_ts(msg.get("timestamp"))
            if ts:
                return ts
    return None


def newest_file(paths):
    newest = None
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        if not newest or stat.st_mtime > newest[1]:
            newest = (path, stat.st_mtime)
    return newest


def detect():
    codex_home = Path(os.environ.get("CODEX_HOME", os.path.expanduser("~/.codex")))
    claude_home = Path(os.environ.get("CLAUDE_CONFIG_DIR", os.path.expanduser("~/.claude")))
    gemini_home = Path(os.path.expanduser("~/.gemini"))

    codex_root = codex_home / "sessions"
    claude_root = claude_home / "projects"
    gemini_root = gemini_home / "tmp"

    codex_latest = newest_file(codex_root.rglob("*.jsonl")) if codex_root.exists() else None
    claude_latest = newest_file(claude_root.rglob("*.jsonl")) if claude_root.exists() else None
    gemini_latest = newest_file(gemini_root.rglob("chats/*.json")) if gemini_root.exists() else None

    results = {}

    if codex_latest:
        ts = latest_jsonl_timestamp(codex_latest[0]) or parse_ts(codex_latest[1])
        results["codex"] = (ts, codex_latest[0])

    if claude_latest:
        ts = latest_jsonl_timestamp(claude_latest[0]) or parse_ts(claude_latest[1])
        results["claude"] = (ts, claude_latest[0])

    if gemini_latest:
        ts = latest_gemini_timestamp(gemini_latest[0]) or parse_ts(gemini_latest[1])
        results["gemini"] = (ts, gemini_latest[0])

    best = None
    for provider, (ts, path) in results.items():
        if not ts:
            continue
        if not best or ts > best[0]:
            best = (ts, provider, path)

    return best, results


def main():
    best, results = detect()
    if not results:
        print("No logs found.")
        return 1
    for provider in ["codex", "claude", "gemini"]:
        if provider not in results:
            continue
        ts, path = results[provider]
        stamp = ts.isoformat() if ts else "unknown"
        print(f"{provider}: {stamp} {path}")
    if best:
        print(f"detected: {best[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
