#!/usr/bin/env python3
"""
log_search_fts5.py
==================

Search Codex CLI, Claude Code, and Gemini CLI session logs with SQLite FTS5 + commit sniffing.

Why this exists
---------------
You asked for a tool that behaves like a tiny search engine for Codex sessions:
fast keyword search, relevant snippets, and extra context (like related commits).
This script does that without embeddings. It uses tokenization + inverted index,
then (optionally) scans the surrounding conversation for commit mentions and
resolves them against your local git repos.

High-level flow
---------------
1) Read logs from Codex, Claude, and/or Gemini session folders.
2) Index messages into a SQLite FTS5 table (incremental; no full rebuild needed).
3) Run FTS queries (AND/OR/phrase matching) with BM25 ranking.
4) If requested, sniff commit hashes near the search hits and show git details.
What "indexing" means here
--------------------------
FTS5 builds an inverted index: term -> list of rows with that term.
This is not embedding/ML. It is fast and reliable for exact/near-exact terms.
We incrementally index new log lines by remembering the file offset and mtime.

Commit sniffing (why it is useful)
----------------------------------
When a conversation reaches a "resolution point," it often mentions a commit.
This tool can scan forward/backward for those commit mentions and then call
git locally to show the commit message and files touched. That gives "clues"
about what changed without re-reading the whole thread.

Key capabilities
----------------
- Full-text search with SQLite FTS5 (BM25 ranking)
- Incremental indexing (fast for growing logs)
- Role filtering (user vs assistant)
- Prefix search by default (mountain -> mountain*) for forgiving matches
  (applies inside quoted phrases too)
- Deduped output by default (disable with --no-dedupe)
- Adjustable snippet length (--snippet-tokens) or full text (--full)
- Multi-provider log discovery (Codex, Claude, Gemini)
- Catch-up mode: print the full last conversation(s)
- Auto git on search and catch-up (unless disabled)
- Commit sniffing modes:
  - scan (default): scan the whole selected log(s)
  - auto: if you search, find the nearest commit before+after the match
  - direct: only the matched message
  - forward: scan ahead from match
  - backward: scan behind match
  - between: from last commit before match to next commit after
- Commit scope filters:
  - conversation: prefer assistant "committed/pushed" messages (default)
  - branch-only: only show commits on current branch (default)

Examples
--------
Index latest Codex log and search:
  python3 /Users/t/dev/skills/log_search_fts5.py --codex "sessioncheck OR whoami"

Index the latest 3 conversations (time order) and search:
  python3 /Users/t/dev/skills/log_search_fts5.py --recent 3 "sessioncheck OR whoami"

Phrase-only smart defaults (last convo + git sniff):
  python3 /Users/t/dev/skills/log_search_fts5.py sessioncheck whoami

Search and show commits (default full scan):
  python3 /Users/t/dev/skills/log_search_fts5.py "sessioncheck OR whoami"

Scan all commits mentioned by the assistant across the entire log (defaults):
  python3 /Users/t/dev/skills/log_search_fts5.py --latest

Catch up on the full last conversation(s):
  python3 /Users/t/dev/skills/log_search_fts5.py --claude
  python3 /Users/t/dev/skills/log_search_fts5.py --all

List logs:
  python3 tools/log_search_fts5.py --list

Notes
-----
- This script expects SQLite with FTS5 enabled (default on modern macOS/Linux).
- If git is missing, commit sniffing is skipped.
- Codex base dir: $CODEX_HOME (default: ~/.codex)
- Claude base dir: $CLAUDE_CONFIG_DIR (default: ~/.claude)
- Gemini base dir: ~/.gemini (no env override detected)
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import subprocess
import shutil
import signal
from datetime import datetime
from pathlib import Path

SUMMARY_MODEL_DEFAULT = "gemma3:4b"


try:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
except Exception:
    pass

def safe_print(text):
    try:
        print(text)
    except BrokenPipeError:
        sys.exit(0)


def codex_sessions_root(codex_root=None):
    codex_home = codex_root or os.environ.get("CODEX_HOME", os.path.expanduser("~/.codex"))
    base = Path(codex_home).expanduser()
    if (base / "sessions").is_dir():
        return base / "sessions"
    return base


def claude_projects_root(claude_root=None):
    claude_home = claude_root or os.environ.get("CLAUDE_CONFIG_DIR", os.path.expanduser("~/.claude"))
    base = Path(claude_home).expanduser()
    if (base / "projects").is_dir():
        return base / "projects"
    return base


def gemini_tmp_root(gemini_root=None):
    base = Path(gemini_root or os.path.expanduser("~/.gemini")).expanduser()
    if (base / "tmp").is_dir():
        return base / "tmp"
    return base


def list_jsonl_logs(root, provider):
    logs = []
    if not root.exists():
        return logs
    for path in root.rglob("*.jsonl"):
        try:
            stat = path.stat()
        except OSError:
            continue
        logs.append((path, stat.st_mtime, stat.st_size, provider))
    logs.sort(key=lambda x: x[1])
    return logs


def list_gemini_logs(root, provider):
    logs = []
    if not root.exists():
        return logs
    paths = list(root.rglob("chats/*.json"))
    if not paths and root.name == "chats":
        paths = list(root.rglob("*.json"))
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            continue
        logs.append((path, stat.st_mtime, stat.st_size, provider))
    logs.sort(key=lambda x: x[1])
    return logs


def provider_from_path(path, provider_by_path):
    key = str(path)
    if key in provider_by_path:
        return provider_by_path[key]
    path_str = str(path)
    if "/.claude/" in path_str:
        return "claude"
    if "/.gemini/" in path_str:
        return "gemini"
    return "codex"


def select_recent_targets(logs, providers, count):
    targets = []
    for provider in providers:
        provider_logs = [item for item in logs if item[3] == provider]
        if not provider_logs:
            continue
        targets.extend([p for p, _, _, _ in provider_logs[-count:]])
    return targets


def extract_text(content):
    if isinstance(content, str):
        return content.strip()
    parts = []
    if not isinstance(content, list):
        return ""
    for item in content:
        if not isinstance(item, dict):
            continue
        t = item.get("type")
        if t in ("input_text", "output_text", "text"):
            parts.append(item.get("text", ""))
            continue
        if isinstance(item.get("text"), str):
            parts.append(item.get("text", ""))
    return "\n".join([p for p in parts if p]).strip()


def parse_codex_line(line):
    try:
        obj = json.loads(line)
    except Exception:
        return []
    ts = obj.get("timestamp", "")
    msg_type = obj.get("type")
    if msg_type == "response_item":
        payload = obj.get("payload", {})
        if payload.get("type") != "message":
            return []
        role = payload.get("role")
        text = extract_text(payload.get("content", []))
        if text:
            return [(ts, role, text)]
    elif msg_type == "event_msg":
        payload = obj.get("payload", {})
        ptype = payload.get("type")
        if ptype in ("user_message", "agent_message"):
            role = "user" if ptype == "user_message" else "assistant"
            text = payload.get("message", "")
            if text:
                return [(ts, role, text)]
    return []


def parse_claude_line(line):
    try:
        obj = json.loads(line)
    except Exception:
        return []
    ts = obj.get("timestamp", "")
    message = obj.get("message")
    if isinstance(message, dict):
        role = message.get("role") or obj.get("type")
        text = extract_text(message.get("content"))
        if not text and isinstance(message.get("content"), str):
            text = message.get("content", "").strip()
        if text and role:
            return [(ts, role, text)]
    role = obj.get("role")
    if role in ("user", "assistant"):
        content = obj.get("content")
        text = extract_text(content)
        if not text and isinstance(content, str):
            text = content.strip()
        if text:
            return [(ts, role, text)]
    return []


def extract_gemini_strings(obj):
    parts = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in ("output", "text", "content") and isinstance(value, str):
                parts.append(value)
            else:
                parts.extend(extract_gemini_strings(value))
    elif isinstance(obj, list):
        for item in obj:
            parts.extend(extract_gemini_strings(item))
    return parts


def parse_gemini_messages(data):
    messages = data.get("messages", [])
    out = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        msg_type = msg.get("type", "")
        if msg_type in ("gemini", "assistant", "model"):
            role = "assistant"
        elif msg_type == "user":
            role = "user"
        else:
            role = msg_type or ""
        parts = []
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            parts.append(content)
        elif isinstance(content, list):
            extracted = extract_text(content)
            if extracted:
                parts.append(extracted)
        tool_calls = msg.get("toolCalls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if isinstance(call, dict) and isinstance(call.get("resultDisplay"), str):
                    parts.append(call["resultDisplay"])
                parts.extend(extract_gemini_strings(call.get("result")))
        text = "\n".join([p for p in parts if p]).strip()
        if text:
            out.append((msg.get("timestamp", ""), role, text))
    return out


def ensure_db(conn):
    cols = []
    try:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(session_fts)")]
    except sqlite3.OperationalError:
        cols = []
    if cols and "provider" not in cols:
        conn.execute("DROP TABLE IF EXISTS session_fts")
        conn.execute("DROP TABLE IF EXISTS file_state")
        conn.commit()
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS session_fts USING fts5(text, role, file, ts, msg_index UNINDEXED, provider UNINDEXED)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS file_state (file TEXT PRIMARY KEY, mtime REAL, size INTEGER, offset INTEGER, msg_index INTEGER)"
    )
    conn.commit()


def index_jsonl_file(conn, path, provider, parser):
    stat = path.stat()
    row = conn.execute(
        "SELECT mtime, size, offset, msg_index FROM file_state WHERE file=?",
        (str(path),),
    ).fetchone()

    if row and stat.st_size >= row[1] and stat.st_mtime >= row[0]:
        offset = row[2]
        msg_index = row[3]
    else:
        conn.execute("DELETE FROM session_fts WHERE file=?", (str(path),))
        conn.execute("DELETE FROM file_state WHERE file=?", (str(path),))
        offset = 0
        msg_index = 0

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        if offset:
            handle.seek(offset)
        for line in handle:
            for ts, role, text in parser(line):
                msg_index += 1
                conn.execute(
                    "INSERT INTO session_fts (text, role, file, ts, msg_index, provider) VALUES (?, ?, ?, ?, ?, ?)",
                    (text, role or "", str(path), ts, msg_index, provider),
                )
        offset = handle.tell()

    conn.execute(
        "INSERT OR REPLACE INTO file_state (file, mtime, size, offset, msg_index) VALUES (?, ?, ?, ?, ?)",
        (str(path), stat.st_mtime, stat.st_size, offset, msg_index),
    )
    conn.commit()


def index_json_file(conn, path, provider):
    stat = path.stat()
    row = conn.execute(
        "SELECT mtime, size FROM file_state WHERE file=?",
        (str(path),),
    ).fetchone()
    if row and stat.st_size == row[1] and stat.st_mtime == row[0]:
        return
    conn.execute("DELETE FROM session_fts WHERE file=?", (str(path),))
    conn.execute("DELETE FROM file_state WHERE file=?", (str(path),))
    msg_index = 0
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        data = {}
    for ts, role, text in parse_gemini_messages(data if isinstance(data, dict) else {}):
        msg_index += 1
        conn.execute(
            "INSERT INTO session_fts (text, role, file, ts, msg_index, provider) VALUES (?, ?, ?, ?, ?, ?)",
            (text, role or "", str(path), ts, msg_index, provider),
        )
    conn.execute(
        "INSERT OR REPLACE INTO file_state (file, mtime, size, offset, msg_index) VALUES (?, ?, ?, ?, ?)",
        (str(path), stat.st_mtime, stat.st_size, stat.st_size, msg_index),
    )
    conn.commit()


def index_file(conn, path, provider):
    if provider == "gemini":
        return index_json_file(conn, path, provider)
    parser = parse_codex_line if provider == "codex" else parse_claude_line
    return index_jsonl_file(conn, path, provider, parser)


def search(conn, query, limit, role=None, snippet_tokens=250, providers=None, files=None):
    params = [query]
    where_parts = ["session_fts MATCH ?"]
    if role:
        where_parts.append("role=?")
        params.append(role)
    if providers:
        where_parts.append(f"provider IN ({','.join(['?'] * len(providers))})")
        params.extend(providers)
    if files:
        where_parts.append(f"file IN ({','.join(['?'] * len(files))})")
        params.extend(files)
    where = " AND ".join(where_parts)
    params.append(limit)
    sql = (
        "SELECT ts, role, file, msg_index, provider, "
        f"snippet(session_fts, 0, '[', ']', '…', {int(snippet_tokens)}) AS snip, text "
        "FROM session_fts "
        f"WHERE {where} "
        "ORDER BY bm25(session_fts) "
        "LIMIT ?"
    )
    return conn.execute(sql, params).fetchall()


def tail_messages(conn, limit, role=None, providers=None, files=None):
    params = []
    where_parts = []
    if role:
        where_parts.append("role=?")
        params.append(role)
    if providers:
        where_parts.append(f"provider IN ({','.join(['?'] * len(providers))})")
        params.extend(providers)
    if files:
        where_parts.append(f"file IN ({','.join(['?'] * len(files))})")
        params.extend(files)
    where = " AND ".join(where_parts)
    sql = (
        "SELECT ts, role, file, msg_index, provider, text "
        "FROM session_fts "
    )
    if where:
        sql += f"WHERE {where} "
    sql += "ORDER BY ts DESC, file DESC, msg_index DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    rows.reverse()
    return rows


def tail_messages_per_provider(conn, limit, providers, role=None, files=None):
    rows = []
    for provider in providers:
        provider_rows = tail_messages(
            conn,
            limit,
            role=role,
            providers=[provider],
            files=files,
        )
        rows.extend(provider_rows)
    rows.sort(key=lambda r: (r[0], r[4], r[2], r[3]))
    return rows


def dump_full_targets(conn, targets, role=None):
    for target in targets:
        params = [str(target)]
        where = "file=?"
        if role:
            where += " AND role=?"
            params.append(role)
        rows = conn.execute(
            "SELECT ts, role, file, msg_index, provider, text "
            f"FROM session_fts WHERE {where} "
            "ORDER BY msg_index",
            params,
        ).fetchall()
        for ts, role_value, file, msg_index, provider, text in rows:
            output_text = re.sub(r"\s+", " ", text.strip())
            safe_print(f"{ts} [{provider}:{role_value}] {output_text} ({file}#{msg_index})")


def apply_prefix_query(query):
    if not query:
        return query
    parts = re.split(r'(".*?")', query)
    out_parts = []
    for part in parts:
        if part.startswith('"') and part.endswith('"'):
            inner = part[1:-1]
            tokens = inner.split()
            cooked = []
            for token in tokens:
                upper = token.upper()
                if upper in ("AND", "OR", "NOT"):
                    cooked.append(token)
                    continue
                if "*" in token or "(" in token or ")" in token:
                    cooked.append(token)
                    continue
                cooked.append(f"{token}*")
            out_parts.append(f"\"{' '.join(cooked)}\"")
        else:
            tokens = part.split()
            cooked = []
            for token in tokens:
                upper = token.upper()
                if upper in ("AND", "OR", "NOT"):
                    cooked.append(token)
                    continue
                if "*" in token or "(" in token or ")" in token:
                    cooked.append(token)
                    continue
                cooked.append(f"{token}*")
            out_parts.append(" ".join(cooked))
    return " ".join([p for p in out_parts if p]).strip()


def find_commit_hashes(text):
    return list(dict.fromkeys(re.findall(r"\b[0-9a-f]{7,40}\b", text)))


def has_commit_context(text):
    return bool(re.search(r"\b(commit|pushed|merge|sha|hash)\b", text, re.IGNORECASE))


def has_commit_action_context(text):
    patterns = [
        r"\bcommitted\b",
        r"\bpushed\b",
        r"\bcommit:\b",
        r"\bchanges committed\b",
        r"\bcommitted\s+\+\s+pushed\b",
        r"\bcommit\b.*\b(pushed|push)\b",
    ]
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def find_commit_mentions(text, require_context=True, action_only=False):
    if require_context and not has_commit_context(text):
        return []
    if action_only and not has_commit_action_context(text):
        return []
    return find_commit_hashes(text)


def scan_for_commit(
    conn,
    file_path,
    start_idx,
    end_idx,
    direction="forward",
    require_context=True,
    role=None,
    action_only=False,
):
    if end_idx < start_idx:
        return None
    params = [file_path, start_idx, end_idx]
    where = "file=? AND msg_index BETWEEN ? AND ?"
    if role:
        where += " AND role=?"
        params.append(role)
    rows = conn.execute(
        f"SELECT msg_index, text FROM session_fts WHERE {where} ORDER BY msg_index",
        params,
    ).fetchall()
    if direction == "backward":
        rows = reversed(rows)
    for msg_index, text in rows:
        hashes = find_commit_mentions(
            text, require_context=require_context, action_only=action_only
        )
        if hashes:
            return msg_index, hashes, text
    return None


def scan_range(start_idx, end_idx, span, direction):
    if span is None or span <= 0:
        return start_idx, end_idx
    if direction == "forward":
        return start_idx, min(end_idx, start_idx + span)
    if direction == "backward":
        return max(1, end_idx - span), end_idx
    return max(1, end_idx - span), min(end_idx, end_idx + span)


def max_msg_index(conn, file_path):
    row = conn.execute(
        "SELECT max(msg_index) FROM session_fts WHERE file=?",
        (file_path,),
    ).fetchone()
    return row[0] or 0


def scan_commits(
    conn,
    file_path,
    start_idx,
    end_idx,
    require_context=True,
    role=None,
    action_only=False,
):
    params = [file_path, start_idx, end_idx]
    where = "file=? AND msg_index BETWEEN ? AND ?"
    if role:
        where += " AND role=?"
        params.append(role)
    rows = conn.execute(
        f"SELECT msg_index, text FROM session_fts WHERE {where} ORDER BY msg_index",
        params,
    ).fetchall()
    found = []
    for msg_index, text in rows:
        hashes = find_commit_mentions(
            text, require_context=require_context, action_only=action_only
        )
        if hashes:
            found.append((msg_index, hashes, text))
    return found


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


def git_commit_on_branch(repo, sha):
    cmd = ["git", "-C", str(repo), "merge-base", "--is-ancestor", sha, "HEAD"]
    return subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def git_show_summary(repo, sha):
    cmd = ["git", "-C", str(repo), "show", "--stat", "--oneline", "--no-color", "-1", sha]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Search Codex, Claude, and Gemini session logs with SQLite FTS5 and optional git commit sniffing. "
            "Designed for fast, repeatable queries over JSONL/JSON logs."
        ),
        epilog=(
            "Examples:\n"
            "  List logs:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --list\n"
            "\n"
            "  Search latest Codex log:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --codex \"sessioncheck OR whoami\"\n"
            "\n"
            "  Phrase-only (smart defaults: recent 5 + git sniff):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py sessioncheck whoami\n"
            "\n"
            "  Prefix search is on by default (mountain -> mountain*). Disable with:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --no-prefix --query \"mountain\"\n"
            "\n"
            "  Prefix applies inside quoted phrases too:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --query \"\\\"mountain view\\\"\"\n"
            "\n"
            "  Full text output with a hard cap:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --query \"mountain\" \\\n"
            "      --full --max-chars 1200\n"
            "\n"
            "  Order results by time (oldest first):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --query \"mountain\" \\\n"
            "      --order time-asc\n"
            "\n"
            "  Search + git sniff (default full scan):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --codex \"sessioncheck\"\n"
            "\n"
            "  Scan all commit mentions across the whole log (defaults: conversation + branch-only):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --git\n"
            "\n"
            "  Conversation-only commits on current branch (your session work):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --git --git-mode scan \\\n"
            "      --git-scope conversation --git-span 0 --git-branch-only\n"
            "\n"
            "  Find commits near a topic (scan backward from match):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --query \"pm2\" --git \\\n"
            "      --git-mode backward --git-span 200\n"
            "\n"
            "  Find commits near a topic (between commits):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --query \"sessioncheck\" --git \\\n"
            "      --git-mode between --git-span 200\n"
            "\n"
            "  Search only assistant messages for a topic:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --query \"pm2\" --role assistant\n"
            "\n"
            "  Search only user messages for a topic:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --query \"dynamodb\" --role user\n"
            "\n"
            "  Index all logs then search:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --all-logs \"setup-linux-ec2-dev\"\n"
            "\n"
            "  Search the latest 3 conversations (time order):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --recent 3 \"sessioncheck OR whoami\"\n"
            "\n"
            "  Tail the last 25 messages from recent Claude logs:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --claude --recent 3 --tail 25\n"
            "\n"
            "  Search the latest 2 logs per provider:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --all --recent 2 \"login\"\n"
            "\n"
            "  Tail the last 5 messages per provider:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --all --tail 5 --tail-mode per-provider\n"
            "\n"
            "  Scan commit mentions across all providers (preset, same defaults):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --scan-commits\n"
            "\n"
            "  Scan all commit mentions in selected logs:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --commits\n"
            "\n"
            "  Catch up on full last conversation(s):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --catch-up\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --catch-up --all\n"
            "\n"
            "  Search with git scanning disabled:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --query \"pm2\" --no-git\n"
            "\n"
            "  Search Claude logs:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --claude \"setup.php\"\n"
            "\n"
            "  Search Gemini logs:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --gemini \"debug-session\"\n"
            "\n"
            "  Search across all providers:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --all \"login\"\n"
            "\n"
            "  Use a custom index file (portable):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --query \"sessioncheck\" \\\n"
            "      --index /tmp/session-index.sqlite\n"
            "\n"
            "  Limit git sniffing to a specific repo:\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --query \"sessioncheck\" --git \\\n"
            "      --git-root /Users/t/clients/thrivecart/mountain1/thrivecart\n"
            "\n"
            "  Scan commits only from user messages (team/dev mentions):\n"
            "    python3 /Users/t/dev/skills/log_search_fts5.py --latest --git --git-mode scan \\\n"
            "      --git-scope conversation --git-role user --git-span 0\n"
            "\n"
            "FTS tips:\n"
            "  - Use AND/OR: \"foo AND bar\"\n"
            "  - Use quotes for phrase: \"npm run dev\"\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--provider",
        action="append",
        choices=["codex", "claude", "gemini", "all"],
        help="Provider(s) to search (legacy; prefer --codex/--claude/--gemini/--all).",
    )
    parser.add_argument("--codex", action="store_true", help="Use Codex logs.")
    parser.add_argument("--claude", action="store_true", help="Use Claude logs.")
    parser.add_argument("--gemini", action="store_true", help="Use Gemini logs.")
    parser.add_argument("--all", action="store_true", help="Use logs from all providers.")
    parser.add_argument(
        "--scan-commits",
        action="store_true",
        help="Preset: scan commit mentions across providers/logs (sets --all, --git, --git-mode scan, --git-span 0).",
    )
    parser.add_argument(
        "--commits",
        action="store_true",
        help="Scan all commit mentions in selected logs (sets --git, --git-mode scan, --git-span 0).",
    )
    parser.add_argument(
        "--no-git",
        action="store_true",
        help="Disable automatic git sniffing on searches.",
    )
    parser.add_argument(
        "--catch-up",
        "--catchup",
        action="store_true",
        help="Print the full last conversation(s) for the selected scope.",
    )
    parser.add_argument(
        "--codex-root",
        help="Override Codex base dir or sessions dir (default: $CODEX_HOME or ~/.codex).",
    )
    parser.add_argument(
        "--claude-root",
        help="Override Claude base dir or projects dir (default: $CLAUDE_CONFIG_DIR or ~/.claude).",
    )
    parser.add_argument(
        "--gemini-root",
        help="Override Gemini base dir or chats dir (default: ~/.gemini).",
    )
    parser.add_argument("--list", action="store_true", help="List available logs with index.")
    parser.add_argument("--file", help="Log file path or index from --list.")
    parser.add_argument("--latest", action="store_true", help="Use latest log file.")
    parser.add_argument(
        "--recent",
        type=int,
        help="Use the most recent N logs per provider (default: 1). Overrides --latest/--file.",
    )
    parser.add_argument(
        "phrase",
        nargs="*",
        help="Phrase-only query (smart defaults when --query is omitted).",
    )
    parser.add_argument("--all-logs", action="store_true", help="Index all logs.")
    parser.add_argument("--query", help="FTS query (e.g. sessioncheck AND whoami).")
    parser.add_argument("--role", choices=["user", "assistant"], help="Filter by role.")
    parser.add_argument(
        "--order",
        choices=["score", "time-asc", "time-desc"],
        default="score",
        help="Result ordering (default: score).",
    )
    parser.add_argument("--limit", type=int, default=20, help="Results limit.")
    parser.add_argument(
        "--tail",
        type=int,
        help="Print the last N messages (ignores --query).",
    )
    parser.add_argument(
        "--tail-mode",
        choices=["combined", "per-provider"],
        help="Tail mode across providers (default: per-provider when multiple providers).",
    )
    parser.add_argument("--index", help="SQLite index path.")
    parser.add_argument("--git", action="store_true", help="Try to resolve commit hashes found in results.")
    parser.add_argument(
        "--git-root",
        action="append",
        help="Git repo root to search (repeatable). Defaults to cwd and its immediate subdirs.",
    )
    parser.add_argument("--git-limit", type=int, default=3, help="Max commits to inspect.")
    parser.add_argument(
        "--git-mode",
        choices=["scan", "auto", "direct", "forward", "backward", "between"],
        default="scan",
        help="Where to look for commits (default: scan = whole log).",
    )
    parser.add_argument(
        "--git-scope",
        choices=["all", "conversation"],
        default="conversation",
        help="Commit mention scope (default: conversation = assistant commit mentions).",
    )
    parser.add_argument(
        "--git-role",
        choices=["assistant", "user"],
        help="Limit commit scanning to a specific role (default: assistant for conversation scope).",
    )
    parser.add_argument(
        "--git-span",
        type=int,
        default=None,
        help="Message window to scan forward/backward for commits (default: 200; 0 = full log).",
    )
    parser.add_argument(
        "--git-start",
        type=int,
        default=1,
        help="Starting message index for scan mode (1-based).",
    )
    parser.add_argument(
        "--git-branch-only",
        action="store_true",
        default=True,
        help="Only show commits that are on the current branch (HEAD) in a repo (default).",
    )
    parser.add_argument(
        "--git-any-branch",
        action="store_false",
        dest="git_branch_only",
        help="Allow commits from any branch.",
    )
    parser.add_argument(
        "--no-prefix",
        action="store_true",
        help="Disable default prefix matching (mountain -> mountain*).",
    )
    parser.add_argument(
        "--snippet-tokens",
        type=int,
        default=250,
        help="Snippet token length for results (default: 250).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Show full text instead of snippet.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=0,
        help="Max characters to display (0 = no limit).",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="Disable deduplication of near-identical results.",
    )

    args = parser.parse_args()

    if args.no_git:
        args.git = False
    else:
        args.git = True

    if args.scan_commits:
        if not any([args.provider, args.codex, args.claude, args.gemini, args.all]):
            args.all = True
        if not any([args.all_logs, args.recent, args.file, args.latest]):
            args.all_logs = True
        args.git = True
        args.git_mode = "scan"
        args.git_span = 0

    if args.commits:
        args.git = True
        args.git_mode = "scan"
        args.git_span = 0

    providers = []
    if args.provider:
        providers.extend([p for p in args.provider if p])
    if args.codex:
        providers.append("codex")
    if args.claude:
        providers.append("claude")
    if args.gemini:
        providers.append("gemini")
    if args.all:
        providers = ["codex", "claude", "gemini"]
    providers = list(dict.fromkeys(providers))
    if "all" in providers:
        providers = ["codex", "claude", "gemini"]
    if not providers:
        providers = ["codex"]

    logs = []
    if "codex" in providers:
        logs.extend(list_jsonl_logs(codex_sessions_root(args.codex_root), "codex"))
    if "claude" in providers:
        logs.extend(list_jsonl_logs(claude_projects_root(args.claude_root), "claude"))
    if "gemini" in providers:
        logs.extend(list_gemini_logs(gemini_tmp_root(args.gemini_root), "gemini"))
    logs.sort(key=lambda x: x[1])
    provider_by_path = {str(path): provider for path, _, _, provider in logs}
    if args.list:
        if not logs:
            safe_print("No logs found.")
            return 0
        for idx, (path, mtime, size, provider) in enumerate(logs):
            stamp = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")
            safe_print(f"{idx:03d} {stamp} {size:9d} {provider:7} {path}")
        return 0

    if not logs:
        safe_print("No logs found.")
        return 1

    default_index = os.path.join(os.environ.get("CODEX_HOME", os.path.expanduser("~/.codex")), "session-index.sqlite")
    index_path = Path(args.index or default_index)

    conn = sqlite3.connect(str(index_path))
    ensure_db(conn)

    targets = []
    if not any([args.all_logs, args.recent, args.file, args.latest]):
        args.recent = 1
    if args.all_logs:
        targets = [p for p, _, _, _ in logs]
    elif args.recent:
        if args.recent <= 0:
            safe_print("--recent must be >= 1")
            return 1
        targets = select_recent_targets(logs, providers, args.recent)
    elif args.file:
        if args.file.isdigit():
            idx = int(args.file)
            if idx < 0 or idx >= len(logs):
                safe_print(f"Index out of range: {idx}")
                return 1
            targets = [logs[idx][0]]
        else:
            targets = [Path(args.file).expanduser()]
    else:
        targets = [logs[-1][0]]

    if not args.query and args.phrase:
        args.query = " ".join(args.phrase).strip()

    for target in targets:
        if not target.exists():
            safe_print(f"Log not found: {target}")
            continue
        index_file(conn, target, provider_from_path(target, provider_by_path))

    git_roots = []
    if args.git and shutil.which("git"):
        if args.git_root:
            git_roots = [Path(p).expanduser() for p in args.git_root]
        else:
            git_roots = collect_git_roots([Path.cwd(), Path.cwd().parent])
    seen_commits = set()

    def emit_git_for_hashes(hashes):
        for sha in hashes:
            if sha in seen_commits:
                continue
            if len(seen_commits) >= args.git_limit:
                break
            for repo in git_roots:
                if git_commit_exists(repo, sha) and (
                    not args.git_branch_only or git_commit_on_branch(repo, sha)
                ):
                    summary = git_show_summary(repo, sha)
                    if summary:
                        safe_print(f"  git: {repo} {sha}")
                        for line in summary.splitlines():
                            safe_print(f"  {line}")
                    seen_commits.add(sha)
                    break

    def commit_scan_role():
        if args.git_role:
            return args.git_role
        if args.git_scope == "conversation":
            return "assistant"
        return None

    def scan_commits_for_targets():
        for target in targets:
            end_idx = max_msg_index(conn, str(target))
            span = args.git_span
            if span is None or span <= 0:
                span = end_idx
            scan_start = max(1, args.git_start)
            scan_end = min(end_idx, scan_start + span)
            commits = scan_commits(
                conn,
                str(target),
                scan_start,
                scan_end,
                require_context=True,
                role=commit_scan_role(),
                action_only=(args.git_scope == "conversation"),
            )
            for _, hashes, _ in commits:
                emit_git_for_hashes(hashes)

    if not args.query and not args.tail:
        args.catch_up = True

    if args.catch_up:
        dump_full_targets(conn, targets, role=args.role)
        if args.git and git_roots:
            scan_commits_for_targets()
        conn.close()
        return 0

    file_filter = None
    if len(targets) != len(logs):
        file_filter = [str(p) for p in targets]

    if args.tail:
        tail_mode = args.tail_mode or ("per-provider" if len(providers) > 1 else "combined")
        if tail_mode == "per-provider":
            rows = tail_messages_per_provider(
                conn,
                args.tail,
                providers=providers,
                role=args.role,
                files=file_filter,
            )
        else:
            rows = tail_messages(
                conn,
                args.tail,
                role=args.role,
                providers=providers,
                files=file_filter,
            )
        for ts, role, file, msg_index, provider, text in rows:
            output_text = text if args.full else text
            output_text = re.sub(r"\s+", " ", output_text.strip())
            if args.max_chars and len(output_text) > args.max_chars:
                output_text = output_text[: args.max_chars] + "…"
            safe_print(f"{ts} [{provider}:{role}] {output_text} ({file}#{msg_index})")
        conn.close()
        return 0

    if args.git and args.git_mode in ("scan", "auto") and not args.query and git_roots:
        scan_commits_for_targets()
        return 0

    if args.query:
        query = args.query
        if not args.no_prefix:
            query = apply_prefix_query(query)
        results = search(
            conn,
            query,
            args.limit,
            role=args.role,
            snippet_tokens=args.snippet_tokens,
            providers=providers,
            files=file_filter,
        )
        if args.order != "score":
            def parse_ts(ts):
                try:
                    return datetime.fromisoformat(ts.replace("Z", "+00:00"))
                except Exception:
                    return datetime.min
            results.sort(
                key=lambda r: parse_ts(r[0]),
                reverse=(args.order == "time-desc"),
            )
        if not args.no_dedupe:
            seen = set()
            deduped = []
            for ts, role, file, msg_index, provider, snip, text in results:
                norm = re.sub(r"\s+", " ", text.strip().lower())
                key = (provider or "", role or "", norm)
                if key in seen:
                    continue
                seen.add(key)
                deduped.append((ts, role, file, msg_index, provider, snip, text))
            results = deduped
        for ts, role, file, msg_index, provider, snip, text in results:
            output_text = text if args.full else snip
            output_text = re.sub(r"\s+", " ", output_text.strip())
            if args.max_chars and len(output_text) > args.max_chars:
                output_text = output_text[: args.max_chars] + "…"
            safe_print(f"{ts} [{provider}:{role}] {output_text} ({file}#{msg_index})")
            if not (args.git and git_roots):
                continue

            commit_result = None
            if args.git_mode == "direct":
                hashes = find_commit_hashes(text)
                if hashes:
                    commit_result = (msg_index, hashes, text)
            elif args.git_mode == "forward":
                span = args.git_span if args.git_span is not None else 200
                start_idx, end_idx = scan_range(
                    msg_index,
                    max_msg_index(conn, file),
                    span,
                    "forward",
                )
                commit_result = scan_for_commit(
                    conn,
                    file,
                    start_idx,
                    end_idx,
                    direction="forward",
                    require_context=True,
                    role=commit_scan_role(),
                    action_only=(args.git_scope == "conversation"),
                )
            elif args.git_mode == "backward":
                span = args.git_span if args.git_span is not None else 200
                start_idx, end_idx = scan_range(
                    msg_index,
                    msg_index,
                    span,
                    "backward",
                )
                commit_result = scan_for_commit(
                    conn,
                    file,
                    start_idx,
                    end_idx,
                    direction="backward",
                    require_context=True,
                    role=commit_scan_role(),
                    action_only=(args.git_scope == "conversation"),
                )
            elif args.git_mode in ("between", "auto"):
                max_idx = max_msg_index(conn, file)
                span = args.git_span if args.git_span is not None else 200
                back_start, back_end = scan_range(
                    1,
                    msg_index - 1,
                    span if args.git_mode != "auto" else 0,
                    "backward",
                )
                back = scan_for_commit(
                    conn,
                    file,
                    back_start,
                    back_end,
                    direction="backward",
                    require_context=True,
                    role=commit_scan_role(),
                    action_only=(args.git_scope == "conversation"),
                )
                start_idx = (back[0] + 1) if back else 1
                forward_start, forward_end = scan_range(
                    start_idx,
                    max_idx,
                    span if args.git_mode != "auto" else 0,
                    "forward",
                )
                commit_result = scan_for_commit(
                    conn,
                    file,
                    forward_start,
                    forward_end,
                    direction="forward",
                    require_context=True,
                    role=commit_scan_role(),
                    action_only=(args.git_scope == "conversation"),
                )

            if not commit_result:
                continue

            _, hashes, _ = commit_result
            emit_git_for_hashes(hashes)
        if args.git and args.git_mode == "scan" and git_roots:
            scan_commits_for_targets()
    else:
        safe_print(f"Indexed {len(targets)} file(s). SQLite index: {index_path}")

    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
