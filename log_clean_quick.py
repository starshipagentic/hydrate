#!/usr/bin/env python3
"""
log_clean_quick.py
=================

Purpose
-------
Clean and condense CLI logs (Codex/Claude/Gemini) into readable, line-broken
user + model turns, with optional command extraction.

Key behaviors
-------------
- Drops provider-specific preamble noise (AGENTS.md, environment context, CLI caveats).
- Preserves original line breaks inside messages.
- Labels assistant output by provider name (codex/claude/gemini).
- Emits `cmd:` lines from tool-call commands (default) and/or regex bash scraping.

Quick usage
-----------
python3 log_clean_quick.py              # autodetect provider, last convo
python3 log_clean_quick.py --all        # all providers, last convo each
python3 log_clean_quick.py --codex      # codex only
python3 log_clean_quick.py --no-cmds    # disable tool-call command extraction
python3 log_clean_quick.py --include-bash
"""
import argparse
import json
import os
import re
import sys
import subprocess
import signal
from datetime import datetime, timezone
from pathlib import Path


try:
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
except Exception:
    pass


def safe_print(text):
    try:
        print(text)
    except BrokenPipeError:
        sys.exit(0)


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


def latest_files_for_provider(provider, recent):
    home = Path.home()
    if provider == "codex":
        root = Path(os.environ.get("CODEX_HOME", home / ".codex")) / "sessions"
        return [p for p, _ in list_logs(root, "*.jsonl")[-recent:]]
    if provider == "claude":
        root = Path(os.environ.get("CLAUDE_CONFIG_DIR", home / ".claude")) / "projects"
        return [p for p, _ in list_logs(root, "*.jsonl")[-recent:]]
    if provider == "gemini":
        root = home / ".gemini" / "tmp"
        return [p for p, _ in list_logs(root, "chats/*.json")[-recent:]]
    return []


def detect_latest_provider():
    providers = ["codex", "claude", "gemini"]
    latest = {}
    for provider in providers:
        files = latest_files_for_provider(provider, 1)
        if not files:
            continue
        path = files[-1]
        if provider == "gemini":
            ts = latest_gemini_timestamp(path)
        else:
            ts = latest_jsonl_timestamp(path)
        if not ts:
            try:
                ts = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
            except Exception:
                ts = None
        latest[provider] = (ts, path)
    best = None
    for provider, (ts, path) in latest.items():
        if not ts:
            continue
        if not best or ts > best[0]:
            best = (ts, provider, path)
    return best[1] if best else None


def clean_text(text):
    lines = text.splitlines()
    cleaned = [line.rstrip() for line in lines]
    while cleaned and not cleaned[0].strip():
        cleaned.pop(0)
    while cleaned and not cleaned[-1].strip():
        cleaned.pop()
    return "\n".join(cleaned)


def label_for_role(role, provider):
    if role == "assistant":
        return provider
    if role == "user":
        return "user"
    if role == "cmd":
        return "cmd"
    return role


def is_preamble(role, text, provider):
    if role != "user":
        return False
    stripped = text.strip()
    if not stripped:
        return False
    codex_markers = [
        "# AGENTS.md instructions",
        "<INSTRUCTIONS>",
        "<environment_context>",
    ]
    claude_markers = [
        "Caveat: The messages below were generated by the user while running local commands.",
        "<command-name>",
        "<local-command-stdout>",
    ]
    markers = []
    if provider == "codex":
        markers = codex_markers
    elif provider == "claude":
        markers = claude_markers
    else:
        markers = codex_markers + claude_markers
    for marker in markers:
        if marker in stripped:
            return True
    return False


def extract_text_content(content, include_tools):
    if isinstance(content, str):
        return content
    parts = []
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "text":
                parts.append(item.get("text", ""))
            elif item_type in ("input_text", "output_text"):
                parts.append(item.get("text", ""))
            elif item_type == "tool_use" and include_tools:
                parts.append(item.get("name", "tool"))
    return "\n".join([p for p in parts if p]).strip()


def extract_cmd_from_input(input_obj):
    if isinstance(input_obj, dict):
        for key in ("command", "cmd", "script", "args"):
            value = input_obj.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    if isinstance(input_obj, str) and input_obj.strip():
        return input_obj.strip()
    return None


def extract_cmd_from_tool_result(text):
    if not text:
        return None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("$ ", "> ")):
            return stripped[2:].strip()
        if stripped.lower().startswith("command:"):
            return stripped.split(":", 1)[1].strip()
        if stripped.lower().startswith("cmd:"):
            return stripped.split(":", 1)[1].strip()
    return None


def format_cmd(text):
    return re.sub(r"\s+", " ", text.strip())


def should_capture_cmd(name, input_obj):
    if isinstance(input_obj, dict) and any(key in input_obj for key in ("command", "cmd", "script")):
        return True
    if not name:
        return False
    lower = name.lower()
    return any(token in lower for token in ("bash", "shell", "command", "cmd"))


def extract_bash_commands(text):
    commands = []
    fence_re = re.compile(r"```(?:bash|sh|zsh|shell)?\n(.*?)```", re.DOTALL | re.IGNORECASE)
    for match in fence_re.findall(text):
        for line in match.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(("$ ", "> ")):
                stripped = stripped[2:].strip()
            commands.append(stripped)
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("$ ", "> ")):
            commands.append(stripped[2:].strip())
    deduped = []
    seen = set()
    for cmd in commands:
        if not cmd or cmd in seen:
            continue
        seen.add(cmd)
        deduped.append(cmd)
    return deduped


def iter_codex(path, include_tools, include_cmds):
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msg_type = obj.get("type")
            if msg_type == "response_item":
                payload = obj.get("payload", {})
                if payload.get("type") == "function_call" and include_cmds:
                    name = payload.get("name")
                    if name == "shell_command":
                        try:
                            args = json.loads(payload.get("arguments", "{}"))
                        except Exception:
                            args = {}
                        cmd = args.get("command")
                        if cmd:
                            yield "cmd", cmd
                    continue
                if payload.get("type") != "message":
                    continue
                role = payload.get("role")
                text = extract_text_content(payload.get("content", []), include_tools)
                if text:
                    yield role or "assistant", text
            elif msg_type == "event_msg":
                payload = obj.get("payload", {})
                ptype = payload.get("type")
                if ptype == "user_message":
                    yield "user", payload.get("message", "")
                elif ptype == "agent_message":
                    yield "assistant", payload.get("message", "")


def iter_claude(path, include_tools, include_cmds):
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            message = obj.get("message")
            if isinstance(message, dict):
                role = message.get("role")
                content = message.get("content")
                if include_cmds and isinstance(content, list):
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        if item.get("type") != "tool_use":
                            continue
                        name = item.get("name")
                        input_obj = item.get("input")
                        if not should_capture_cmd(name, input_obj):
                            continue
                        cmd = extract_cmd_from_input(input_obj)
                        if cmd:
                            yield "cmd", cmd
                text = extract_text_content(content, include_tools)
                if text and role in ("user", "assistant"):
                    yield role, text
                continue
            role = obj.get("role")
            if role in ("user", "assistant"):
                content = obj.get("content")
                text = extract_text_content(content, include_tools)
                if text:
                    yield role, text
            if include_cmds and isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, list):
                    for item in content:
                        if not isinstance(item, dict):
                            continue
                        if item.get("type") != "tool_result":
                            continue
                        cmd = extract_cmd_from_tool_result(item.get("content", ""))
                        if cmd:
                            yield "cmd", cmd


def iter_gemini(path, include_tools, include_cmds):
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return
    for msg in obj.get("messages", []):
        if not isinstance(msg, dict):
            continue
        msg_type = msg.get("type")
        if msg_type == "user":
            role = "user"
        elif msg_type in ("gemini", "assistant", "model"):
            role = "assistant"
        else:
            continue
        text = msg.get("content", "")
        if text:
            yield role, text
        if include_cmds and isinstance(msg.get("toolCalls"), list):
            for call in msg.get("toolCalls"):
                name = call.get("name")
                args_obj = call.get("args")
                if not should_capture_cmd(name, args_obj):
                    continue
                cmd = extract_cmd_from_input(args_obj)
                if not cmd:
                    cmd = extract_cmd_from_input(call.get("result"))
                if cmd:
                    yield "cmd", cmd
        if include_tools and isinstance(msg.get("toolCalls"), list):
            for call in msg.get("toolCalls"):
                result = call.get("resultDisplay")
                if isinstance(result, str) and result.strip():
                    yield "tool", result


def detect_provider_from_path(path):
    path_str = str(path)
    if path_str.endswith(".json"):
        return "gemini"
    if "/.claude/" in path_str:
        return "claude"
    if "/.codex/" in path_str:
        return "codex"
    return "codex"


def main():
    parser = argparse.ArgumentParser(
        description="Quickly clean CLI logs into compact user/assistant lines.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--codex", action="store_true", help="Use Codex logs.")
    parser.add_argument("--claude", action="store_true", help="Use Claude logs.")
    parser.add_argument("--gemini", action="store_true", help="Use Gemini logs.")
    parser.add_argument("--all", action="store_true", help="Use all providers.")
    parser.add_argument("--recent", type=int, default=1, help="Logs per provider (default: 1).")
    parser.add_argument("--file", action="append", help="Log file path (repeatable).")
    parser.add_argument("--include-tools", action="store_true", help="Include tool call summaries.")
    parser.add_argument("--include-bash", action="store_true", help="Extract bash-style commands from text.")
    parser.add_argument(
        "--include-cmds",
        action="store_true",
        default=True,
        help="Include shell commands from tool calls (default).",
    )
    parser.add_argument(
        "--no-cmds",
        action="store_false",
        dest="include_cmds",
        help="Disable tool-call command extraction.",
    )
    parser.add_argument("--no-header", action="store_true", help="Suppress file headers.")
    parser.add_argument("--max-chars", type=int, default=0, help="Max chars per message.")
    parser.add_argument(
        "--tour",
        action="store_true",
        help="Run a guided demo of cleaned output with colorized separators.",
    )
    args = parser.parse_args()

    if args.tour:
        demo_sets = [
            ("autodetect", []),
            ("all providers", ["--all"]),
            ("gemini only", ["--gemini"]),
        ]
        for idx, (label, flags) in enumerate(demo_sets, start=1):
            safe_print("\033[90m" + "=" * 72 + "\033[0m")
            safe_print("\033[95m" + f"[{idx}/{len(demo_sets)}] {label}" + "\033[0m")
            safe_print("\033[90m" + "=" * 72 + "\033[0m")
            cmd = [sys.executable, __file__] + flags
            subprocess.run(cmd, check=False)
        return 0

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
        detected = detect_latest_provider()
        providers = [detected] if detected else ["codex"]

    files = []
    if args.file:
        files.extend([Path(p).expanduser() for p in args.file])
    else:
        for provider in providers:
            files.extend(latest_files_for_provider(provider, args.recent))

    if not files:
        safe_print("No log files found.")
        return 1

    for path in files:
        provider = detect_provider_from_path(path)
        if not args.no_header:
            safe_print(f"=== {provider} {path}\n")
        if provider == "claude":
            iterator = iter_claude(path, args.include_tools, args.include_cmds)
        elif provider == "gemini":
            iterator = iter_gemini(path, args.include_tools, args.include_cmds)
        else:
            iterator = iter_codex(path, args.include_tools, args.include_cmds)
        last = None
        for role, text in iterator:
            raw = clean_text(text)
            if not raw:
                continue
            if is_preamble(role, raw, provider):
                continue
            if args.max_chars and len(raw) > args.max_chars:
                raw = raw[: args.max_chars] + "…"
            key = (role, re.sub(r"\s+", " ", raw.strip()))
            if key == last:
                continue
            last = key
            label = label_for_role(role, provider)
            if label == "cmd":
                safe_print(f"cmd: {format_cmd(raw)}\n")
            else:
                safe_print(f"{label}:\n{raw}\n")
            if args.include_bash and role in ("user", "assistant"):
                for cmd in extract_bash_commands(raw):
                    safe_print(f"cmd: {format_cmd(cmd)}\n")
        safe_print("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
