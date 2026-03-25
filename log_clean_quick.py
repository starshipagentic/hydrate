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
- Supports verbosity levels (10 = raw, 5 = structured summary via Ollama).
- Automatically chunks large transcripts based on model context limits.
- Writes chunk inputs/outputs to dump/ for inspection (verbosity 5).
- Supports prompt overrides via --prompt-file.
- Supports filtering to turns containing a query (--query).

Quick usage
-----------
python3 log_clean_quick.py              # autodetect provider, last convo
python3 log_clean_quick.py --all        # all providers, last convo each
python3 log_clean_quick.py --codex      # codex only
python3 log_clean_quick.py --no-cmds    # disable tool-call command extraction
python3 log_clean_quick.py --include-bash
python3 log_clean_quick.py --verbosity 5 --summary-model gemma3:4b
python3 log_clean_quick.py --verbosity 5 --summary-mode reduce
python3 log_clean_quick.py --verbosity 5 --dump-dir dump
python3 log_clean_quick.py --verbosity 5 --prompt-file dump2/prompt2.txt
python3 log_clean_quick.py --query diary --claude --recent 50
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


MODEL_CONTEXT_LIMITS = {
    "gemma3:1b": 32768,
    "gemma3:4b": 128000,
    "gemma3:12b": 128000,
    "gemma3:27b": 128000,
    "granite4": 128000,
    "granite4:8b": 128000,
    "granite4:20b": 128000,
}
DEFAULT_CONTEXT_LIMIT = 32768
CHARS_PER_TOKEN = 4
SUMMARY_INPUT_FRACTION = 0.7
SUMMARY_OUTPUT_TOKENS = 1024
SUMMARY_MAX_PASSES = 4
DUMP_DIR_DEFAULT = "dump"
SUMMARY_MODEL_DEFAULT = "gemma3:4b"
MODEL_VERBOSITY_DEFAULTS = {
    "qwen3-vl:4b": 5,
    "gemma3:4b": 4,
}


def render_prompt_template(template, transcript, chunk_index=None, chunk_total=None):
    text = template
    if "{{transcript}}" not in text:
        text = text.rstrip() + "\n\nTranscript:\n{{transcript}}\n"
    text = text.replace("{{transcript}}", transcript)
    text = text.replace("{{chunk_index}}", "" if chunk_index is None else str(chunk_index))
    text = text.replace("{{chunk_total}}", "" if chunk_total is None else str(chunk_total))
    return text


def build_summary_prompt(transcript, chunk_index=None, chunk_total=None, prompt_template=None):
    if prompt_template:
        return render_prompt_template(prompt_template, transcript, chunk_index, chunk_total)
    chunk_note = ""
    if chunk_index is not None and chunk_total:
        chunk_note = f"(chunk {chunk_index} of {chunk_total})\n"
    return (
        f"{transcript}\n\n"
        "========\n"
        f"{chunk_note}"
        "summarize the major categories of what i did in this conversation, "
        "what decisions where made and why, and what code artifacts we created "
        "or touched, and a list of common commands and their context:\n"
        "include .md, .yaml, and any code as artifacts\n"
    )


def build_meta_summary_prompt(summary_text):
    return (
        "You are consolidating multiple chunk summaries into one final handoff memo.\n\n"
        "Input: summaries from earlier chunks.\n\n"
        "Your job:\n"
        "1) Produce one consolidated summary (no duplicates).\n"
        "2) Keep the same sections as before (work, decisions, artifacts, commands, next steps, risks).\n"
        "3) Stay concise and factual.\n\n"
        "Chunk summaries:\n"
        f"{summary_text}\n"
    )


def ensure_dump_dir(base_dir):
    if not base_dir:
        return None
    base = Path(base_dir).expanduser()
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = base / f"log_clean_quick-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_dump_file(dump_dir, name, content):
    if not dump_dir:
        return
    path = dump_dir / name
    path.write_text(content, encoding="utf-8")


def write_manifest(dump_dir, data):
    if not dump_dir:
        return
    manifest = dump_dir / "manifest.json"
    manifest.write_text(json.dumps(data, indent=2), encoding="utf-8")


def estimate_tokens(text):
    if not text:
        return 0
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def model_context_limit(model):
    if not model:
        return DEFAULT_CONTEXT_LIMIT
    for key, limit in MODEL_CONTEXT_LIMITS.items():
        if model == key or model.startswith(key):
            return limit
    return DEFAULT_CONTEXT_LIMIT


def model_default_verbosity(model):
    if not model:
        return None
    for key, value in MODEL_VERBOSITY_DEFAULTS.items():
        if model == key or model.startswith(key):
            return value
    return None


def matches_query(text, query):
    if not query:
        return True
    return query.lower() in text.lower()


def summary_char_budget(model, prompt_template=None):
    base_prompt = build_summary_prompt("", prompt_template=prompt_template)
    limit_tokens = model_context_limit(model)
    base_tokens = estimate_tokens(base_prompt)
    budget_tokens = int(limit_tokens * SUMMARY_INPUT_FRACTION) - base_tokens - SUMMARY_OUTPUT_TOKENS
    if budget_tokens < 1024:
        budget_tokens = 1024
    return budget_tokens * CHARS_PER_TOKEN


def chunk_text_by_lines(text, max_chars):
    if not text:
        return []
    lines = text.splitlines()
    chunks = []
    current = []
    current_len = 0
    for line in lines:
        line_len = len(line) + 1
        if line_len > max_chars:
            if current:
                chunks.append("\n".join(current))
                current = []
                current_len = 0
            start = 0
            while start < len(line):
                chunks.append(line[start : start + max_chars])
                start += max_chars
            continue
        if current and current_len + line_len > max_chars:
            chunks.append("\n".join(current))
            current = [line]
            current_len = line_len
        else:
            current.append(line)
            current_len += line_len
    if current:
        chunks.append("\n".join(current))
    return chunks


def summarize_chunks(chunks, model, dump_dir=None, prefix="chunk", prompt_template=None):
    summaries = []
    total = len(chunks)
    for idx, chunk in enumerate(chunks, 1):
        prompt = build_summary_prompt(
            chunk,
            chunk_index=idx,
            chunk_total=total,
            prompt_template=prompt_template,
        )
        summary, error = run_ollama(model, prompt)
        if error:
            return None, error
        if dump_dir:
            base = f"{prefix}-{idx:03d}"
            write_dump_file(dump_dir, f"{base}.input.txt", chunk)
            write_dump_file(dump_dir, f"{base}.summary.txt", summary.strip())
        summaries.append(summary.strip())
    return summaries, None


def reduce_summaries(text, model, max_chars, dump_dir=None, prompt_template=None):
    reduced = text
    for pass_idx in range(1, SUMMARY_MAX_PASSES + 1):
        if len(reduced) <= max_chars:
            break
        if dump_dir:
            write_dump_file(dump_dir, f"reduce-pass-{pass_idx}-input.txt", reduced)
        chunks = chunk_text_by_lines(reduced, max_chars)
        summaries, error = summarize_chunks(
            chunks,
            model,
            dump_dir,
            prefix=f"reduce{pass_idx}-chunk",
            prompt_template=prompt_template,
        )
        if error:
            return None, error
        reduced = "\n\n".join(
            f"Chunk {idx + 1}/{len(summaries)} summary:\n{summary}"
            for idx, summary in enumerate(summaries)
        )
        if dump_dir:
            write_dump_file(dump_dir, f"reduce-pass-{pass_idx}-output.txt", reduced)
    return reduced, None


def summarize_transcript(transcript, model, mode="chrono", dump_dir=None, prompt_template=None):
    max_chars = summary_char_budget(model, prompt_template=prompt_template)
    if len(transcript) <= max_chars and mode == "reduce":
        prompt = build_summary_prompt(transcript, prompt_template=prompt_template)
        summary, error = run_ollama(model, prompt)
        if not error and dump_dir:
            write_dump_file(dump_dir, "chunk-001.input.txt", transcript)
            write_dump_file(dump_dir, "chunk-001.summary.txt", summary)
            write_dump_file(dump_dir, "final-summary.txt", summary)
        return summary, error

    chunks = chunk_text_by_lines(transcript, max_chars)
    summaries, error = summarize_chunks(chunks, model, dump_dir=dump_dir, prompt_template=prompt_template)
    if error:
        return None, error
    combined = "\n\n".join(
        f"Chunk {idx + 1}/{len(summaries)} summary:\n{summary}"
        for idx, summary in enumerate(summaries)
    )
    if dump_dir:
        write_dump_file(dump_dir, "chunk-summaries.txt", combined)

    if mode == "chrono":
        if dump_dir:
            write_dump_file(dump_dir, "final-summary.txt", combined)
        return combined, None

    combined, error = reduce_summaries(
        combined,
        model,
        max_chars,
        dump_dir=dump_dir,
        prompt_template=prompt_template,
    )
    if error:
        return None, error

    final_prompt = build_meta_summary_prompt(combined)
    summary, error = run_ollama(model, final_prompt)
    if not error and dump_dir:
        write_dump_file(dump_dir, "final-summary.txt", summary)
    return summary, error


def run_ollama(model, prompt):
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt,
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        return None, "ollama not found in PATH"
    if result.returncode != 0:
        return None, result.stderr.strip() or "ollama failed"
    return result.stdout.strip(), None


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
    parser.add_argument("--query", help="Filter to turns containing this term (case-insensitive).")
    parser.add_argument(
        "--tour",
        action="store_true",
        help="Run a guided demo of cleaned output with colorized separators.",
    )
    parser.add_argument(
        "--verbosity",
        type=int,
        default=None,
        help="Verbosity level (1-10). Implemented: 10=raw, 5=summary. Default: model-based or 10.",
    )
    parser.add_argument(
        "--summary-model",
        default=SUMMARY_MODEL_DEFAULT,
        help="Ollama model name for summaries (used with verbosity 5).",
    )
    parser.add_argument(
        "--prompt-file",
        help="Path to a prompt template file (use {{transcript}} placeholder).",
    )
    parser.add_argument(
        "--summary-mode",
        choices=["chrono", "reduce"],
        default="chrono",
        help="Summary mode for verbosity 5 (chrono = per-chunk output, reduce = consolidated).",
    )
    parser.add_argument(
        "--dump-dir",
        default=DUMP_DIR_DEFAULT,
        help="Base directory for dump output (verbosity 5).",
    )
    parser.add_argument(
        "--no-dump",
        action="store_true",
        help="Disable dump output for verbosity 5.",
    )
    args = parser.parse_args()

    if args.verbosity is None:
        args.verbosity = model_default_verbosity(args.summary_model) or 10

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

    output_lines = []
    for path in files:
        provider = detect_provider_from_path(path)
        header = f"=== {provider} {path}\n"
        header_printed = False
        def emit(line):
            nonlocal header_printed
            if not header_printed and not args.no_header:
                if args.verbosity == 10:
                    safe_print(header)
                else:
                    output_lines.append(header.rstrip())
                header_printed = True
            if args.verbosity == 10:
                safe_print(f"{line}\n")
            else:
                output_lines.append(line.rstrip())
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
            match_raw = raw
            if args.max_chars and len(raw) > args.max_chars:
                raw = raw[: args.max_chars] + "…"
            if matches_query(match_raw, args.query):
                key = (role, re.sub(r"\s+", " ", raw.strip()))
                if key == last:
                    continue
                last = key
                label = label_for_role(role, provider)
                if label == "cmd":
                    line = f"cmd: {format_cmd(raw)}"
                else:
                    line = f"{label}:\n{raw}\n"
                emit(line)
            if args.include_bash and role in ("user", "assistant"):
                for cmd in extract_bash_commands(raw):
                    if not matches_query(cmd, args.query):
                        continue
                    line = f"cmd: {format_cmd(cmd)}"
                    emit(line)
        if header_printed:
            if args.verbosity == 10:
                safe_print("")
            else:
                output_lines.append("")

    if args.verbosity == 10:
        return 0

    transcript = "\n".join(output_lines).strip()
    if args.verbosity == 5:
        dump_dir = None
        prompt_template = None
        if args.prompt_file:
            prompt_path = Path(args.prompt_file).expanduser()
            if not prompt_path.exists():
                safe_print(f"Prompt file not found: {prompt_path}")
                return 1
            prompt_template = prompt_path.read_text(encoding="utf-8")
        if not args.no_dump:
            dump_dir = ensure_dump_dir(args.dump_dir)
            if dump_dir:
                write_manifest(
                    dump_dir,
                    {
                        "model": args.summary_model,
                        "mode": args.summary_mode,
                        "context_limit": model_context_limit(args.summary_model),
                        "max_chunk_chars": summary_char_budget(args.summary_model, prompt_template=prompt_template),
                        "providers": providers,
                        "files": [str(path) for path in files],
                        "prompt_file": str(prompt_path) if args.prompt_file else None,
                    },
                )
        summary, error = summarize_transcript(
            transcript,
            args.summary_model,
            mode=args.summary_mode,
            dump_dir=dump_dir,
            prompt_template=prompt_template,
        )
        if error:
            safe_print(f"Summary error: {error}")
            return 1
        safe_print(summary)
        return 0

    safe_print("Only verbosity 10 (raw) and 5 (summary) are implemented.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
