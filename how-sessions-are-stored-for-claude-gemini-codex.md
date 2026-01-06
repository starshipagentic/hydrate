# How Sessions Are Stored: Claude Code, Gemini CLI, and Codex CLI

Quick reference guide for locating conversation logs and session data.

---

## Claude Code

**Base Directory:** `~/.claude/`

```
~/.claude/
├── history.jsonl              # Session index/metadata
├── settings.json              # Global configuration
├── .credentials.json          # Authentication
├── todos/                     # Todo lists per session
└── projects/
    └── <encoded-path>/        # Directory path with slashes → hyphens
        ├── <session-uuid>.jsonl    # Full conversation history
        └── <summary-uuid>.jsonl    # Conversation summaries
```

**Path Encoding:** `/home/user/myapp` → `-home-user-myapp`

**Environment Variable:** `CLAUDE_CONFIG_DIR` changes base location

**Resume:** `claude --continue` or `claude --resume`

---

## Gemini CLI

**Base Directory:** `~/.gemini/`

```
~/.gemini/
├── GEMINI.md           # Global memory/instructions
├── settings.json       # Configuration
└── tmp/
    └── <project_hash>/
        ├── logs.json           # Your prompts only (no responses)
        ├── chats/              # Full conversation JSON files
        └── checkpoint-*.json   # Named checkpoints via /chat save
```

**Project Hash:** Each project directory gets a unique SHA hash folder

**Example Path:** `~/.gemini/tmp/4ebf39d8665452a73d0abdd7819b076253edbc27/chats/`

**Save Checkpoint:** `/chat save <tag-name>`

**Resume:** `/chat resume` or load specific checkpoint

---

## Codex CLI

**Base Directory:** `~/.codex/`

```
~/.codex/
├── config.toml         # Configuration
├── AGENTS.md           # Global instructions
├── AGENTS.override.md  # Temporary overrides
├── log/
│   └── codex-tui.log   # TUI debug logs
└── sessions/
    └── YYYY/MM/DD/
        └── <session-name>.jsonl    # Full conversation by date
```

**Organization:** Sessions organized by date (YYYY/MM/DD)

**Environment Variable:** `CODEX_HOME` changes base location (defaults to `~/.codex`)

**Resume:** `codex -c experimental_resume="~/.codex/sessions/2025/08/31/session.jsonl"`

---

## Quick Comparison

| Feature | Claude Code | Gemini CLI | Codex CLI |
|---------|-------------|------------|-----------|
| Base Dir | `~/.claude/` | `~/.gemini/` | `~/.codex/` |
| Session Format | JSONL | JSON | JSONL |
| Organization | By project path | By project hash | By date |
| Config File | `settings.json` | `settings.json` | `config.toml` |
| Global Instructions | `CLAUDE.md` | `GEMINI.md` | `AGENTS.md` |
| Env Override | `CLAUDE_CONFIG_DIR` | - | `CODEX_HOME` |
