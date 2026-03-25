#!/usr/bin/env python3
"""
code_index.py — Scan a directory tree and produce a master-code-index.md

Designed for Travis's ThriveCart project layout where:
- Projects live as sibling folders
- LABS/ or LAB/ subfolders contain numbered proof-of-concept iterations
- Git repos are scattered at various depths (not always top-level)

Usage:
    python3 ~/dev/skills/code_index.py ~/clients/thrivecart
    python3 ~/dev/skills/code_index.py ~/clients/thrivecart --output ~/clients/thrivecart/master-code-index.md
    python3 ~/dev/skills/code_index.py ~/clients/thrivecart --max-depth 4

What it does (fast CLI pass — no LLM needed):
  1. Walks the tree up to --max-depth (default 5)
  2. Finds all git repos (.git dirs) and collects: branches, tags, recent log
  3. Finds all LABS/LAB folders and lists numbered subfolders (proof_*, escher_*, iteration-*)
  4. Detects tech stack from marker files (package.json, requirements.txt, composer.json, Cargo.toml, go.mod, etc.)
  5. Finds key docs (README*, CLAUDE.md, MEMORY.md, diary*, big-plan*)
  6. Outputs a structured markdown file

Tip: Pipe the output into Claude for a richer narrative summary:
    python3 ~/dev/skills/code_index.py ~/clients/thrivecart | claude -p "Summarize this code index"
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def run(cmd, cwd=None, timeout=10):
    """Run a shell command, return stdout or empty string on error."""
    try:
        r = subprocess.run(
            cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout
        )
        return r.stdout.strip()
    except Exception:
        return ""


def find_git_repos(root, max_depth):
    """Find all .git directories up to max_depth."""
    repos = []
    root = Path(root).resolve()
    for dirpath, dirnames, _ in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if depth > max_depth:
            dirnames.clear()
            continue
        # Skip heavy dirs
        skip = {"node_modules", "venv", ".venv", "__pycache__", "vendor", ".terraform"}
        dirnames[:] = [d for d in dirnames if d not in skip]
        if ".git" in dirnames:
            repos.append(Path(dirpath))
            dirnames.remove(".git")  # don't descend into .git
    return repos


def find_labs(root, max_depth):
    """Find LABS/ and LAB/ directories with numbered subfolders."""
    labs = []
    root = Path(root).resolve()
    for dirpath, dirnames, _ in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if depth > max_depth:
            dirnames.clear()
            continue
        skip = {"node_modules", "venv", ".venv", "__pycache__", "vendor", ".terraform"}
        dirnames[:] = [d for d in dirnames if d not in skip]
        basename = Path(dirpath).name.lower()
        if basename in ("labs", "lab", "labscodex"):
            # List numbered subfolders
            subs = sorted(
                d for d in dirnames
                if any(d.startswith(p) for p in (
                    "proof_", "escher_", "iteration-", "attempt_", "v", "chatbot"
                )) or d[0].isdigit()
            )
            labs.append((Path(dirpath), subs))
    return labs


def find_docs(root, max_depth):
    """Find key documentation files."""
    patterns = {
        "readme": [],
        "claude": [],
        "memory": [],
        "diary": [],
        "plan": [],
        "process": [],
    }
    root = Path(root).resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if depth > max_depth:
            dirnames.clear()
            continue
        skip = {"node_modules", "venv", ".venv", "__pycache__", "vendor", ".terraform", ".git"}
        dirnames[:] = [d for d in dirnames if d not in skip]
        for f in filenames:
            fl = f.lower()
            fp = Path(dirpath) / f
            if fl.startswith("readme"):
                patterns["readme"].append(fp)
            elif fl == "claude.md":
                patterns["claude"].append(fp)
            elif fl == "memory.md":
                patterns["memory"].append(fp)
            elif "diary" in fl and fl.endswith(".md"):
                patterns["diary"].append(fp)
            elif ("plan" in fl or "process" in fl) and fl.endswith(".md"):
                patterns["plan"].append(fp)
    return patterns


def detect_stack(repo_path):
    """Detect tech stack from marker files."""
    markers = {
        "package.json": "Node.js",
        "requirements.txt": "Python",
        "Pipfile": "Python",
        "pyproject.toml": "Python",
        "composer.json": "PHP",
        "Cargo.toml": "Rust",
        "go.mod": "Go",
        "Gemfile": "Ruby",
        "build.gradle": "Java/Kotlin",
        "pom.xml": "Java",
        "Makefile": "Make",
        "docker-compose.yml": "Docker",
        "Dockerfile": "Docker",
        "terraform.tfstate": "Terraform",
    }
    found = []
    for marker, label in markers.items():
        if (repo_path / marker).exists():
            found.append(label)
    # Deduplicate
    return list(dict.fromkeys(found))


def git_info(repo_path):
    """Collect git info for a repo."""
    branches_raw = run(["git", "branch", "-a", "--no-color"], cwd=repo_path)
    branches = [b.strip().lstrip("* ") for b in branches_raw.splitlines() if b.strip()]

    local_branches = [b for b in branches if not b.startswith("remotes/")]
    feature_branches = [
        b for b in branches
        if "feature/" in b or "feat/" in b or "hotfix/" in b or "copilot/" in b
    ]
    # Deduplicate: prefer remote name without prefix
    feature_names = set()
    for b in feature_branches:
        name = b.replace("remotes/origin/", "")
        feature_names.add(name)

    tags = run(["git", "tag", "-l", "--sort=-creatordate"], cwd=repo_path).splitlines()
    log = run(["git", "log", "--oneline", "-8", "--no-color"], cwd=repo_path).splitlines()
    current = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_path)

    # Count total remote branches (TC-* pattern = Jira tickets)
    tc_branches = [b for b in branches if "/TC-" in b]

    return {
        "current_branch": current,
        "local_branches": local_branches,
        "feature_branches": sorted(feature_names),
        "tc_ticket_branches": len(tc_branches),
        "total_remote_branches": len([b for b in branches if b.startswith("remotes/")]),
        "tags": tags[:10],
        "recent_log": log,
    }


def generate_index(root, max_depth):
    """Generate the full markdown index."""
    root = Path(root).resolve()
    lines = []

    lines.append(f"# Master Code Index — {root.name}")
    lines.append(f"")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"Root: `{root}`")
    lines.append("")

    # Top-level projects
    lines.append("## Projects")
    lines.append("")
    top_dirs = sorted(
        d for d in root.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    for d in top_dirs:
        stack = detect_stack(d)
        is_git = (d / ".git").exists()
        lines.append(f"### {d.name}")
        lines.append(f"- **Path:** `{d}`")
        if stack:
            lines.append(f"- **Stack:** {', '.join(stack)}")
        if is_git:
            lines.append(f"- **Git:** Yes")
        lines.append("")

    # Git repos
    lines.append("---")
    lines.append("## Git Repositories")
    lines.append("")
    repos = find_git_repos(root, max_depth)
    for repo in sorted(repos):
        rel = repo.relative_to(root)
        info = git_info(repo)
        stack = detect_stack(repo)

        lines.append(f"### `{rel}`")
        lines.append(f"- **Branch:** `{info['current_branch']}`")
        if stack:
            lines.append(f"- **Stack:** {', '.join(stack)}")
        if info["tags"]:
            lines.append(f"- **Tags:** {', '.join(info['tags'])}")
        if info["total_remote_branches"] > 2:
            lines.append(f"- **Remote branches:** {info['total_remote_branches']}")
        if info["tc_ticket_branches"]:
            lines.append(f"- **Jira ticket branches (TC-*):** {info['tc_ticket_branches']}")

        if info["recent_log"]:
            lines.append(f"- **Recent commits:**")
            for entry in info["recent_log"]:
                lines.append(f"  - `{entry}`")

        if info["feature_branches"]:
            shown = info["feature_branches"][:15]
            lines.append(f"- **Feature branches ({len(info['feature_branches'])}):**")
            for fb in shown:
                lines.append(f"  - `{fb}`")
            if len(info["feature_branches"]) > 15:
                lines.append(f"  - ... and {len(info['feature_branches']) - 15} more")
        lines.append("")

    # LABS
    lines.append("---")
    lines.append("## LABS / Numbered Iterations")
    lines.append("")
    labs = find_labs(root, max_depth)
    if not labs:
        lines.append("_No LABS directories found._")
        lines.append("")
    for lab_path, subs in sorted(labs):
        rel = lab_path.relative_to(root)
        lines.append(f"### `{rel}/`")
        if subs:
            for s in subs:
                sub_path = lab_path / s
                sub_stack = detect_stack(sub_path)
                stack_note = f" ({', '.join(sub_stack)})" if sub_stack else ""
                lines.append(f"- **{s}**{stack_note}")
        else:
            lines.append("- _(no numbered subfolders)_")
        lines.append("")

    # Key docs
    lines.append("---")
    lines.append("## Key Documentation")
    lines.append("")
    docs = find_docs(root, max_depth)
    for category, files in docs.items():
        if files:
            lines.append(f"### {category.title()}")
            for f in sorted(files):
                rel = f.relative_to(root)
                lines.append(f"- `{rel}`")
            lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Generate a master code index for a project directory"
    )
    parser.add_argument("root", help="Root directory to scan")
    parser.add_argument(
        "--output", "-o",
        help="Output file path (default: <root>/master-code-index.md)",
    )
    parser.add_argument(
        "--max-depth", "-d", type=int, default=5,
        help="Max directory depth to scan (default: 5)",
    )
    parser.add_argument(
        "--stdout", action="store_true",
        help="Print to stdout instead of writing a file",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"Error: {root} is not a directory", file=sys.stderr)
        sys.exit(1)

    index = generate_index(root, args.max_depth)

    if args.stdout:
        print(index)
    else:
        output = Path(args.output) if args.output else root / "master-code-index.md"
        output.write_text(index)
        print(f"Written to {output}")


if __name__ == "__main__":
    main()
