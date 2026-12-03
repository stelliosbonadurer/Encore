"""Filesystem locations shared by the CLI, scripts, and tests.

Versioned resources (prompts, knowledge base) ship inside the package.
Runtime state (personal memory, traces, evaluation runs) lives under the
git-ignored ``data/`` directory at the repository root, so generated output
never lands beside source code.
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]

# Versioned resources.
PROMPTS_DIR = PACKAGE_DIR / "prompts"
KNOWLEDGE_DIR = PACKAGE_DIR / "knowledge_base"
# Midterm prompt, used with --no-mcp and by the midterm evaluation runner.
SYSTEM_PROMPT = PROMPTS_DIR / "system_v4.md"
# Adds the setlist workflow; used when the MCP feature is on.
LIVE_SYSTEM_PROMPT = PROMPTS_DIR / "system_v5.md"
# The validator's own prompt (final project, Part 4A).
VALIDATOR_PROMPT = PROMPTS_DIR / "validator_v4.md"
# The reflexion note's own prompt (final project, Part 2B).
REFLEXION_PROMPT = PROMPTS_DIR / "reflexion_v2.md"

# The supervisor and its workers, one short prompt each (final project, Part 5).
SUPERVISOR_PROMPT = PROMPTS_DIR / "supervisor_v3.md"
WORKER_PROMPTS = {
    name: PROMPTS_DIR / f"worker_{name}_v1.md" for name in ("setlist", "listening", "playlist")
}

# Versioned evaluation inputs (datasets and fault-injection fixtures).
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
INJECTIONS_DIR = EVALUATION_DIR / "injections"

# Pinned third-party MCP servers (package.json + package-lock.json; `npm ci`).
MCP_SERVERS_DIR = PROJECT_ROOT / "mcp_servers"
SETLIST_MCP_DIR = MCP_SERVERS_DIR / "setlist-mcp"

# Git-ignored runtime state.
DATA_DIR = PROJECT_ROOT / "data"
TRACES_DIR = DATA_DIR / "traces"
RUNS_DIR = DATA_DIR / "runs"


def resolve_memory_root(configured: str | Path) -> Path:
    """Absolute ENCORE_MEMORY_DIR values win; relative ones resolve under data/."""
    path = Path(configured)
    return path if path.is_absolute() else DATA_DIR / path
