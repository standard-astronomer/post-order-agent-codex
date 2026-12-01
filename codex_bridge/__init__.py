"""Local Chat Completions adapter for the signed-in Codex CLI."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".codex-workshop"
DEFAULT_CODEX_MODEL = "gpt-6.2-sol"
