"""Persistent per-question scratchpad tool."""

from __future__ import annotations

from pathlib import Path


SCRATCHPAD_PATH = "_cache/scratchpad.md"
SCRATCHPAD_MAX_CHARS = 4_000


def write_note(workspace: str | Path, content: str, mode: str = "append") -> str:
    if not content or not content.strip():
        return "[ERROR] Empty note content."
    if mode not in {"append", "overwrite"}:
        return "[ERROR] mode must be 'append' or 'overwrite'."
    scratchpad = Path(workspace).resolve() / SCRATCHPAD_PATH
    scratchpad.parent.mkdir(parents=True, exist_ok=True)
    note = content.strip()
    if mode == "overwrite":
        updated = note + "\n"
    else:
        existing = scratchpad.read_text(encoding="utf-8") if scratchpad.exists() else ""
        updated = (existing.rstrip("\n") + "\n" + note + "\n").lstrip("\n")
    if len(updated) > SCRATCHPAD_MAX_CHARS:
        updated = "...(earlier notes trimmed)\n" + updated[-SCRATCHPAD_MAX_CHARS:]
    scratchpad.write_text(updated, encoding="utf-8")
    return f"Scratchpad updated ({len(updated)} chars):\n{updated.strip()}"
