"""Literal search and bounded file-reading tools."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path


GREP_CONTEXT_LINES = 2
GREP_MAX_FILES = 10
READ_FILE_DEFAULT_LINES = 30
READ_FILE_MAX_CHARS = 12_000
READ_FILES_MAX = 5
READ_FILES_PER_FILE_MAX_CHARS = 6_000
_TIMESTAMP_RE = re.compile(r"\[\d+m\d+s\]")


def _resolve_workspace_path(
    workspace: str | Path, relative_path: str, no_subtitles: bool = False
) -> Path:
    root = Path(workspace).resolve()
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("path escapes the workspace") from exc
    if no_subtitles and candidate.is_relative_to((root / "subtitle").resolve()):
        raise PermissionError("Subtitle access is disabled")
    return candidate


def _text_files(
    workspace: str | Path, scope: str, no_subtitles: bool = False
) -> tuple[Path, list[Path]]:
    root = Path(workspace).resolve()
    target = _resolve_workspace_path(root, scope or ".", no_subtitles=no_subtitles)
    if target.is_file():
        files = [target] if target.suffix == ".txt" else []
    elif target.is_dir():
        files = sorted(
            item
            for item in target.rglob("*.txt")
            if "_cache" not in item.relative_to(root).parts
        )
    else:
        files = []
    if no_subtitles:
        subtitle_root = (root / "subtitle").resolve()
        files = [item for item in files if not item.resolve().is_relative_to(subtitle_root)]
    return root, files


def _match_only_in_timestamp(line: str, keyword: str) -> bool:
    without_timestamps = _TIMESTAMP_RE.sub("", line)
    lowered = keyword.lower()
    return lowered not in without_timestamps.lower() and lowered in line.lower()


def grep_search(
    keyword: str,
    workspace: str | Path,
    path: str = ".",
    offset: int = 0,
    no_subtitles: bool = False,
) -> str:
    if not keyword or not keyword.strip():
        return "[ERROR] Empty search keyword"
    alternatives = [item.strip().lower() for item in keyword.split("|") if item.strip()]
    if not alternatives:
        return "[ERROR] Empty search keyword"
    try:
        root, files = _text_files(workspace, path, no_subtitles=no_subtitles)
    except PermissionError as exc:
        return f"[ERROR] {exc}"
    except ValueError:
        return "[ERROR] Path traversal not allowed"

    matched_files: list[tuple[str, int, str]] = []
    total_matches = 0
    for file_path in files:
        try:
            lines = file_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            continue
        matches = []
        relative = str(file_path.relative_to(root))
        for index, line in enumerate(lines):
            lowered = line.lower()
            present = [item for item in alternatives if item in lowered]
            if not present:
                continue
            if "subtitle" in relative and all(
                _match_only_in_timestamp(line, item) for item in present
            ):
                continue
            matches.append(index)
        if not matches:
            continue

        total_matches += len(matches)
        block = [
            f"=== {relative} ({len(matches)} match{'es' if len(matches) != 1 else ''}) ==="
        ]
        previous_end = -1
        for match_index in matches:
            context_start = max(0, match_index - GREP_CONTEXT_LINES)
            context_end = min(len(lines) - 1, match_index + GREP_CONTEXT_LINES)
            if context_start <= previous_end + 1:
                context_start = previous_end + 1
            elif previous_end >= 0:
                block.append("--")
            for line_index in range(context_start, context_end + 1):
                marker = ">" if line_index == match_index else " "
                block.append(f"{marker}{line_index + 1:4d}| {lines[line_index]}")
            previous_end = context_end
        matched_files.append((relative, len(matches), "\n".join(block)))

    if not matched_files:
        return f"No matches found for: {keyword.strip()}"

    safe_offset = max(0, int(offset or 0))
    page = matched_files[safe_offset : safe_offset + GREP_MAX_FILES]
    output = [item[2] for item in page]
    remaining = len(matched_files) - safe_offset - len(page)
    if remaining > 0:
        next_offset = safe_offset + GREP_MAX_FILES
        hidden = matched_files[next_offset:]
        summary = "\n".join(f"  {name}: {count} matches" for name, count, _ in hidden[:10])
        output.append(
            f"<hint>{remaining} more file(s) matched but are not shown:\n{summary}\n"
            f"Use offset={next_offset} for the next page, or narrow path.</hint>"
        )
    header = (
        f"Found '{keyword.strip()}' in {len(matched_files)} file(s) "
        f"({total_matches} total matches):"
    )
    return header + "\n\n" + "\n\n".join(output)


def _count_words(text: str) -> int:
    cjk = sum(1 for character in text if unicodedata.category(character).startswith("Lo"))
    latin = len(re.findall(r"[A-Za-z]+", text))
    return cjk + latin


def read_file(
    workspace: str | Path,
    file_path: str,
    start_line: int = 1,
    end_line: int = -1,
    no_subtitles: bool = False,
) -> str:
    if not file_path or not file_path.strip():
        return "[ERROR] No file path provided"
    try:
        path = _resolve_workspace_path(workspace, file_path.strip(), no_subtitles=no_subtitles)
    except PermissionError as exc:
        return f"[ERROR] {exc}"
    except ValueError:
        return "[ERROR] Path traversal not allowed"
    if not path.is_file():
        return f"[NOT FOUND] {file_path.strip()}"
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        return f"[ERROR] Cannot read {file_path.strip()}: {exc}"

    total_lines = len(lines)
    requested_start = max(1, int(start_line or 1))
    if requested_start > total_lines:
        return (
            f"Error: start_line {requested_start} exceeds file length "
            f"({total_lines} lines) for '{file_path.strip()}'."
        )
    requested_end = (
        min(int(end_line), total_lines)
        if end_line and int(end_line) > 0
        else min(requested_start + READ_FILE_DEFAULT_LINES - 1, total_lines)
    )
    selected = lines[requested_start - 1 : requested_end]
    numbered = "\n".join(
        f"{index:4d}| {line}"
        for index, line in enumerate(selected, start=requested_start)
    )
    truncated = False
    if len(numbered) > READ_FILE_MAX_CHARS:
        cut = numbered[:READ_FILE_MAX_CHARS].rfind("\n")
        numbered = numbered[: cut if cut > 0 else READ_FILE_MAX_CHARS]
        truncated = True
    shown_lines = numbered.count("\n") + 1 if numbered else 0
    shown_end = requested_start + shown_lines - 1
    total_words = _count_words("\n".join(lines))
    shown_words = _count_words("\n".join(lines[requested_start - 1 : shown_end]))
    if requested_start == 1 and shown_end == total_lines:
        header = f"Content of {file_path.strip()} ({total_lines} lines, {total_words} words):"
    else:
        header = (
            f"Content of {file_path.strip()}, lines {requested_start}-{shown_end} "
            f"(file has {total_lines} lines, showing {shown_words}/{total_words} words):"
        )
    result = f"{header}\n{numbered}"
    if truncated or shown_end < total_lines:
        result += (
            f"\n<hint>{total_lines - shown_end} more lines remain in this file "
            f"(next: line {shown_end + 1}).</hint>"
        )
    return result


def read_files(
    workspace: str | Path, paths: list[str], no_subtitles: bool = False
) -> str:
    if not paths or not isinstance(paths, list):
        return "[ERROR] `paths` must be a non-empty list of file paths."
    if len(paths) > READ_FILES_MAX:
        return f"[ERROR] Too many files ({len(paths)}). Maximum is {READ_FILES_MAX} per call."
    output = []
    for relative_path in paths:
        relative_path = str(relative_path).strip()
        try:
            path = _resolve_workspace_path(workspace, relative_path, no_subtitles=no_subtitles)
        except PermissionError as exc:
            output.append(f"--- {relative_path} ---\n[ERROR] {exc}")
            continue
        except ValueError:
            output.append(f"--- {relative_path} ---\n[ERROR] Path traversal not allowed")
            continue
        if not path.is_file():
            output.append(f"--- {relative_path} ---\n[NOT FOUND] {relative_path}")
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError) as exc:
            output.append(f"--- {relative_path} ---\n[ERROR] Cannot read {relative_path}: {exc}")
            continue
        content = "\n".join(lines)
        if len(content) > READ_FILES_PER_FILE_MAX_CHARS:
            head_count = int(len(lines) * 0.6)
            tail_count = int(len(lines) * 0.2)
            omitted = len(lines) - head_count - tail_count
            content = "\n".join(
                lines[:head_count]
                + [f"... ({omitted} lines omitted)"]
                + lines[-tail_count:]
            )
        output.append(f"--- {relative_path} ({len(lines)} lines) ---\n{content}")
    return "\n\n".join(output)
