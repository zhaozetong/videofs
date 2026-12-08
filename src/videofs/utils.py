"""Time, subtitle, and file-format helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


def format_time(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes:02d}m{secs:02d}s"


def parse_time(value: str | int | float) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().lower()
    try:
        return float(text)
    except ValueError:
        pass
    match = re.fullmatch(
        r"(?:(?P<hours>\d+(?:\.\d+)?)h)?"
        r"(?:(?P<minutes>\d+(?:\.\d+)?)m)?"
        r"(?:(?P<seconds>\d+(?:\.\d+)?)s)?",
        text,
    )
    if not match or not any(match.groupdict().values()):
        raise ValueError(f"invalid time value: {value!r}")
    hours = float(match.group("hours") or 0)
    minutes = float(match.group("minutes") or 0)
    seconds = float(match.group("seconds") or 0)
    return hours * 3600 + minutes * 60 + seconds


def split_sentences(text: str) -> list[str]:
    if not text or not text.strip():
        return []
    output: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > 300:
            output.extend(
                part.strip()
                for part in re.split(r"(?<=[,;])\s+", sentence)
                if part.strip()
            )
        else:
            output.append(sentence)
    return output


def parse_srt(path: str | Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\n\s*\n", text.strip())
    output: list[dict[str, Any]] = []
    time_pattern = re.compile(
        r"(?P<sh>\d+):(?P<sm>\d+):(?P<ss>\d+)[,.](?P<sms>\d+)\s*-->\s*"
        r"(?P<eh>\d+):(?P<em>\d+):(?P<es>\d+)[,.](?P<ems>\d+)"
    )
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        timing_index = next((i for i, line in enumerate(lines) if "-->" in line), None)
        if timing_index is None:
            continue
        match = time_pattern.search(lines[timing_index])
        if not match:
            continue
        values = {key: int(value) for key, value in match.groupdict().items()}
        start = values["sh"] * 3600 + values["sm"] * 60 + values["ss"] + values["sms"] / 1000
        end = values["eh"] * 3600 + values["em"] * 60 + values["es"] + values["ems"] / 1000
        subtitle = " ".join(lines[timing_index + 1 :]).strip()
        if subtitle:
            output.append({"start": start, "end": end, "text": subtitle})
    return output


def format_subtitle_lines(
    segments: list[dict[str, Any]], start: float, end: float
) -> str:
    lines = []
    for segment in segments:
        if float(segment["end"]) <= start or float(segment["start"]) >= end:
            continue
        lines.append(f"[{format_time(float(segment['start']))}] {segment['text']}")
    return "\n".join(lines)
