"""Video-MME v2 loader and official grouped scoring."""

from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import EvaluationRunner, atomic_write_json


def load_videomme_v2(
    parquet_path: str | Path,
    video_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    output = []
    for row in rows:
        video_id = str(row["video_id"])
        if video_ids is not None and video_id not in video_ids:
            continue
        options = row["options"]
        option_text = options if isinstance(options, str) else "\n".join(map(str, options))
        letters = "".join(re.findall(r"(?m)^\s*([A-H])\s*[.)]", option_text.upper()))
        output.append(
            {
                "dataset": "videomme_v2",
                "video_id": video_id,
                "question_id": str(row["question_id"]),
                "question": str(row["question"]),
                "options": option_text,
                "answer": str(row["answer"]).upper(),
                "valid_letters": letters or "ABCDEFGH",
                "group_type": row.get("group_type"),
                "group_structure": row.get("group_structure"),
                "level": row.get("level"),
                "second_head": row.get("second_head"),
                "third_head": row.get("third_head"),
            }
        )
    return output


def read_video_id_file(path: str | Path) -> set[str]:
    return {
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def append_official_scores(
    runner: EvaluationRunner,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, Any]:
    records_by_id = {}
    for row in rows:
        path = runner.output_dir / f"{row['question_id']}.json"
        if path.exists():
            records_by_id[str(row["question_id"])] = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        record = records_by_id.get(str(row["question_id"]))
        if record is None:
            continue
        grouped[str(row["video_id"])].append({**row, "correct": bool(record.get("correct"))})
    official = compute_official_metric(grouped)
    summary["videomme_v2_official"] = official
    atomic_write_json(runner.output_dir / "summary.json", summary)
    return summary


def compute_official_metric(
    groups: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    totals: list[float] = []
    relevance_scores: list[float] = []
    logic_scores: list[float] = []
    level_scores: dict[str, list[float]] = defaultdict(list)
    second_head_scores: dict[str, list[float]] = defaultdict(list)
    third_head_scores: dict[str, list[float]] = defaultdict(list)
    skipped_groups = 0
    for items in groups.values():
        items = sorted(items, key=lambda item: str(item["question_id"]))
        if len(items) != 4:
            skipped_groups += 1
            continue
        correctness = [1 if item["correct"] else 0 for item in items]
        metadata = items[-1]
        if metadata.get("group_type") == "relevance":
            score = _relevance_score(correctness)
            relevance_scores.append(score)
        elif metadata.get("group_type") == "logic":
            score = _logic_score(correctness, metadata.get("group_structure"))
            logic_scores.append(score)
        else:
            skipped_groups += 1
            continue
        totals.append(score)
        if metadata.get("level") is not None:
            level_scores[str(metadata["level"])].append(score)
        second_head_scores[str(metadata.get("second_head"))].append(score)
        third_head_scores[str(metadata.get("third_head"))].append(score)
    return {
        "score": _mean(totals),
        "relevance_score": _mean(relevance_scores),
        "logic_score": _mean(logic_scores),
        "by_level": {key: _mean(values) for key, values in sorted(level_scores.items())},
        "by_second_head": {
            key: _mean(values) for key, values in sorted(second_head_scores.items())
        },
        "by_third_head": {
            key: _mean(values) for key, values in sorted(third_head_scores.items())
        },
        "scored_groups": len(totals),
        "skipped_groups": skipped_groups,
    }


def _relevance_score(correctness: list[int]) -> float:
    return {0: 0.0, 1: 6.25, 2: 25.0, 3: 56.25, 4: 100.0}[sum(correctness)]


def _logic_score(correctness: list[int], structure: Any) -> float:
    parsed = ast.literal_eval(structure) if isinstance(structure, str) else structure
    last_correct_index = -1
    for index, value in enumerate(correctness):
        if value:
            last_correct_index = index
        else:
            break
    if parsed == [1, 2, 3, 4]:
        score_map = {0: 0.0, 1: 6.25, 2: 25.0, 3: 56.25, 4: 100.0}
    elif parsed == [1, [2, 3], 4]:
        score_map = {0: 0.0, 1: 100 / 12, 2: 400 / 12, 3: 700 / 12, 4: 100.0}
        if last_correct_index == 0 and correctness[2]:
            last_correct_index += 1
    elif parsed == [[1, 2], 3, 4]:
        score_map = {0: 0.0, 1: 10.0, 2: 20.0, 3: 50.0, 4: 100.0}
        if last_correct_index == -1 and correctness[1]:
            last_correct_index += 1
    else:
        raise ValueError(f"unknown group structure: {parsed!r}")
    return score_map[last_correct_index + 1]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None
