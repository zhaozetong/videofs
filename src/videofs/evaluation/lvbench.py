"""LVBench parquet loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_lvbench(
    parquet_path: str | Path,
    video_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    output = []
    for row in rows:
        video_id = str(row["key"])
        if video_ids is not None and video_id not in video_ids:
            continue
        raw_question = str(row["question"])
        parts = raw_question.split("\n", 1)
        question = parts[0].strip()
        options = parts[1].strip() if len(parts) > 1 else ""
        output.append(
            {
                "dataset": "lvbench",
                "video_id": video_id,
                "question_id": str(row["uid"]),
                "question": question,
                "options": options,
                "answer": str(row["answer"]).strip().upper(),
                "valid_letters": "ABCD",
                "video_path": row.get("video_path"),
                "time_reference": row.get("time_reference"),
                "question_type": row.get("question_type"),
                "video_type": row.get("type"),
            }
        )
    return output
