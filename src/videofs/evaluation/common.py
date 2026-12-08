"""Shared, trace-preserving evaluation runner."""

from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from loguru import logger

from ..agent import VideoFSAgent
from ..clients import OpenAICompatibleClient
from ..config import AgentConfig, ApiConfig


def format_multiple_choice_question(
    question: str,
    options: str | list[str],
    valid_letters: str,
) -> str:
    options_text = options if isinstance(options, str) else "\n".join(options)
    return f"""Based on the video content, answer the following multiple-choice question.

Question: {question}

Options:
{options_text}

Carefully analyze the video content, then give your answer. Please provide the final answer in the format "The answer is X", where X is one of {valid_letters}."""


def parse_answer(text: str, valid_letters: str) -> str | None:
    if not text:
        return None
    allowed = "".join(sorted(set(valid_letters.upper())))
    patterns = [
        rf"\\boxed\{{([{allowed}])\}}",
        rf"[Tt]he answer is\s*[:：]?\s*\(?([{allowed}])\)?",
        rf"[Ff]inal [Aa]nswer\s*[:：]?\s*\(?([{allowed}])\)?",
        rf"\b[Aa]nswer\s*[:：]\s*\(?([{allowed}])\)?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class EvaluationRunner:
    """Run questions with video-level parallelism and question-level trace files."""

    def __init__(
        self,
        api_config: ApiConfig,
        agent_config: AgentConfig,
        workspace_dir: str | Path,
        video_dir: str | Path,
        output_dir: str | Path,
        no_subtitles: bool,
        concurrency: int = 1,
        video_path_resolver: Callable[[dict[str, Any], Path], Path] | None = None,
    ) -> None:
        self.api_config = api_config
        self.agent_config = agent_config
        self.workspace_dir = Path(workspace_dir).resolve()
        self.video_dir = Path(video_dir).resolve()
        self.output_dir = Path(output_dir).resolve()
        self.no_subtitles = no_subtitles
        self.concurrency = max(1, concurrency)
        self.video_path_resolver = video_path_resolver or self._default_video_path
        self._lock = threading.Lock()

    def run(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            grouped.setdefault(str(row["video_id"]), []).append(row)
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            futures = {
                executor.submit(self._run_video, video_id, video_rows): video_id
                for video_id, video_rows in grouped.items()
            }
            for future in as_completed(futures):
                video_id = futures[future]
                try:
                    future.result()
                except Exception:
                    logger.exception(f"Video worker failed: {video_id}")
        summary = self.summarize(rows)
        atomic_write_json(self.output_dir / "summary.json", summary)
        return summary

    def _run_video(self, video_id: str, rows: list[dict[str, Any]]) -> None:
        pending = [row for row in rows if not self._result_path(row).exists()]
        if not pending:
            return
        workspace = self.workspace_dir / video_id
        video_path = self.video_path_resolver(pending[0], self.video_dir)
        if not workspace.is_dir():
            raise FileNotFoundError(f"workspace missing: {workspace}")
        if not video_path.is_file():
            raise FileNotFoundError(f"video missing: {video_path}")
        client = OpenAICompatibleClient(self.api_config)
        agent = VideoFSAgent(
            workspace=workspace,
            video_path=video_path,
            client=client,
            config=self.agent_config,
            no_subtitles=self.no_subtitles,
        )
        for row in pending:
            self._run_question(agent, row)

    def _run_question(self, agent: VideoFSAgent, row: dict[str, Any]) -> None:
        question_id = str(row["question_id"])
        started = time.monotonic()
        record = {
            "schema": "videofs-evaluation-v1",
            **row,
            "predicted": None,
            "correct": False,
            "error": None,
            "trace": None,
        }
        try:
            prompt = format_multiple_choice_question(
                question=str(row["question"]),
                options=row["options"],
                valid_letters=str(row["valid_letters"]),
            )
            trace = agent.run(prompt)
            predicted = parse_answer(trace.get("answer", ""), str(row["valid_letters"]))
            record.update(
                predicted=predicted,
                correct=predicted == str(row["answer"]).upper(),
                online_inference_seconds=trace["online_inference_seconds"],
                trace=trace,
            )
        except Exception as exc:
            record["error"] = repr(exc)
            record["online_inference_seconds"] = round(time.monotonic() - started, 3)
            logger.exception(f"Question failed: {question_id}")
        atomic_write_json(self._result_path(row), record)
        with self._lock:
            logger.info(
                f"{question_id}: predicted={record['predicted']} answer={row['answer']} "
                f"correct={record['correct']} time={record['online_inference_seconds']:.1f}s"
            )

    def summarize(self, expected_rows: list[dict[str, Any]]) -> dict[str, Any]:
        records = []
        for row in expected_rows:
            path = self._result_path(row)
            if path.exists():
                records.append(json.loads(path.read_text(encoding="utf-8")))
        total_expected = len(expected_rows)
        completed = len(records)
        correct = sum(bool(record.get("correct")) for record in records)
        valid_predictions = sum(record.get("predicted") is not None for record in records)
        elapsed_values = [float(record.get("online_inference_seconds") or 0) for record in records]
        prompt_tokens = 0
        completion_tokens = 0
        frames_viewed = 0
        for record in records:
            usage = ((record.get("trace") or {}).get("usage") or {})
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            frames_viewed += int(usage.get("frames_viewed") or 0)
        denominator = total_expected if total_expected else 1
        return {
            "schema": "videofs-summary-v1",
            "expected": total_expected,
            "completed": completed,
            "missing": total_expected - completed,
            "valid_predictions": valid_predictions,
            "correct": correct,
            "accuracy": correct / denominator,
            "errors": sum(record.get("error") is not None for record in records),
            "online_inference_seconds_total": sum(elapsed_values),
            "online_inference_seconds_per_question": (
                sum(elapsed_values) / completed if completed else None
            ),
            "prompt_tokens_total": prompt_tokens,
            "completion_tokens_total": completion_tokens,
            "prompt_tokens_per_question": prompt_tokens / completed if completed else None,
            "completion_tokens_per_question": completion_tokens / completed if completed else None,
            "frames_viewed_total": frames_viewed,
            "frames_viewed_per_question": frames_viewed / completed if completed else None,
            "api_config": {
                "model": self.api_config.model,
                "base_url": self.api_config.base_url,
                "protocol": self.api_config.protocol,
                "reasoning_model": self.api_config.reasoning_model,
                "reasoning_effort": self.api_config.reasoning_effort,
            },
            "agent_config": asdict(self.agent_config),
        }

    def _result_path(self, row: dict[str, Any]) -> Path:
        return self.output_dir / f"{row['question_id']}.json"

    @staticmethod
    def _default_video_path(row: dict[str, Any], video_dir: Path) -> Path:
        explicit = row.get("video_path")
        if explicit:
            path = Path(str(explicit))
            if path.is_absolute() and path.exists():
                return path
            candidate = video_dir / path
            if candidate.exists():
                return candidate
        return video_dir / f"{row['video_id']}.mp4"
