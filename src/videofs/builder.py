"""Question-independent video-to-workspace materialization."""

from __future__ import annotations

import base64
import json
import math
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .clients import OpenAICompatibleClient
from .config import BuildConfig
from .types import UsageStats
from .utils import format_subtitle_lines, format_time, parse_srt, split_sentences


class WorkspaceBuilder:
    """Build the exact text workspace consumed by the online agent."""

    def __init__(
        self,
        caption_client: OpenAICompatibleClient,
        config: BuildConfig | None = None,
    ) -> None:
        self.caption_client = caption_client
        self.config = config or BuildConfig()

    def build(
        self,
        video_path: str | Path,
        workspace_root: str | Path,
        video_id: str | None = None,
        title: str | None = None,
        subtitle_path: str | Path | None = None,
    ) -> Path:
        build_started_at = datetime.now(timezone.utc)
        build_started_monotonic = time.monotonic()
        video = Path(video_path).resolve()
        if not video.is_file():
            raise FileNotFoundError(f"video does not exist: {video}")
        identifier = video_id or video.stem
        output = Path(workspace_root).resolve() / identifier
        if output.exists():
            if not self.config.overwrite:
                self._validate_workspace(output)
                return output
            shutil.rmtree(output)
        (output / "caption").mkdir(parents=True)
        (output / "_cache").mkdir()

        metadata = self._video_metadata(video)
        self._write_metadata(output, identifier, metadata, title)
        subtitle_segments = self._load_subtitles(subtitle_path)
        if subtitle_segments:
            (output / "subtitle").mkdir()

        usage = UsageStats()
        usage_lock = threading.Lock()
        errors: list[dict[str, Any]] = []
        segments = self._segments(metadata["duration"], self.config.segment_seconds)

        overview, overview_response, overview_frame_count = self._caption_range(
            video,
            start=0.0,
            end=metadata["duration"],
            max_frames=self.config.overview_frames,
        )
        with usage_lock:
            usage.add_response(overview_response)
            usage.frames_viewed += overview_frame_count
        (output / "overview.txt").write_text(
            "\n".join(split_sentences(overview)) if overview else "(No overview available)",
            encoding="utf-8",
        )
        if not overview:
            errors.append({"scope": "overview", "error": "empty_caption"})

        def build_segment(segment: tuple[float, float]) -> dict[str, Any]:
            start, end = segment
            caption, response, frame_count = self._caption_range(
                video,
                start=start,
                end=end,
                max_frames=self.config.frames_per_segment,
            )
            with usage_lock:
                usage.add_response(response)
                usage.frames_viewed += frame_count
            file_name = f"{format_time(start)}-{format_time(end)}.txt"
            lines = [f"[{format_time(start)} - {format_time(end)}]", ""]
            lines.extend(split_sentences(caption) if caption else ["(No caption)"])
            (output / "caption" / file_name).write_text("\n".join(lines), encoding="utf-8")
            if subtitle_segments:
                subtitle = format_subtitle_lines(subtitle_segments, start, end)
                if subtitle:
                    (output / "subtitle" / file_name).write_text(subtitle, encoding="utf-8")
            return {
                "start": start,
                "end": end,
                "file": f"caption/{file_name}",
                "caption_empty": not bool(caption),
                "frames_sampled": frame_count,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
            }

        segment_records = []
        if self.config.caption_workers == 1:
            segment_records = [build_segment(segment) for segment in segments]
        else:
            with ThreadPoolExecutor(max_workers=self.config.caption_workers) as executor:
                futures = {executor.submit(build_segment, segment): segment for segment in segments}
                for future in as_completed(futures):
                    segment = futures[future]
                    try:
                        segment_records.append(future.result())
                    except Exception as exc:
                        errors.append(
                            {
                                "scope": "segment",
                                "start": segment[0],
                                "end": segment[1],
                                "error": repr(exc),
                            }
                        )
            segment_records.sort(key=lambda item: item["start"])

        for record in segment_records:
            if record["caption_empty"]:
                errors.append(
                    {
                        "scope": "segment",
                        "start": record["start"],
                        "end": record["end"],
                        "error": "empty_caption",
                    }
                )
        complete = len(segment_records) == len(segments) and not errors

        build_finished_at = datetime.now(timezone.utc)
        manifest = {
            "schema": "videofs-workspace-v1",
            "complete": complete,
            "video_id": identifier,
            "source_video": str(video),
            "created_at": build_started_at.isoformat(),
            "finished_at": build_finished_at.isoformat(),
            "offline_build_seconds": round(time.monotonic() - build_started_monotonic, 3),
            "metadata": metadata,
            "build_config": asdict(self.config),
            "caption_model": self.caption_client.model,
            "caption_api_protocol": self.caption_client.config.protocol,
            "usage": usage.to_dict(),
            "overview": {
                "frames_sampled": overview_frame_count,
                "caption_empty": not bool(overview),
                "prompt_tokens": overview_response.prompt_tokens,
                "completion_tokens": overview_response.completion_tokens,
            },
            "segments": segment_records,
            "errors": errors,
        }
        (output / "workspace.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._validate_workspace(output)
        return output

    def _caption_range(
        self,
        video_path: Path,
        start: float,
        end: float,
        max_frames: int,
    ) -> tuple[str, Any, int]:
        from .types import ModelResponse

        frames, timestamps = self._sample_caption_frames(
            video_path,
            start=start,
            end=end,
            max_frames=max_frames,
            min_short_edge=self.config.min_short_edge,
        )
        if not frames:
            return "", ModelResponse(finish_reason="no_frames"), 0
        duration = max(0.0, end - start)
        interval = duration / max(1, len(frames))
        prompt = (
            f"These are {len(frames)} frames sampled uniformly from a {duration:.0f}-second video clip "
            f"(frame 1 = start, frame {len(frames)} = end, ≈{interval:.1f}s per frame).\n\n"
            "Describe the key content of this clip. Reference frame numbers as anchors "
            "to indicate WHEN things happen — you do NOT need to mention every frame. "
            "Focus on:\n"
            "- Scene changes and transitions\n"
            "- People, their actions and interactions\n"
            "- On-screen text (titles, names, labels — each unique text once)\n"
            "- Important events or objects\n\n"
            "Use frame references like (frame 5) or (frames 10-15) to anchor your descriptions. "
            f"Write 3-6 paragraphs. "
            f"Frame numbers must be between 1 and {len(frames)}."
        )
        aggregate = ModelResponse()
        caption = ""
        last_response = ModelResponse()
        for temperature in (0.0, 0.3, 0.7):
            last_response = self.caption_client.describe_images(
                prompt,
                frames,
                max_tokens=1500,
                temperature=temperature,
            )
            aggregate.prompt_tokens += last_response.prompt_tokens
            aggregate.completion_tokens += last_response.completion_tokens
            caption = last_response.content
            if caption and not self._is_caption_degenerate(caption):
                break
        if caption and self._is_caption_degenerate(caption):
            caption = self._repair_caption(caption)
        aggregate.content = caption
        aggregate.finish_reason = last_response.finish_reason
        aggregate.raw = last_response.raw
        caption = self._inject_timestamps(caption, start, duration, len(timestamps))
        return caption, aggregate, len(frames)

    @staticmethod
    def _sample_caption_frames(
        video_path: Path,
        start: float,
        end: float,
        max_frames: int,
        min_short_edge: int,
    ) -> tuple[list[str], list[float]]:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return [], []
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        available = max(1, int(max(0.0, end - start) * fps))
        count = min(max_frames, available)
        timestamps = np.linspace(start, end, count + 2)[1:-1]
        encoded: list[str] = []
        actual_timestamps: list[float] = []
        for timestamp in timestamps:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(float(timestamp) * fps))
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            height, width = frame.shape[:2]
            short_edge = min(height, width)
            if short_edge != min_short_edge:
                scale = min_short_edge / short_edge
                new_width = max(28, round(width * scale / 28) * 28)
                new_height = max(28, round(height * scale / 28) * 28)
                frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok:
                encoded.append(base64.b64encode(buffer.tobytes()).decode("ascii"))
                actual_timestamps.append(float(timestamp))
        capture.release()
        return encoded, actual_timestamps

    @staticmethod
    def _repair_caption(text: str) -> str:
        if not text:
            return ""
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        deduplicated = []
        previous = None
        for sentence in sentences:
            normalized = sentence.strip().lower()
            if normalized and normalized == previous:
                continue
            previous = normalized
            deduplicated.append(sentence)
        repaired = " ".join(deduplicated)
        if len(repaired) > 2_000 and "." not in repaired[-300:]:
            final_period = repaired.rfind(".")
            repaired = repaired[: final_period + 1] if final_period > 100 else repaired[:1_000]
        return repaired

    @staticmethod
    def _is_caption_degenerate(text: str, repeated_sentence_threshold: int = 6) -> bool:
        if not text:
            return False
        lines = text.strip().splitlines()
        final_line = lines[-1] if lines else ""
        if len(final_line) > 500 and "." not in final_line[-200:]:
            return True
        if len(text) > 2_000 and "." not in text[-300:]:
            return True
        previous = None
        run = 0
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            normalized = sentence.strip().lower()
            if normalized and normalized == previous:
                run += 1
                if run >= repeated_sentence_threshold:
                    return True
            else:
                previous = normalized
                run = 1
        return False

    @staticmethod
    def _inject_timestamps(text: str, start: float, duration: float, frame_count: int) -> str:
        if not text or frame_count < 1:
            return text
        interval = duration / frame_count

        def replace_range(match: re.Match[str]) -> str:
            first = int(match.group(1))
            last = int(match.group(2))
            range_start = start + (first - 1) * interval
            range_end = start + (last - 1) * interval
            return f"{match.group(0)}, ~{format_time(range_start)}-{format_time(range_end)}"

        def replace_single(match: re.Match[str]) -> str:
            frame_number = int(match.group(1))
            timestamp = start + (frame_number - 1) * interval
            return f"{match.group(0)}, ~{format_time(timestamp)}"

        text = re.sub(
            r"\(frames?\s+(\d+)\s*[-–]\s*(\d+)\)",
            replace_range,
            text,
            flags=re.IGNORECASE,
        )
        return re.sub(
            r"\(frame\s+(\d+)\)", replace_single, text, flags=re.IGNORECASE
        )

    @staticmethod
    def _video_metadata(video_path: Path) -> dict[str, Any]:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"cannot open video: {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if fps <= 0:
            raise RuntimeError(f"invalid video FPS: {video_path}")
        return {
            "duration": frame_count / fps,
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
        }

    @staticmethod
    def _write_metadata(
        output: Path,
        video_id: str,
        metadata: dict[str, Any],
        title: str | None,
    ) -> None:
        lines = [f"Video ID: {video_id}"]
        if title:
            lines.append(f"Title: {title}")
        lines.extend(
            [
                f"Duration: {format_time(metadata['duration'])} ({metadata['duration']:.0f}s)",
                f"Resolution: {metadata['width']}x{metadata['height']}",
                f"FPS: {metadata['fps']}",
            ]
        )
        (output / "metadata.txt").write_text("\n".join(lines), encoding="utf-8")

    @staticmethod
    def _segments(duration: float, segment_seconds: int) -> list[tuple[float, float]]:
        return [
            (float(start), min(float(start + segment_seconds), duration))
            for start in range(0, max(1, math.ceil(duration)), segment_seconds)
            if start < duration
        ]

    @staticmethod
    def _load_subtitles(path: str | Path | None) -> list[dict[str, Any]]:
        if path is None:
            return []
        subtitle_path = Path(path)
        if not subtitle_path.is_file():
            raise FileNotFoundError(f"subtitle file does not exist: {subtitle_path}")
        if subtitle_path.suffix.lower() == ".srt":
            return parse_srt(subtitle_path)
        if subtitle_path.suffix.lower() == ".jsonl":
            words = []
            for line in subtitle_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                item = json.loads(line)
                words.append(
                    {
                        "start": float(item["start_time"]),
                        "end": float(item["end_time"]),
                        "text": str(item["text"]),
                    }
                )
            return words
        raise ValueError("subtitle_path must be an SRT or JSONL file")

    @staticmethod
    def _validate_workspace(output: Path) -> None:
        required = [
            output / "metadata.txt",
            output / "overview.txt",
            output / "caption",
            output / "workspace.json",
        ]
        if not all(path.exists() for path in required):
            raise RuntimeError(f"incomplete workspace: {output}")
        if not any((output / "caption").glob("*.txt")):
            raise RuntimeError(f"workspace has no caption files: {output}")
        manifest = json.loads((output / "workspace.json").read_text(encoding="utf-8"))
        if not manifest.get("complete"):
            raise RuntimeError(
                f"workspace build contains errors; inspect {output / 'workspace.json'}"
            )
        expected = len(manifest.get("segments") or [])
        actual = len(list((output / "caption").glob("*.txt")))
        if expected != actual:
            raise RuntimeError(
                f"workspace caption count mismatch: expected {expected}, found {actual}"
            )
