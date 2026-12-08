"""On-demand source-frame verification tools."""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np

from ..clients import OpenAICompatibleClient
from ..types import ToolResult
from ..utils import format_time


def sample_frames(
    video_path: str | Path,
    start_time: float,
    end_time: float,
    num_frames: int,
    max_resolution: int,
) -> tuple[list[str], list[float], str | None]:
    path = Path(video_path)
    if not path.is_file():
        return [], [], None
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        return [], [], None
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps else 0.0
    start = max(0.0, min(float(start_time), duration))
    end = max(start + 0.5, min(float(end_time), duration))
    start_frame = int(start * fps)
    end_frame = max(start_frame, int(end * fps))
    positions = np.linspace(
        start_frame,
        end_frame,
        min(max(1, num_frames), max(1, end_frame - start_frame + 1)),
        dtype=int,
    )
    encoded: list[str] = []
    timestamps: list[float] = []
    frame_size = None
    for position in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(position))
        ok, frame = capture.read()
        if not ok or frame is None:
            continue
        height, width = frame.shape[:2]
        largest_side = max(height, width)
        if largest_side > max_resolution:
            scale = max_resolution / largest_side
            frame = cv2.resize(frame, (int(width * scale), int(height * scale)))
        if frame_size is None:
            frame_size = f"{frame.shape[1]}x{frame.shape[0]}"
        ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ok:
            encoded.append(base64.b64encode(buffer.tobytes()).decode("ascii"))
            timestamps.append(float(position) / fps)
    capture.release()
    return encoded, timestamps, frame_size


def browse_frames(
    video_path: str | Path,
    start_time: float,
    end_time: float,
    query: str,
    client: OpenAICompatibleClient,
    num_frames: int = 32,
) -> ToolResult:
    images, timestamps, _ = sample_frames(
        video_path, start_time, end_time, num_frames=num_frames, max_resolution=768
    )
    if not images:
        return ToolResult(
            content="[ERROR] Could not extract frames from the specified range",
            error="frame_extraction_failed",
        )
    timestamp_labels = ", ".join(
        f"Frame-{index + 1}({format_time(timestamp)})"
        for index, timestamp in enumerate(timestamps)
    )
    prompt = (
        f"These are {len(images)} frames sampled from a video "
        f"(time range: {format_time(start_time)} - {format_time(end_time)}).\n"
        f"Timestamps: {timestamp_labels}\n\n"
        f"Question: {query}\n\n"
        "Provide a detailed answer based on what you observe in these frames."
    )
    response = client.describe_images(prompt, images, max_tokens=2048)
    content = response.content or "[ERROR] Empty VLM response"
    return ToolResult(
        content=content,
        frames_viewed=len(images),
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        accessed_intervals=[(float(start_time), float(end_time))],
        error=None if response.content else "empty_vlm_response",
        details={
            "finish_reason": response.finish_reason,
            "request_attempts": response.raw.get("_videofs_request_attempts", []),
            "empty_attempts": response.raw.get("_videofs_empty_attempts", []),
        },
    )


def inspect_frames(
    video_path: str | Path,
    timestamp: float,
    query: str,
    client: OpenAICompatibleClient,
    num_frames: int = 5,
    window_seconds: float = 2.0,
) -> ToolResult:
    start = max(0.0, float(timestamp) - window_seconds)
    end = float(timestamp) + window_seconds
    images, timestamps, _ = sample_frames(
        video_path, start, end, num_frames=num_frames, max_resolution=1280
    )
    if not images:
        return ToolResult(
            content="[ERROR] Could not extract frames at the specified timestamp",
            error="frame_extraction_failed",
        )
    actual_start = min(timestamps)
    actual_end = max(timestamps)
    prompt = (
        f"These are {len(images)} high-resolution frames from a continuous "
        f"{format_time(actual_start)}-{format_time(actual_end)} segment of a video.\n"
        f"Frame timestamps: {', '.join(format_time(item) for item in timestamps)}\n\n"
    )
    if query.strip():
        prompt += f"**Focus**: {query.strip()}\n\n"
    prompt += (
        "This is a SHORT continuous clip — describe it as one scene, not frame-by-frame.\n"
        "Include:\n"
        "- What is happening (use timestamps like 'At 05m30s, ...')\n"
        "- People visible: appearance, clothing, actions, expressions\n"
        "- Any text/numbers on screen (read exactly)\n"
        "- Colors, objects, spatial layout\n"
        "Be specific and concise."
    )
    response = client.describe_images(prompt, images, max_tokens=800)
    if response.content:
        content = (
            f"[Frames {format_time(actual_start)}-{format_time(actual_end)}] "
            f"{response.content}"
        )
        error = None
    else:
        content = "[ERROR] Empty VLM response"
        error = "empty_vlm_response"
    return ToolResult(
        content=content,
        frames_viewed=len(images),
        prompt_tokens=response.prompt_tokens,
        completion_tokens=response.completion_tokens,
        accessed_intervals=[(actual_start, actual_end)],
        error=error,
        details={
            "finish_reason": response.finish_reason,
            "request_attempts": response.raw.get("_videofs_request_attempts", []),
            "empty_attempts": response.raw.get("_videofs_empty_attempts", []),
        },
    )
