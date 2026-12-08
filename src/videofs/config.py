"""Typed configuration for the public VideoFS pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


ApiProtocol = Literal["chat_completions", "responses"]


@dataclass(frozen=True)
class ApiConfig:
    """Configuration for one explicit OpenAI-compatible endpoint."""

    model: str
    base_url: str
    api_key: str
    protocol: ApiProtocol = "chat_completions"
    reasoning_model: bool = True
    reasoning_effort: str = "medium"
    timeout_seconds: float = 600.0
    max_retries: int = 3

    def __post_init__(self) -> None:
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if not self.base_url.strip():
            raise ValueError("base_url must not be empty")
        if self.protocol not in {"chat_completions", "responses"}:
            raise ValueError(f"unsupported protocol: {self.protocol}")
        if self.max_retries < 1:
            raise ValueError("max_retries must be at least 1")


@dataclass(frozen=True)
class AgentConfig:
    """Online inference settings shared by every evaluation adapter."""

    max_iterations: int = 15
    context_token_budget: int = 100_000
    keep_recent_tool_results: int = 3
    max_context_images: int = 10
    model_max_tokens: int = 32_768
    non_reasoning_max_tokens: int = 8_192
    visual_browse_frames: int = 32
    visual_inspect_frames: int = 5
    visual_inspect_window_seconds: float = 2.0

    def __post_init__(self) -> None:
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if self.context_token_budget < 1_000:
            raise ValueError("context_token_budget is unexpectedly small")


@dataclass(frozen=True)
class BuildConfig:
    """Question-independent workspace materialization settings."""

    segment_seconds: int = 60
    frames_per_segment: int = 40
    overview_frames: int = 40
    min_short_edge: int = 512
    caption_workers: int = 1
    overwrite: bool = False

    def __post_init__(self) -> None:
        if self.segment_seconds < 1:
            raise ValueError("segment_seconds must be positive")
        if not 1 <= self.frames_per_segment <= 64:
            raise ValueError("frames_per_segment must be between 1 and 64")
        if not 1 <= self.overview_frames <= 64:
            raise ValueError("overview_frames must be between 1 and 64")
        if self.caption_workers < 1:
            raise ValueError("caption_workers must be at least 1")


@dataclass(frozen=True)
class EvaluationPaths:
    """Explicit paths used by an evaluation run."""

    dataset_file: Path
    video_dir: Path
    workspace_dir: Path
    output_dir: Path
    subtitle_dir: Path | None = None
