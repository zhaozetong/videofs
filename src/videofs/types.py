"""Shared data structures for model, tool, and evaluation records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ModelResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass
class ToolResult:
    content: str
    frames_viewed: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    accessed_intervals: list[tuple[float, float]] = field(default_factory=list)
    error: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    frames_viewed: int = 0
    tool_calls: int = 0
    model_calls: int = 0
    failed_model_calls: int = 0

    def add_response(self, response: ModelResponse) -> None:
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens
        self.model_calls += 1

    def add_tool_result(self, result: ToolResult) -> None:
        self.prompt_tokens += result.prompt_tokens
        self.completion_tokens += result.completion_tokens
        self.frames_viewed += result.frames_viewed
        self.tool_calls += 1

    def to_dict(self) -> dict[str, int]:
        return asdict(self)
