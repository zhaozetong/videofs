"""Mainline VideoFS agent with six explicit tools and complete traces."""

from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from loguru import logger

from .clients import ApiRequestError, OpenAICompatibleClient
from .config import AgentConfig
from .prompts import build_first_user_message, build_system_prompt
from .tools import (
    TOOL_DEFINITIONS,
    TOOL_NAMES,
    browse_frames,
    grep_search,
    inspect_frames,
    read_file,
    read_files,
    write_note,
)
from .types import ModelResponse, ToolResult, UsageStats
from .utils import parse_time


_ANSWER_PATTERN = re.compile(r"\b[Tt]he answer is\s*[:：]?\s*\(?([A-Ja-j])\)?")


class VideoFSAgent:
    """Investigate one materialized video workspace through file operations."""

    def __init__(
        self,
        workspace: str | Path,
        video_path: str | Path,
        client: OpenAICompatibleClient,
        config: AgentConfig | None = None,
        visual_client: OpenAICompatibleClient | None = None,
        no_subtitles: bool = False,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.video_path = Path(video_path).resolve()
        self.client = client
        self.visual_client = visual_client or client
        self.config = config or AgentConfig()
        self.no_subtitles = no_subtitles
        self.cache_dir = self.workspace / "_cache"
        if not self.workspace.is_dir():
            raise FileNotFoundError(f"workspace does not exist: {self.workspace}")
        if not self.video_path.is_file():
            raise FileNotFoundError(f"video does not exist: {self.video_path}")

    def run(self, question: str) -> dict[str, Any]:
        if not question.strip():
            raise ValueError("question must not be empty")
        self._reset_cache()
        started_at = datetime.now(timezone.utc)
        started_monotonic = time.monotonic()
        usage = UsageStats()
        tool_usage = {name: 0 for name in sorted(TOOL_NAMES)}
        system_prompt = build_system_prompt(self.no_subtitles)
        initial_context = build_first_user_message(
            self.workspace, question, no_subtitles=self.no_subtitles
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_context},
        ]
        steps: list[dict[str, Any]] = []
        answer = ""
        completed_iterations = 0

        for iteration in range(1, self.config.max_iterations + 1):
            completed_iterations = iteration
            self._compress_context(messages)
            is_last_iteration = iteration == self.config.max_iterations
            response = self._call_model(
                messages=messages,
                tools=None if is_last_iteration else TOOL_DEFINITIONS,
                tool_choice="none" if is_last_iteration else "auto",
                iteration=iteration,
                usage=usage,
                steps=steps,
            )
            if response is None:
                continue

            if response.tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.content or "",
                        "tool_calls": [
                            {
                                "id": item.id,
                                "type": "function",
                                "function": {
                                    "name": item.name,
                                    "arguments": item.arguments,
                                },
                            }
                            for item in response.tool_calls
                        ],
                    }
                )
                for tool_call in response.tool_calls:
                    arguments, parse_error = self._parse_tool_arguments(tool_call.arguments)
                    if parse_error:
                        result = ToolResult(content=parse_error, error="invalid_tool_arguments")
                    elif tool_call.name not in TOOL_NAMES:
                        result = ToolResult(
                            content=f"[ERROR] Unknown tool: {tool_call.name}",
                            error="unknown_tool",
                        )
                    else:
                        result = self._execute_tool(tool_call.name, arguments)
                        tool_usage[tool_call.name] += 1
                    usage.add_tool_result(result)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result.content,
                        }
                    )
                    steps.append(
                        {
                            "iteration": iteration,
                            "type": "tool_call",
                            "tool": tool_call.name,
                            "arguments": arguments,
                            "raw_arguments": tool_call.arguments,
                            "assistant_text": response.content or "",
                            "result": result.content,
                            "error": result.error,
                            "frames_viewed": result.frames_viewed,
                            "accessed_intervals": result.accessed_intervals,
                            "prompt_tokens": result.prompt_tokens,
                            "completion_tokens": result.completion_tokens,
                            "details": result.details,
                        }
                    )
                continue

            content = response.content or ""
            if _ANSWER_PATTERN.search(content):
                answer = content
                steps.append(
                    {
                        "iteration": iteration,
                        "type": "answer",
                        "content": content,
                    }
                )
                break

            messages.append({"role": "assistant", "content": content})
            if not content.strip():
                reminder = (
                    "Your previous response was empty. Use the evidence already gathered and give "
                    "your best answer in the form `The answer is X`."
                )
                retry_reason = "empty_response"
            else:
                reminder = (
                    "Your response did not contain a clear final answer. Continue investigating if "
                    "tools remain, or decide now and write `The answer is X`."
                )
                retry_reason = "missing_answer"
            messages.append({"role": "user", "content": reminder})
            steps.append(
                {
                    "iteration": iteration,
                    "type": "retry",
                    "reason": retry_reason,
                    "content": content,
                }
            )

        if not answer:
            answer = self._force_final_answer(messages, usage, steps)

        finished_at = datetime.now(timezone.utc)
        elapsed = time.monotonic() - started_monotonic
        return {
            "schema": "videofs-trace-v1",
            "question": question,
            "answer": answer,
            "iterations": completed_iterations,
            "online_inference_seconds": round(elapsed, 3),
            "started_at": started_at.isoformat(),
            "finished_at": finished_at.isoformat(),
            "tool_usage": tool_usage,
            "usage": usage.to_dict(),
            "initial_context": initial_context,
            "system_prompt": system_prompt,
            "steps": steps,
        }

    def _call_model(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str,
        iteration: int,
        usage: UsageStats,
        steps: list[dict[str, Any]],
    ) -> ModelResponse | None:
        max_tokens = (
            self.config.model_max_tokens
            if self.client.config.reasoning_model
            else self.config.non_reasoning_max_tokens
        )
        for attempt in range(1, 4):
            request_id = self._request_id(iteration)
            attempt_start = time.monotonic()
            try:
                response = self.client.chat(
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    reasoning_effort=self.client.config.reasoning_effort,
                    request_id=request_id,
                )
            except ApiRequestError as exc:
                usage.failed_model_calls += 1
                steps.append(
                    {
                        "iteration": iteration,
                        "type": "model_attempt",
                        "attempt": attempt,
                        "request_id": request_id,
                        "success": False,
                        "elapsed_seconds": round(time.monotonic() - attempt_start, 3),
                        "error": str(exc),
                        "http_attempts": [item.to_dict() for item in exc.attempts],
                    }
                )
                if attempt < 3:
                    time.sleep(2 ** (attempt - 1))
                continue
            except Exception as exc:
                usage.failed_model_calls += 1
                steps.append(
                    {
                        "iteration": iteration,
                        "type": "model_attempt",
                        "attempt": attempt,
                        "request_id": request_id,
                        "success": False,
                        "elapsed_seconds": round(time.monotonic() - attempt_start, 3),
                        "error": repr(exc),
                    }
                )
                if attempt < 3:
                    time.sleep(2 ** (attempt - 1))
                continue

            usage.add_response(response)
            steps.append(
                {
                    "iteration": iteration,
                    "type": "model_attempt",
                    "attempt": attempt,
                    "request_id": request_id,
                    "success": True,
                    "elapsed_seconds": round(time.monotonic() - attempt_start, 3),
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "finish_reason": response.finish_reason,
                    "content": response.content,
                    "tool_calls": [
                        {"id": item.id, "name": item.name, "arguments": item.arguments}
                        for item in response.tool_calls
                    ],
                    "http_attempts": response.raw.get("_videofs_request_attempts", []),
                }
            )
            return response
        logger.error("Model call failed after three agent-level attempts")
        return None

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            if name == "grep":
                content = grep_search(
                    keyword=str(arguments.get("keyword") or arguments.get("pattern") or ""),
                    workspace=self.workspace,
                    path=str(arguments.get("path") or "."),
                    offset=int(arguments.get("offset") or 0),
                    no_subtitles=self.no_subtitles,
                )
                return ToolResult(content=content)
            if name == "read_file":
                content = read_file(
                    workspace=self.workspace,
                    file_path=str(arguments.get("path") or ""),
                    start_line=int(arguments.get("start_line") or 1),
                    end_line=int(arguments.get("end_line") or -1),
                    no_subtitles=self.no_subtitles,
                )
                return ToolResult(content=content)
            if name == "read_files":
                content = read_files(
                    self.workspace, arguments.get("paths") or [],
                    no_subtitles=self.no_subtitles,
                )
                return ToolResult(content=content)
            if name == "write_note":
                content = write_note(
                    self.workspace,
                    str(arguments.get("content") or ""),
                    str(arguments.get("mode") or "append"),
                )
                return ToolResult(content=content)
            if name == "browse_frames":
                return browse_frames(
                    video_path=self.video_path,
                    start_time=parse_time(arguments.get("start_time", 0)),
                    end_time=parse_time(arguments.get("end_time", 0)),
                    query=str(arguments.get("query") or ""),
                    client=self.visual_client,
                    num_frames=self.config.visual_browse_frames,
                )
            if name == "inspect_frames":
                return inspect_frames(
                    video_path=self.video_path,
                    timestamp=parse_time(arguments.get("timestamp", 0)),
                    query=str(arguments.get("query") or ""),
                    client=self.visual_client,
                    num_frames=self.config.visual_inspect_frames,
                    window_seconds=self.config.visual_inspect_window_seconds,
                )
        except Exception as exc:
            return ToolResult(content=f"[ERROR] {exc}", error=repr(exc))
        return ToolResult(content=f"[ERROR] Unknown tool: {name}", error="unknown_tool")

    def _force_final_answer(
        self,
        messages: list[dict[str, Any]],
        usage: UsageStats,
        steps: list[dict[str, Any]],
    ) -> str:
        messages.append(
            {
                "role": "user",
                "content": (
                    "No more tool calls are available. Based on all gathered evidence, select the "
                    "best option and end with `The answer is X`."
                ),
            }
        )
        response = self._call_model(
            messages=messages,
            tools=None,
            tool_choice="none",
            iteration=self.config.max_iterations + 1,
            usage=usage,
            steps=steps,
        )
        content = response.content if response else ""
        steps.append(
            {
                "iteration": self.config.max_iterations + 1,
                "type": "answer" if content else "error",
                "content": content,
            }
        )
        return content

    def _compress_context(self, messages: list[dict[str, Any]]) -> None:
        if self._estimate_tokens(messages) <= self.config.context_token_budget:
            return
        tool_indices = [index for index, item in enumerate(messages) if item.get("role") == "tool"]
        old_indices = tool_indices[: -self.config.keep_recent_tool_results]
        for index in old_indices:
            content = messages[index].get("content")
            if not isinstance(content, str) or len(content) <= 600:
                continue
            tool_name = self._tool_name_for_message(messages, index)
            if tool_name == "write_note":
                continue
            cache_path = self.cache_dir / f"tool_message_{index}.txt"
            cache_path.write_text(content, encoding="utf-8")
            summary = self._summarize_tool_result(content, tool_name)
            messages[index]["content"] = (
                f"<system_reminder>Full result cached at _cache/{cache_path.name}.\n"
                f"Summary:\n{summary}\n"
                f"Use read_file on _cache/{cache_path.name} to recover it.</system_reminder>"
            )
        assistant_indices = [
            index
            for index, item in enumerate(messages)
            if item.get("role") == "assistant"
            and isinstance(item.get("content"), str)
            and len(item["content"]) > 300
        ]
        for index in assistant_indices[: -self.config.keep_recent_tool_results]:
            lines = messages[index]["content"].strip().splitlines()
            messages[index]["content"] = "\n".join(lines[:2]) + "\n[...truncated]"

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, str):
                total += len(content) // 4
            elif isinstance(content, list):
                for part in content:
                    total += len(str(part.get("text") or "")) // 4
                    if part.get("image_url"):
                        total += 1_000
        return total

    @staticmethod
    def _summarize_tool_result(content: str, tool_name: str) -> str:
        lines = content.strip().splitlines()
        if tool_name == "grep":
            headers = [line for line in lines if line.startswith("=== ")]
            matches = [line for line in lines if line.lstrip().startswith(">")]
            output = [f"Matched {len(headers)} file(s)."]
            output.extend(matches[:8])
            return "\n".join(output)
        if len(lines) <= 12:
            return content
        return "\n".join(lines[:8] + [f"... ({len(lines) - 12} lines omitted)"] + lines[-4:])

    @staticmethod
    def _tool_name_for_message(messages: list[dict[str, Any]], index: int) -> str:
        tool_call_id = messages[index].get("tool_call_id")
        for earlier in reversed(messages[:index]):
            if earlier.get("role") != "assistant":
                continue
            for tool_call in earlier.get("tool_calls") or []:
                if tool_call.get("id") == tool_call_id:
                    return (tool_call.get("function") or {}).get("name") or ""
        return ""

    @staticmethod
    def _parse_tool_arguments(raw_arguments: str) -> tuple[dict[str, Any], str | None]:
        try:
            parsed = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as exc:
            return {}, f"[ERROR] Invalid JSON tool arguments: {exc}"
        if not isinstance(parsed, dict):
            return {}, "[ERROR] Tool arguments must be a JSON object"
        return parsed, None

    def _reset_cache(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        for item in self.cache_dir.iterdir():
            if item.is_file():
                item.unlink()

    @staticmethod
    def _request_id(iteration: int) -> str:
        return f"videofs-{iteration}-{uuid.uuid4().hex[:12]}"
