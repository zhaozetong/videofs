"""Explicit OpenAI-compatible model client used by the release pipeline."""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .config import ApiConfig
from .types import ModelResponse, ToolCall


@dataclass
class RequestAttempt:
    attempt: int
    status_code: int | None
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "status_code": self.status_code,
            "error": self.error,
        }


class ApiRequestError(RuntimeError):
    """Raised after an API request exhausts its configured retry budget."""

    def __init__(self, message: str, attempts: list[RequestAttempt]):
        super().__init__(message)
        self.attempts = attempts


class OpenAICompatibleClient:
    """Client for Chat Completions or Responses with explicit protocol choice."""

    def __init__(self, config: ApiConfig, session: requests.Session | None = None):
        self.config = config
        self.model = config.model
        self.base_url = config.base_url.rstrip("/")
        self._session = session or requests.Session()

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = "auto",
        max_tokens: int = 8192,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        request_id: str | None = None,
    ) -> ModelResponse:
        if self.config.protocol == "responses":
            return self._responses(
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
                request_id=request_id,
            )
        return self._chat_completions(
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            max_tokens=max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            request_id=request_id,
        )

    def describe_images(
        self,
        prompt: str,
        image_base64_list: list[str],
        max_tokens: int = 2048,
        reasoning_effort: str = "low",
        temperature: float = 0.0,
        max_empty_attempts: int = 5,
    ) -> ModelResponse:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_base64 in image_base64_list:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
                }
            )
        messages = [{"role": "user", "content": content}]
        completion_budget = max_tokens + 4096 if self.config.reasoning_model else max_tokens
        aggregate_prompt = 0
        aggregate_completion = 0
        empty_attempts: list[dict[str, Any]] = []
        for attempt in range(1, max_empty_attempts + 1):
            response = self.chat(
                messages=messages,
                max_tokens=completion_budget,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
            aggregate_prompt += response.prompt_tokens
            aggregate_completion += response.completion_tokens
            if response.content.strip():
                response.prompt_tokens = aggregate_prompt
                response.completion_tokens = aggregate_completion
                if empty_attempts:
                    response.raw.setdefault("_videofs_empty_attempts", empty_attempts)
                return response
            empty_attempts.append(
                {
                    "attempt": attempt,
                    "finish_reason": response.finish_reason,
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                }
            )
            if attempt < max_empty_attempts:
                time.sleep(5 * attempt)
        return ModelResponse(
            content="",
            prompt_tokens=aggregate_prompt,
            completion_tokens=aggregate_completion,
            finish_reason="empty_after_retries",
            raw={"_videofs_empty_attempts": empty_attempts},
        )

    def describe_image_paths(
        self,
        prompt: str,
        image_paths: list[str | Path],
        max_tokens: int = 2048,
    ) -> ModelResponse:
        encoded = []
        for image_path in image_paths:
            encoded.append(base64.b64encode(Path(image_path).read_bytes()).decode("ascii"))
        return self.describe_images(prompt, encoded, max_tokens=max_tokens)

    def _headers(self, request_id: str | None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        if request_id:
            headers["X-Request-ID"] = request_id
        return headers

    def _post(
        self, url: str, payload: dict[str, Any], request_id: str | None
    ) -> tuple[dict[str, Any], list[RequestAttempt]]:
        attempts: list[RequestAttempt] = []
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = self._session.post(
                    url,
                    headers=self._headers(request_id),
                    json=payload,
                    timeout=self.config.timeout_seconds,
                )
            except requests.RequestException as exc:
                attempts.append(RequestAttempt(attempt, None, str(exc)))
                if attempt == self.config.max_retries:
                    raise ApiRequestError(str(exc), attempts) from exc
                time.sleep(2 ** (attempt - 1))
                continue

            if response.status_code == 200:
                attempts.append(RequestAttempt(attempt, 200, None))
                try:
                    data = response.json()
                except json.JSONDecodeError as exc:
                    raise ApiRequestError("API returned invalid JSON", attempts) from exc
                data.setdefault(
                    "_videofs_request_attempts", [item.to_dict() for item in attempts]
                )
                return data, attempts

            error_text = response.text[:1000]
            attempts.append(RequestAttempt(attempt, response.status_code, error_text))
            retryable = response.status_code in {408, 409, 429, 500, 502, 503, 504}
            if not retryable or attempt == self.config.max_retries:
                raise ApiRequestError(
                    f"HTTP {response.status_code}: {error_text}", attempts
                )
            retry_after = response.headers.get("Retry-After")
            wait_seconds = float(retry_after) if retry_after else min(10 * 2 ** (attempt - 1), 60)
            time.sleep(wait_seconds)

        raise ApiRequestError("request failed", attempts)

    def _chat_completions(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
        max_tokens: int,
        temperature: float,
        reasoning_effort: str | None,
        request_id: str | None,
    ) -> ModelResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools
            if tool_choice:
                payload["tool_choice"] = tool_choice
        if self.config.reasoning_model:
            payload["max_completion_tokens"] = max_tokens
            payload["reasoning_effort"] = reasoning_effort or self.config.reasoning_effort
        else:
            payload["max_tokens"] = max_tokens
            payload["temperature"] = temperature
        data, _ = self._post(f"{self.base_url}/chat/completions", payload, request_id)
        return self._parse_chat_completions(data)

    def _responses(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None,
        max_tokens: int,
        reasoning_effort: str | None,
        request_id: str | None,
    ) -> ModelResponse:
        instructions, input_items = self._convert_messages_for_responses(messages)
        payload: dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "max_output_tokens": max_tokens,
        }
        if self.config.reasoning_model:
            payload["reasoning"] = {
                "effort": reasoning_effort or self.config.reasoning_effort
            }
        if instructions:
            payload["instructions"] = instructions
        if tools:
            payload["tools"] = self._convert_tools_for_responses(tools)
            if tool_choice:
                payload["tool_choice"] = tool_choice
        data, _ = self._post(f"{self.base_url}/responses", payload, request_id)
        return self._parse_responses(data)

    @staticmethod
    def _parse_chat_completions(data: dict[str, Any]) -> ModelResponse:
        output = ModelResponse(raw=data)
        choices = data.get("choices") or []
        if choices:
            message = choices[0].get("message") or {}
            output.content = message.get("content") or ""
            output.finish_reason = choices[0].get("finish_reason")
            for item in message.get("tool_calls") or []:
                function = item.get("function") or {}
                output.tool_calls.append(
                    ToolCall(
                        id=item.get("id") or "",
                        name=function.get("name") or "",
                        arguments=function.get("arguments") or "{}",
                    )
                )
        usage = data.get("usage") or {}
        output.prompt_tokens = int(usage.get("prompt_tokens") or 0)
        output.completion_tokens = int(usage.get("completion_tokens") or 0)
        return output

    @staticmethod
    def _parse_responses(data: dict[str, Any]) -> ModelResponse:
        output = ModelResponse(raw=data, finish_reason=data.get("status"))
        text_parts: list[str] = []
        if isinstance(data.get("output_text"), str) and data["output_text"]:
            text_parts.append(data["output_text"])
        for item in data.get("output") or []:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "function_call":
                output.tool_calls.append(
                    ToolCall(
                        id=item.get("call_id") or item.get("id") or "",
                        name=item.get("name") or "",
                        arguments=item.get("arguments") or "{}",
                    )
                )
            elif item.get("type") == "message":
                for content in item.get("content") or []:
                    text = content.get("text") or content.get("output_text")
                    if text and text not in text_parts:
                        text_parts.append(text)
        output.content = "\n".join(text_parts)
        usage = data.get("usage") or {}
        output.prompt_tokens = int(usage.get("input_tokens") or 0)
        output.completion_tokens = int(usage.get("output_tokens") or 0)
        return output

    @staticmethod
    def _convert_tools_for_responses(
        tools: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        output = []
        for item in tools:
            function = item.get("function") or {}
            output.append(
                {
                    "type": "function",
                    "name": function.get("name"),
                    "description": function.get("description", ""),
                    "parameters": function.get("parameters", {}),
                }
            )
        return output

    @classmethod
    def _convert_messages_for_responses(
        cls, messages: list[dict[str, Any]]
    ) -> tuple[str | None, list[dict[str, Any]]]:
        instructions: list[str] = []
        output: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                flattened = cls._flatten_text(content)
                if flattened:
                    instructions.append(flattened)
                continue
            if role == "assistant":
                text = cls._flatten_text(content)
                if text:
                    output.append(
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": text}],
                        }
                    )
                for tool_call in message.get("tool_calls") or []:
                    function = tool_call.get("function") or {}
                    output.append(
                        {
                            "type": "function_call",
                            "call_id": tool_call.get("id") or "",
                            "name": function.get("name") or "",
                            "arguments": function.get("arguments") or "{}",
                        }
                    )
                continue
            if role == "tool":
                output.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.get("tool_call_id") or "",
                        "output": cls._flatten_text(content),
                    }
                )
                continue
            if isinstance(content, list):
                converted = []
                for part in content:
                    if part.get("type") in {"text", "input_text"}:
                        converted.append({"type": "input_text", "text": part.get("text", "")})
                    elif part.get("type") in {"image_url", "input_image"}:
                        image_url = part.get("image_url", "")
                        if isinstance(image_url, dict):
                            image_url = image_url.get("url", "")
                        converted.append({"type": "input_image", "image_url": image_url})
                output.append({"type": "message", "role": role or "user", "content": converted})
            else:
                output.append(
                    {
                        "type": "message",
                        "role": role or "user",
                        "content": content or "",
                    }
                )
        return ("\n\n".join(instructions) if instructions else None), output

    @staticmethod
    def _flatten_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                str(part.get("text") or part.get("output_text") or "")
                for part in content
                if isinstance(part, dict)
            ).strip()
        return str(content)
