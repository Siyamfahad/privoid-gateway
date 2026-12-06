"""OpenAI-compatible request, response, streaming SSE, model list, and error schemas."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MessageRole = Literal["system", "developer", "user", "assistant", "tool", "function"]


class ContentPart(BaseModel):
    """Multimodal message content block (text, image_url, etc.)."""

    model_config = ConfigDict(extra="allow")

    type: str
    text: str | None = None


class FunctionCallPayload(BaseModel):
    """Function name and JSON arguments inside a tool call."""

    model_config = ConfigDict(extra="allow")

    name: str | None = None
    arguments: str | None = None


class ToolCallPayload(BaseModel):
    """Tool call emitted by or supplied back to an OpenAI-compatible model."""

    model_config = ConfigDict(extra="allow")

    id: str | None = None
    index: int | None = None
    type: str = "function"
    function: FunctionCallPayload | None = None


class ChatMessage(BaseModel):
    """Single message turn in a chat completion conversation."""

    model_config = ConfigDict(extra="allow")

    role: MessageRole
    content: str | list[ContentPart] | None = None
    name: str | None = None
    tool_calls: list[ToolCallPayload] | None = None
    tool_call_id: str | None = None

    def extract_text(self) -> str:
        """Extract plain text from string or multimodal content parts."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts = [part.text for part in self.content if part.type == "text" and part.text]
        return "\n".join(parts)

    def with_replaced_text(self, transform_fn: Any) -> ChatMessage:
        """Return a shallow copy with text content transformed by `transform_fn(str) -> str`."""
        if self.content is None:
            return self.model_copy(deep=True)
        if isinstance(self.content, str):
            return self.model_copy(update={"content": transform_fn(self.content)})
        updated_parts: list[ContentPart] = []
        for part in self.content:
            if part.type == "text" and part.text is not None:
                updated_parts.append(part.model_copy(update={"text": transform_fn(part.text)}))
            else:
                updated_parts.append(part.model_copy(deep=True))
        return self.model_copy(update={"content": updated_parts})


class StreamOptions(BaseModel):
    """Options controlling SSE streaming responses."""

    model_config = ConfigDict(extra="allow")

    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    """Standard OpenAI POST /v1/chat/completions request payload."""

    model_config = ConfigDict(extra="allow")

    model: str = "privoid-auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    n: int | None = Field(default=1, ge=1, le=16)
    stream: bool = False
    stream_options: StreamOptions | None = None
    stop: str | list[str] | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    frequency_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    logit_bias: dict[str, float] | None = None
    user: str | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None


class UsageInfo(BaseModel):
    """Token usage statistics for a chat completion."""

    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    """Non-streaming completion choice."""

    model_config = ConfigDict(extra="allow")

    index: int = 0
    message: ChatMessage
    finish_reason: str | None = "stop"
    logprobs: dict[str, Any] | None = None


class ChatCompletionResponse(BaseModel):
    """Standard OpenAI chat.completion JSON response."""

    model_config = ConfigDict(extra="allow")

    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)
    system_fingerprint: str | None = None


class DeltaMessage(BaseModel):
    """Incremental delta inside an SSE chat.completion.chunk."""

    model_config = ConfigDict(extra="allow")

    role: MessageRole | None = None
    content: str | None = None
    tool_calls: list[ToolCallPayload] | None = None


class StreamChoice(BaseModel):
    """Single choice inside a streaming SSE chunk."""

    model_config = ConfigDict(extra="allow")

    index: int = 0
    delta: DeltaMessage
    finish_reason: str | None = None
    logprobs: dict[str, Any] | None = None


class ChatCompletionStreamChunk(BaseModel):
    """Standard OpenAI chat.completion.chunk SSE payload."""

    model_config = ConfigDict(extra="allow")

    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[StreamChoice]
    usage: UsageInfo | None = None


class ModelCard(BaseModel):
    """Single entry in GET /v1/models."""

    id: str
    object: Literal["model"] = "model"
    created: int = 1735689600
    owned_by: str = "privoid-ai"


class ModelListResponse(BaseModel):
    """Response envelope for GET /v1/models."""

    object: Literal["list"] = "list"
    data: list[ModelCard]


class OpenAIErrorDetail(BaseModel):
    """Inner OpenAI-compatible error structure."""

    message: str
    type: str
    param: str | None = None
    code: str | None = None


class OpenAIErrorResponse(BaseModel):
    """Top-level OpenAI error envelope."""

    error: OpenAIErrorDetail
