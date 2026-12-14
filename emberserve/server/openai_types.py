"""Pydantic models for the OpenAI-compatible API surface.

Only the subset emberserve serves is modelled. Unsupported OpenAI fields are rejected by
validators with the same message shape the routes use for 400s; extension fields (`top_k`,
`repetition_penalty`, `ignore_eos`) are plain additions.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from emberserve.sched.request import SamplingParams


# ---- tool-calling types --------------------------------------------------------------
class FunctionCall(BaseModel):
    name: str
    arguments: str

    @field_validator("arguments", mode="before")
    @classmethod
    def _coerce_arguments(cls, v: Any) -> Any:
        if v is None:
            return "{}"
        if isinstance(v, (dict, list)):
            return json.dumps(v)
        return v


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall


class FunctionCallDelta(BaseModel):
    name: str | None = None
    arguments: str | None = None


class ToolCallChunk(BaseModel):
    index: int = 0
    id: str | None = None
    type: Literal["function"] | None = None
    function: FunctionCallDelta | None = None


# ---- requests ------------------------------------------------------------------------
class SamplingFields(BaseModel):
    """Sampling knobs shared by completions and chat completions."""

    model: str
    max_tokens: int = Field(default=16, ge=1)
    temperature: float = Field(default=1.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    top_k: int = Field(default=-1)
    n: int = 1
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = None
    repetition_penalty: float = Field(default=1.0, gt=0.0)
    ignore_eos: bool = False
    steering_profile: str | None = None
    steer_start_pos: int = Field(default=0, ge=0)
    prompt_cache_key: str | None = None
    user: str | None = None

    @field_validator("prompt_cache_key")
    @classmethod
    def _clean_prompt_cache_key(cls, v: str | None) -> str | None:
        if v is not None and ("\r" in v or "\n" in v):
            raise ValueError("prompt_cache_key must not contain CR or LF characters")
        return v

    @field_validator("top_k")
    @classmethod
    def _top_k_disabled_or_positive(cls, v: int) -> int:
        if v != -1 and v < 1:
            raise ValueError("top_k must be -1 (disabled) or >= 1")
        return v

    @field_validator("n")
    @classmethod
    def _single_choice(cls, v: int) -> int:
        if v != 1:
            raise ValueError("n > 1 is not supported")
        return v

    @property
    def stop_list(self) -> list[str]:
        if self.stop is None:
            return []
        return [self.stop] if isinstance(self.stop, str) else list(self.stop)


class CompletionRequest(SamplingFields):
    prompt: str | list[str] | list[int]
    echo: bool = False

    @field_validator("echo")
    @classmethod
    def _echo_unsupported(cls, v: bool) -> bool:
        if v:
            raise ValueError("echo=true is not supported")
        return v


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None

    def normalized_text(self) -> str:
        """Flatten `content` (`str`, array of text parts, or `None`) into a plain `str`.

        Unsupported non-text media parts (such as `image_url` or `input_audio`) raise
        `ValueError` so text-only models fail cleanly with 400 rather than dropping input.
        """
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for part in self.content:
            if not isinstance(part, dict):
                raise ValueError("content block must be an object")
            ptype = part.get("type")
            if ptype in ("text", "input_text"):
                txt = part.get("text")
                if not isinstance(txt, str):
                    raise ValueError(f"{ptype!r} content block requires a string 'text' field")
                parts.append(txt)
            else:
                raise ValueError(
                    f"unsupported content block type {ptype!r}; only text content blocks are supported"
                )
        return "".join(parts)

    def to_template_dict(self) -> dict[str, Any]:
        """Convert into a clean dict for HF `apply_chat_template` / `StubTokenizer`."""
        role = "system" if self.role == "developer" else self.role
        out: dict[str, Any] = {"role": role, "content": self.normalized_text()}
        if self.name is not None:
            out["name"] = self.name
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            rendered_calls: list[dict[str, Any]] = []
            for tc in self.tool_calls:
                args_val: Any = tc.function.arguments
                try:
                    parsed = json.loads(tc.function.arguments)
                    if isinstance(parsed, dict):
                        args_val = parsed
                except (ValueError, TypeError):
                    pass
                rendered_calls.append(
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {"name": tc.function.name, "arguments": args_val},
                    }
                )
            out["tool_calls"] = rendered_calls
        return out


class ChatCompletionRequest(SamplingFields):
    messages: list[ChatMessage] = Field(min_length=1)
    steer_start_message_idx: int | None = Field(default=None, ge=0)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None


def to_sampling_params(req: SamplingFields) -> SamplingParams:
    return SamplingParams(max_tokens=req.max_tokens, temperature=req.temperature,
                          top_k=req.top_k, top_p=req.top_p,
                          repetition_penalty=req.repetition_penalty, stop=req.stop_list,
                          ignore_eos=req.ignore_eos, seed=req.seed)


# ---- responses ----------------------------------------------------------------------
class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @classmethod
    def of(cls, prompt_tokens: int, completion_tokens: int) -> "Usage":
        return cls(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                   total_tokens=prompt_tokens + completion_tokens)


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: str | None = None


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: Usage | None = None


class ChatCompletionMessage(BaseModel):
    role: Literal["assistant"] = "assistant"
    content: str | None = ""
    tool_calls: list[ToolCall] | None = None


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: ChatCompletionMessage
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage | None = None


class ChatDelta(BaseModel):
    role: Literal["assistant"] | None = None
    content: str | None = None
    tool_calls: list[ToolCallChunk] | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int = 0
    delta: ChatDelta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: Usage | None = None


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "emberserve"


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


class ErrorDetail(BaseModel):
    message: str
    type: str
    code: int | str | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail

    @classmethod
    def of(cls, message: str, type_: str, code: int | str | None) -> "ErrorResponse":
        return cls(error=ErrorDetail(message=message, type=type_, code=code))


# ---- helpers --------------------------------------------------------------------------
def new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex


def new_tool_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:12]


def now() -> int:
    return int(time.time())


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_UNCLOSED_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*\})\s*$", re.DOTALL)
_RAW_JSON_ALLOWED_KEYS = frozenset({"name", "arguments", "parameters", "id", "type"})


def _normalize_arguments(raw_args: Any) -> str:
    if raw_args is None:
        return "{}"
    if isinstance(raw_args, (dict, list)):
        return json.dumps(raw_args)
    return str(raw_args)


def _obj_to_tool_call(obj: Any) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    if obj.get("type") == "function" and isinstance(obj.get("function"), dict):
        fn = obj["function"]
    else:
        fn = obj
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    if "arguments" in fn:
        raw_args = fn["arguments"]
    elif "parameters" in fn:
        raw_args = fn["parameters"]
    else:
        raw_args = {}
    return ToolCall(
        id=new_tool_call_id(),
        type="function",
        function=FunctionCall(name=name, arguments=_normalize_arguments(raw_args)),
    )


def _decode_tool_call_sequence(payload: str) -> tuple[list[ToolCall], str]:
    """Decode one or more JSON tool-call objects separated by whitespace or `;`."""
    decoder = json.JSONDecoder()
    calls: list[ToolCall] = []
    pos = 0
    n = len(payload)
    while pos < n:
        while pos < n and (payload[pos].isspace() or payload[pos] == ";"):
            pos += 1
        if pos >= n:
            break
        try:
            obj, end = decoder.raw_decode(payload, pos)
        except json.JSONDecodeError:
            return [], payload[pos:]
        tc = _obj_to_tool_call(obj)
        if tc is None:
            return [], payload[pos:]
        calls.append(tc)
        pos = end
    return calls, ""


def parse_tool_calls_from_text(
    text: str, *, allow_raw_json: bool = False
) -> tuple[str | None, list[ToolCall]]:
    """Extract OpenAI `ToolCall`s from Qwen/Hermes `<tool_call>`, Llama-3 `<|python_tag|>`,
    or raw JSON tool-call outputs.

    Returns `(remaining_content, tool_calls)`. When `tool_calls` is non-empty, matched
    tool-call tags are stripped and an empty remainder becomes `None` per the OpenAI spec.
    """
    calls: list[ToolCall] = []
    spans_to_strip: list[tuple[int, int]] = []

    for match in _TOOL_CALL_BLOCK_RE.finditer(text):
        parsed_calls, rest = _decode_tool_call_sequence(match.group(1))
        if parsed_calls and not rest.strip():
            calls.extend(parsed_calls)
            spans_to_strip.append(match.span())

    if spans_to_strip:
        pieces: list[str] = []
        cursor = 0
        for start, end in spans_to_strip:
            pieces.append(text[cursor:start])
            cursor = end
        pieces.append(text[cursor:])
        remaining = "".join(pieces)
    else:
        remaining = text

    unclosed = _UNCLOSED_TOOL_CALL_RE.search(remaining)
    if unclosed is not None:
        parsed_calls, rest = _decode_tool_call_sequence(unclosed.group(1))
        if parsed_calls and not rest.strip():
            calls.extend(parsed_calls)
            remaining = remaining[: unclosed.start()]

    py_idx = remaining.find("<|python_tag|>")
    if py_idx != -1:
        tail = remaining[py_idx + len("<|python_tag|>") :]
        for stop_tok in ("<|eom_id|>", "<|eot_id|>"):
            if tail.rstrip().endswith(stop_tok):
                tail = tail.rstrip()[: -len(stop_tok)]
        parsed_calls, rest = _decode_tool_call_sequence(tail)
        if parsed_calls and not rest.strip():
            calls.extend(parsed_calls)
            remaining = remaining[:py_idx]

    if not calls and allow_raw_json:
        stripped = remaining.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj, end = json.JSONDecoder().raw_decode(stripped)
            except json.JSONDecodeError:
                obj, end = None, 0
            if isinstance(obj, dict) and not stripped[end:].strip():
                is_wrapped = obj.get("type") == "function" and isinstance(obj.get("function"), dict)
                is_direct = (
                    "name" in obj
                    and ("arguments" in obj or "parameters" in obj)
                    and set(obj.keys()) <= _RAW_JSON_ALLOWED_KEYS
                )
                if is_wrapped or is_direct:
                    tc = _obj_to_tool_call(obj)
                    if tc is not None:
                        return None, [tc]

    if not calls:
        return text, []

    rem = remaining.strip()
    return (rem or None), calls
