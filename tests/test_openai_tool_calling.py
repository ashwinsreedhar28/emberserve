"""Tests for OpenAI tool-calling, array content normalization, `role="developer"` / `"tool"`,
`prompt_cache_key` sticky-routing headers, HF template fallbacks, and `steer_start_message_idx`
prefix-LCP alignment with tools."""

from __future__ import annotations

import json
import re
import socket
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import jinja2
import numpy as np
import openai
import pytest
import torch
import uvicorn

from emberserve.config import EngineConfig, ModelConfig
from emberserve.engine import LLMEngine
from emberserve.model.qwen2 import Qwen2ForCausalLM, reset_parameters_deterministic
from emberserve.server.app import create_app
from emberserve.server.async_engine import AsyncLLMEngine
from emberserve.server.openai_types import (
    ChatMessage,
    FunctionCall,
    ToolCall,
    parse_tool_calls_from_text,
)
from emberserve.steering import LayerSteering, save_steering_profiles_safetensors
from emberserve.tokenizer import Tokenizer
from tests.stub_tokenizer import EOS, StubTokenizer, install
from tests.test_engine import make_engine

MODEL = "tiny"

WEATHER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Look up current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def sse_events(body: str) -> list[str]:
    out: list[str] = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        data = [ln[5:].strip() for ln in block.split("\n") if ln.startswith("data:")]
        if data:
            out.append("\n".join(data))
    return out


class ScriptedController:
    """Scripts exact byte-token emissions on a real `LLMEngine` by biasing the tiny model's
    last-position logits one byte per decode step, exercising the full scheduler, KV cache,
    `IncrementalDetokenizer`, `AsyncLLMEngine`, and HTTP/SSE stack without mocking `generate`."""

    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self._orig_compute_logits = engine.model.compute_logits
        self._queue: list[bytes] = []
        self._active: list[int] | None = None
        self._cursor = 0

        def wrapped_compute_logits(hidden: torch.Tensor, meta: Any) -> torch.Tensor:
            logits = self._orig_compute_logits(hidden, meta)
            if self._active is None and self._queue:
                self._active = list(self._queue.pop(0)) + [EOS]
                self._cursor = 0
            if self._active is not None:
                tok_id = self._active[min(self._cursor, len(self._active) - 1)]
                logits = logits.clone()
                logits[-1].fill_(-100.0)
                logits[-1, tok_id] = 100.0
                self._cursor += 1
                if self._cursor >= len(self._active):
                    self._active = None
            return logits

        engine.model.compute_logits = wrapped_compute_logits  # type: ignore[method-assign]

    def enqueue(self, text: str) -> None:
        self._active = None
        self._cursor = 0
        self._queue.append(text.encode("utf-8"))


@pytest.fixture
async def scripted_served() -> AsyncIterator[tuple[httpx.AsyncClient, AsyncLLMEngine, ScriptedController]]:
    eng = install(make_engine(max_model_len=1024, num_blocks=512))
    ctrl = ScriptedController(eng)
    aeng = AsyncLLMEngine(eng)
    app = create_app(aeng, MODEL, manage_lifespan=False)
    aeng.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client, aeng, ctrl
    finally:
        aeng.stop()


# ---- 1. Pydantic models & tool-call text parser ---------------------------------------
def test_chat_message_normalization_and_template_dict() -> None:
    # Array text blocks (including Cline/OpenHands `cache_control` and OpenAI `input_text`).
    msg = ChatMessage(
        role="developer",
        content=[
            {"type": "text", "text": "Rule 1.\n", "cache_control": {"type": "ephemeral"}},
            {"type": "input_text", "text": "Rule 2."},
        ],
    )
    assert msg.normalized_text() == "Rule 1.\nRule 2."
    assert msg.to_template_dict() == {"role": "system", "content": "Rule 1.\nRule 2."}

    # None content + dict arguments coerced to JSON string on FunctionCall, dict in template dict.
    asst = ChatMessage(
        role="assistant",
        content=None,
        tool_calls=[
            ToolCall(
                id="call_abc123def456",
                function=FunctionCall(name="get_weather", arguments={"city": "NYC"}),  # type: ignore[arg-type]
            )
        ],
    )
    assert asst.normalized_text() == ""
    assert asst.tool_calls is not None
    assert asst.tool_calls[0].function.arguments == '{"city": "NYC"}'
    tpl_asst = asst.to_template_dict()
    assert tpl_asst == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_abc123def456",
                "type": "function",
                "function": {"name": "get_weather", "arguments": {"city": "NYC"}},
            }
        ],
    }

    tool_msg = ChatMessage(role="tool", tool_call_id="call_abc123def456", name="get_weather", content='{"temp": 72}')
    assert tool_msg.to_template_dict() == {
        "role": "tool",
        "content": '{"temp": 72}',
        "name": "get_weather",
        "tool_call_id": "call_abc123def456",
    }

    bad = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "describe this"},
            {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
        ],
    )
    with pytest.raises(ValueError, match="unsupported content block type 'image_url'"):
        bad.normalized_text()


def test_parse_tool_calls_formats() -> None:
    # 1. Single Qwen2.5/Qwen3 `<tool_call>` block -> remaining content is None.
    rem, calls = parse_tool_calls_from_text(
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Boston", "opts": {"u": "F"}}}\n</tool_call>'
    )
    assert rem is None and len(calls) == 1
    assert re.fullmatch(r"call_[0-9a-f]{12}", calls[0].id)
    assert calls[0].type == "function"
    assert calls[0].function.name == "get_weather"
    assert json.loads(calls[0].function.arguments) == {"city": "Boston", "opts": {"u": "F"}}

    # 2. Preamble text + multiple parallel `<tool_call>` blocks.
    rem2, calls2 = parse_tool_calls_from_text(
        "Checking both cities now.\n"
        '<tool_call>{"name": "get_weather", "arguments": {"city": "NYC"}}</tool_call>\n'
        '<tool_call>{"name": "get_weather", "arguments": {"city": "SFO"}}</tool_call>'
    )
    assert rem2 == "Checking both cities now."
    assert [json.loads(c.function.arguments)["city"] for c in calls2] == ["NYC", "SFO"]

    # 3. Llama-3 `<|python_tag|>` format with `parameters` + `<|eom_id|>`.
    rem3, calls3 = parse_tool_calls_from_text(
        '<|python_tag|>{"name": "query_db", "parameters": {"sql": "SELECT 1"}}<|eom_id|>'
    )
    assert rem3 is None and len(calls3) == 1
    assert calls3[0].function.name == "query_db"
    assert json.loads(calls3[0].function.arguments) == {"sql": "SELECT 1"}

    # 4. `allow_raw_json=True` parses tool JSON objects without hijacking arbitrary user JSON.
    rem4, calls4 = parse_tool_calls_from_text(
        '{"name": "ping", "arguments": {"host": "localhost"}}', allow_raw_json=True
    )
    assert rem4 is None and len(calls4) == 1 and calls4[0].function.name == "ping"

    rem5, calls5 = parse_tool_calls_from_text(
        '{"type": "function", "function": {"name": "ping", "arguments": {}}}', allow_raw_json=True
    )
    assert rem5 is None and len(calls5) == 1 and calls5[0].function.name == "ping"

    # Arbitrary non-tool JSON must stay untouched content even with `allow_raw_json=True`.
    user_json = '{"name": "Alice", "age": 30}'
    rem6, calls6 = parse_tool_calls_from_text(user_json, allow_raw_json=True)
    assert rem6 == user_json and calls6 == []


# ---- 2. Tokenizer HF Jinja native / argument-flip / fallback tests -------------------
class _JinjaFakeHFTokenizer:
    def __init__(self, chat_template: str, *, accept_tools_kwarg: bool = True) -> None:
        self.chat_template = chat_template
        self.eos_token_id = EOS
        self._accept_tools = accept_tools_kwarg
        self.last_rendered = ""
        env = jinja2.Environment(undefined=jinja2.StrictUndefined)
        env.globals["raise_exception"] = self._raise
        self._tpl = env.from_string(chat_template)

    @staticmethod
    def _raise(msg: str) -> None:
        raise jinja2.TemplateError(msg)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))

    def apply_chat_template(
        self, messages: list[dict], tokenize: bool = False, add_generation_prompt: bool = True, **kwargs: Any
    ) -> str:
        if "tools" in kwargs and not self._accept_tools:
            raise TypeError("unexpected keyword argument 'tools'")
        self.last_rendered = self._tpl.render(
            messages=messages,
            tools=kwargs.get("tools"),
            add_generation_prompt=add_generation_prompt,
        )
        return self.last_rendered


def _wrap_tokenizer(fake_hf: _JinjaFakeHFTokenizer) -> Tokenizer:
    tok = Tokenizer.__new__(Tokenizer)
    tok._tok = fake_hf
    tok.eos_token_id = EOS
    tok._backend = None
    tok._fast_batch = False
    return tok


def test_tokenizer_apply_chat_template_native_flip_and_fallback() -> None:
    history = [
        ChatMessage(role="user", content="Weather in NYC?").to_template_dict(),
        ChatMessage(
            role="assistant",
            content=None,
            tool_calls=[
                ToolCall(
                    id="call_111122223333",
                    function=FunctionCall(name="get_weather", arguments='{"city":"NYC"}'),
                )
            ],
        ).to_template_dict(),
        ChatMessage(role="tool", tool_call_id="call_111122223333", content='{"temp":68}').to_template_dict(),
    ]

    # Case A: Template that requires `function.arguments` to be a `str` (triggers dict->str retry).
    str_only_jinja = (
        "{% if tools %}TOOLS={{ tools | length }}\n{% endif %}"
        "{% for m in messages %}"
        "<{{ m.role }}>{{ m.content }}"
        "{% if m.tool_calls is defined %}"
        "{% for tc in m.tool_calls %}"
        "{% if tc.function.arguments is not string %}{{ raise_exception('need str') }}{% endif %}"
        "[TC:{{ tc.function.name }}:{{ tc.function.arguments }}]"
        "{% endfor %}"
        "{% endif %}\n"
        "{% endfor %}"
    )
    fake_a = _JinjaFakeHFTokenizer(str_only_jinja)
    tok_a = _wrap_tokenizer(fake_a)
    ids_a = tok_a.apply_chat_template(history, add_generation_prompt=True, tools=WEATHER_TOOLS)
    rendered_a = bytes(ids_a).decode()
    assert "TOOLS=1" in rendered_a
    assert '[TC:get_weather:{"city": "NYC"}]' in rendered_a

    # Case B: Template without `tools` in Jinja at all -> falls back to `<tools>` system block.
    plain_jinja = (
        "{% for m in messages %}"
        "{% if m.role not in ['system', 'user', 'assistant'] %}{{ raise_exception('bad role') }}{% endif %}"
        "<{{ m.role }}>{{ m.content }}\n"
        "{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    fake_b = _JinjaFakeHFTokenizer(plain_jinja, accept_tools_kwarg=False)
    tok_b = _wrap_tokenizer(fake_b)
    ids_b = tok_b.apply_chat_template(history, add_generation_prompt=True, tools=WEATHER_TOOLS)
    rendered_b = bytes(ids_b).decode()
    assert "<tools>" in rendered_b and '"get_weather"' in rendered_b
    assert "<tool_call>" in rendered_b
    assert '<tool_response id="call_111122223333">' in rendered_b


# ---- 3. HTTP non-streaming & SSE streaming tool calls + prompt_cache_key --------------
@pytest.mark.anyio
async def test_http_non_stream_and_sse_stream_tool_calling(scripted_served) -> None:
    client, _, ctrl = scripted_served

    # 1. Non-streaming tool call: `<tool_call>` parsed, content=None, finish_reason="tool_calls",
    # and `x-prompt-cache-key` echoed in response headers.
    ctrl.enqueue('<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>')
    r = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [
                {"role": "developer", "content": "Use tools when helpful."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is the weather in "},
                        {"type": "text", "text": "NYC?"},
                    ],
                },
            ],
            "tools": WEATHER_TOOLS,
            "tool_choice": "auto",
            "parallel_tool_calls": True,
            "prompt_cache_key": "openhands-session-7",
            "user": "agent-worker-1",
            "max_tokens": 128,
            "temperature": 0.0,
        },
    )
    assert r.status_code == 200, r.text
    assert r.headers.get("x-prompt-cache-key") == "openhands-session-7"
    body = r.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    tcs = choice["message"]["tool_calls"]
    assert len(tcs) == 1
    assert re.fullmatch(r"call_[0-9a-f]{12}", tcs[0]["id"])
    assert tcs[0]["type"] == "function"
    assert tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "NYC"}

    # 2. SSE streaming tool call (1 byte per decode step!): `<tool_call>` XML never leaks into
    # `delta.content`, emits `delta.tool_calls`, ends with `finish_reason="tool_calls"`.
    ctrl.enqueue(
        "Let me check.\n"
        '<tool_call>{"name": "get_weather", "arguments": {"city": "NYC"}}</tool_call>\n'
        '<tool_call>{"name": "get_weather", "arguments": {"city": "SFO"}}</tool_call>'
    )
    rs = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "NYC and SFO weather?"}],
            "tools": WEATHER_TOOLS,
            "prompt_cache_key": "cline-session-99",
            "max_tokens": 256,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert rs.status_code == 200
    assert rs.headers.get("x-prompt-cache-key") == "cline-session-99"
    events = sse_events(rs.text)
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    streamed_text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert "<tool_call>" not in streamed_text and "</tool_call>" not in streamed_text
    assert streamed_text == "Let me check.\n"

    tc_deltas = [
        tc
        for c in chunks
        for tc in (c["choices"][0]["delta"].get("tool_calls") or [])
    ]
    assert len(tc_deltas) == 2
    assert [tc["index"] for tc in tc_deltas] == [0, 1]
    assert [json.loads(tc["function"]["arguments"])["city"] for tc in tc_deltas] == ["NYC", "SFO"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert chunks[-1]["usage"]["completion_tokens"] > 0

    # 3. SSE streaming normal text when `tools` ARE configured (including `<` character):
    # deltas stream out incrementally without buffering the whole response, finish_reason="stop".
    ctrl.enqueue("2 < 3 so no tool needed.")
    rn = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Is 2 < 3?"}],
            "tools": WEATHER_TOOLS,
            "max_tokens": 64,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert rn.status_code == 200
    n_chunks = [json.loads(e) for e in sse_events(rn.text)[:-1]]
    content_deltas = [
        c["choices"][0]["delta"]["content"]
        for c in n_chunks
        if c["choices"][0]["delta"].get("content")
    ]
    assert len(content_deltas) > 3  # truly incremental token streaming, not single end-of-stream blob
    assert "".join(content_deltas) == "2 < 3 so no tool needed."
    assert n_chunks[-1]["choices"][0]["finish_reason"] == "stop"

    # 4. Multi-turn round-trip: user -> assistant(tool_calls) -> tool -> assistant final answer,
    # plus `tool_choice="none"` omitting `<tools>` from prompt.
    ctrl.enqueue("It is 72F and sunny in NYC.")
    r_turn2 = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Weather in NYC?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tcs,
                },
                {
                    "role": "tool",
                    "tool_call_id": tcs[0]["id"],
                    "content": '{"temp_f": 72, "condition": "sunny"}',
                },
            ],
            "tools": WEATHER_TOOLS,
            "max_tokens": 64,
            "temperature": 0.0,
        },
    )
    assert r_turn2.status_code == 200, r_turn2.text
    b2 = r_turn2.json()
    assert b2["choices"][0]["finish_reason"] == "stop"
    assert b2["choices"][0]["message"]["content"] == "It is 72F and sunny in NYC."
    assert b2["choices"][0]["message"]["tool_calls"] is None

    ctrl.enqueue("Plain answer.")
    r_none = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": WEATHER_TOOLS,
            "tool_choice": "none",
            "max_tokens": 32,
            "temperature": 0.0,
        },
    )
    assert r_none.status_code == 200
    assert r_none.json()["usage"]["prompt_tokens"] == len(b"<user>hi\n<assistant>")


@pytest.mark.anyio
async def test_unsupported_media_and_bad_cache_key_return_400(scripted_served) -> None:
    client, _, _ = scripted_served
    for stream_flag in (False, True):
        r = await client.post(
            "/v1/chat/completions",
            json={
                "model": MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": "https://example.com/a.jpg"}}
                        ],
                    }
                ],
                "stream": stream_flag,
            },
        )
        assert r.status_code == 400
        assert r.json()["error"]["type"] == "invalid_request_error"
        assert "image_url" in r.json()["error"]["message"]

    r_hdr = await client.post(
        "/v1/completions",
        json={"model": MODEL, "prompt": "hi", "prompt_cache_key": "bad\r\nheader"},
    )
    assert r_hdr.status_code == 400


@pytest.mark.anyio
async def test_forced_raw_json_llama_tag_truncation_and_completions_cache_header(
    scripted_served,
) -> None:
    client, _, ctrl = scripted_served

    # 1. Forced `tool_choice` with raw JSON output (no `<tool_call>` XML) in SSE stream.
    ctrl.enqueue('{"name": "get_weather", "arguments": {"city": "Austin"}}')
    r_forced = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Austin weather?"}],
            "tools": WEATHER_TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert r_forced.status_code == 200
    f_chunks = [json.loads(e) for e in sse_events(r_forced.text)[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content") or "" for c in f_chunks) == ""
    f_tcs = [tc for c in f_chunks for tc in (c["choices"][0]["delta"].get("tool_calls") or [])]
    assert len(f_tcs) == 1 and json.loads(f_tcs[0]["function"]["arguments"]) == {"city": "Austin"}
    assert f_chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # 2. Llama-3 `<|python_tag|>` SSE stream never leaks `<|python_tag|>` into content.
    ctrl.enqueue('<|python_tag|>{"name": "get_weather", "parameters": {"city": "Denver"}}')
    r_llama = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Denver weather?"}],
            "tools": WEATHER_TOOLS,
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
        },
    )
    assert r_llama.status_code == 200
    l_chunks = [json.loads(e) for e in sse_events(r_llama.text)[:-1]]
    assert "".join(c["choices"][0]["delta"].get("content") or "" for c in l_chunks) == ""
    l_tcs = [tc for c in l_chunks for tc in (c["choices"][0]["delta"].get("tool_calls") or [])]
    assert len(l_tcs) == 1 and json.loads(l_tcs[0]["function"]["arguments"]) == {"city": "Denver"}
    assert l_chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"

    # 3. `max_tokens` truncation preserves `finish_reason == "length"`.
    ctrl.enqueue('<tool_call>{"name": "get_weather", "arguments": {"city": "Chicago"}}</tool_call>extra')
    r_len = await client.post(
        "/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": [{"role": "user", "content": "Chicago?"}],
            "tools": WEATHER_TOOLS,
            "max_tokens": 82,
            "temperature": 0.0,
        },
    )
    assert r_len.status_code == 200
    assert r_len.json()["choices"][0]["finish_reason"] == "length"
    assert r_len.json()["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather"

    # 4. `/v1/completions` echoes `x-prompt-cache-key` on both JSON and SSE responses.
    ctrl.enqueue("ok")
    rc1 = await client.post(
        "/v1/completions",
        json={"model": MODEL, "prompt": "hi", "max_tokens": 4, "prompt_cache_key": "cmpl-key-1"},
    )
    assert rc1.status_code == 200 and rc1.headers.get("x-prompt-cache-key") == "cmpl-key-1"

    ctrl.enqueue("ok")
    rc2 = await client.post(
        "/v1/completions",
        json={
            "model": MODEL,
            "prompt": "hi",
            "max_tokens": 4,
            "stream": True,
            "prompt_cache_key": "cmpl-key-2",
        },
    )
    assert rc2.status_code == 200 and rc2.headers.get("x-prompt-cache-key") == "cmpl-key-2"


# ---- 4. `steer_start_message_idx` LCP alignment with `tools` + `role="tool"` ----------
@pytest.mark.anyio
async def test_steer_start_message_idx_lcp_with_tools_and_tool_role(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    sf = save_steering_profiles_safetensors(
        tmp_path / "steer.safetensors",
        {
            "guided": {
                0: LayerSteering(
                    basis=rng.standard_normal((1, 64)),
                    beta=1.0,
                    vector=rng.standard_normal(64),
                    alpha=0.8,
                ),
                1: LayerSteering(
                    basis=rng.standard_normal((1, 64)),
                    beta=1.0,
                    vector=rng.standard_normal(64),
                    alpha=0.8,
                ),
            }
        },
    )
    mcfg = ModelConfig.tiny()
    model = Qwen2ForCausalLM(mcfg).eval()
    reset_parameters_deterministic(model, seed=0)
    ecfg = EngineConfig(
        device="cpu",
        dtype=torch.float32,
        block_size=8,
        num_gpu_blocks=128,
        enable_prefix_caching=True,
        steering_profiles_path=str(sf),
        max_num_seqs=8,
        max_num_batched_tokens=512,
        max_model_len=512,
    )
    eng = install(LLMEngine(model, mcfg, ecfg, tokenizer=None))
    aeng = AsyncLLMEngine(eng)
    app = create_app(aeng, MODEL, manage_lifespan=False)
    aeng.start()

    messages_payload = [
        {"role": "developer", "content": "You are a tool-using coding agent."},
        {"role": "user", "content": "Check weather in NYC."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_deadbeef1234",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"NYC"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_deadbeef1234", "content": '{"temp": 70}'},
    ]

    tok = StubTokenizer()
    tpl_msgs = [ChatMessage.model_validate(m).to_template_dict() for m in messages_payload]
    expected_pos = len(
        tok.apply_chat_template(tpl_msgs[:3], add_generation_prompt=False, tools=WEATHER_TOOLS)
    )
    # Must include the `<tools>...` prefix rather than measuring without `tools`!
    pos_without_tools = len(
        tok.apply_chat_template(tpl_msgs[:3], add_generation_prompt=False, tools=None)
    )
    assert expected_pos > pos_without_tools

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            r_by_idx = await http.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": messages_payload,
                    "tools": WEATHER_TOOLS,
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "steering_profile": "guided",
                    "steer_start_message_idx": 3,
                },
            )
            r_by_pos = await http.post(
                "/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": messages_payload,
                    "tools": WEATHER_TOOLS,
                    "max_tokens": 8,
                    "temperature": 0.0,
                    "ignore_eos": True,
                    "steering_profile": "guided",
                    "steer_start_pos": expected_pos,
                },
            )
            assert r_by_idx.status_code == 200 and r_by_pos.status_code == 200
            assert (
                r_by_idx.json()["choices"][0]["message"]["content"]
                == r_by_pos.json()["choices"][0]["message"]["content"]
            )
    finally:
        aeng.stop()


# ---- 5. Live Uvicorn socket + real `openai.OpenAI` SDK client verification -----------
def test_real_openai_sdk_tool_calling_stream_and_non_stream() -> None:
    eng = install(make_engine(max_model_len=1024, num_blocks=512))
    ctrl = ScriptedController(eng)
    aeng = AsyncLLMEngine(eng)
    app = create_app(aeng, MODEL)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not server.started:
            assert time.time() < deadline
            time.sleep(0.02)

        sdk = openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="x")

        ctrl.enqueue('<tool_call>{"name": "get_weather", "arguments": {"city": "Seattle"}}</tool_call>')
        raw_resp = sdk.chat.completions.with_raw_response.create(
            model=MODEL,
            messages=[{"role": "user", "content": "Weather in Seattle?"}],
            tools=WEATHER_TOOLS,
            prompt_cache_key="sdk-sticky-key-1",
            max_tokens=128,
            temperature=0.0,
        )
        assert raw_resp.headers.get("x-prompt-cache-key") == "sdk-sticky-key-1"
        parsed = raw_resp.parse()
        assert parsed.choices[0].finish_reason == "tool_calls"
        assert parsed.choices[0].message.content is None
        assert parsed.choices[0].message.tool_calls is not None
        assert parsed.choices[0].message.tool_calls[0].function.name == "get_weather"
        assert json.loads(parsed.choices[0].message.tool_calls[0].function.arguments) == {
            "city": "Seattle"
        }

        ctrl.enqueue('<tool_call>{"name": "get_weather", "arguments": {"city": "Miami"}}</tool_call>')
        with sdk.chat.completions.stream(
            model=MODEL,
            messages=[{"role": "user", "content": "Weather in Miami?"}],
            tools=WEATHER_TOOLS,
            max_tokens=128,
            temperature=0.0,
        ) as stream:
            final = stream.get_final_completion()
        assert final.choices[0].finish_reason == "tool_calls"
        assert final.choices[0].message.content is None
        assert final.choices[0].message.tool_calls is not None
        assert final.choices[0].message.tool_calls[0].function.name == "get_weather"
        assert json.loads(final.choices[0].message.tool_calls[0].function.arguments) == {
            "city": "Miami"
        }
    finally:
        server.should_exit = True
        thread.join(timeout=10)
