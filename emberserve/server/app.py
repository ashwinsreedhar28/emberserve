"""FastAPI app exposing the OpenAI-compatible routes over an `AsyncLLMEngine`.

`create_app` is a factory so tests can inject a tiny engine; `build_app_from_args` loads
a real model. Errors use OpenAI's `{"error": {...}}` shape everywhere.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

try:  # ~5x faster than json.dumps for the small per-token SSE bodies; optional
    import orjson

    def _dumps(obj: Any) -> str:
        return orjson.dumps(obj).decode()

    def _dumpb(obj: Any) -> bytes:
        return orjson.dumps(obj)
except ImportError:  # pragma: no cover - depends on the environment
    def _dumps(obj: Any) -> str:
        return json.dumps(obj, separators=(",", ":"))

    def _dumpb(obj: Any) -> bytes:
        return json.dumps(obj, separators=(",", ":")).encode()

from emberserve import diag
from emberserve.config import EngineConfig
from emberserve.engine import LLMEngine
from emberserve.sched.request import RequestOutput
from emberserve.server.async_engine import (AsyncEngineCoreClient, AsyncLLMEngine,
                                            EngineNotRunningError)
from emberserve.server.openai_types import (ChatCompletionChoice, ChatCompletionChunk,
                                            ChatCompletionChunkChoice, ChatCompletionMessage,
                                            ChatCompletionRequest, ChatCompletionResponse,
                                            ChatDelta, CompletionChoice, CompletionRequest,
                                            CompletionResponse, ErrorResponse, FunctionCallDelta,
                                            ModelCard, ModelList, ToolCallChunk, Usage, new_id,
                                            now, parse_tool_calls_from_text, to_sampling_params)

SSE_HEADERS = {"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"}
_TOOL_STREAM_MARKERS: tuple[str, ...] = ("<tool_call>", "<|python_tag|>")


def _tool_marker_prefix_len(text: str) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of a tool-call marker."""
    best = 0
    for marker in _TOOL_STREAM_MARKERS:
        for n in range(min(len(marker) - 1, len(text)), best, -1):
            if marker.startswith(text[-n:]):
                best = n
                break
    return best


def _earliest_tool_marker(text: str) -> int | None:
    hits = [idx for m in _TOOL_STREAM_MARKERS if (idx := text.find(m)) != -1]
    return min(hits) if hits else None


def _sse_response(
    body: AsyncIterator[bytes], prompt_cache_key: str | None = None
) -> StreamingResponse:
    """A text/event-stream response written straight from pre-encoded bytes. Starlette's
    StreamingResponse watches the connection alongside the body, so a client that goes
    away cancels the generator (its `finally` aborts the engine request)."""
    headers = (
        {**SSE_HEADERS, "x-prompt-cache-key": prompt_cache_key}
        if prompt_cache_key
        else SSE_HEADERS
    )
    return StreamingResponse(body, media_type="text/event-stream", headers=headers)

Chunk = Callable[[RequestOutput], dict[str, Any]]


def _error(status: int, message: str, type_: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content=ErrorResponse.of(message, type_, status).model_dump())


def _finish(out: RequestOutput) -> str | None:
    return out.finish_reason.value if out.finish_reason is not None else None


def _prometheus(metrics: dict[str, int | float | bool]) -> str:
    lines = []
    for k, v in metrics.items():
        lines.append(f"# TYPE emberserve_{k} {'counter' if k.endswith('_total') else 'gauge'}")
        lines.append(f"emberserve_{k} {float(v) if isinstance(v, bool) else v}")
    return "\n".join(lines) + "\n"


def create_app(async_engine: "AsyncLLMEngine | AsyncEngineCoreClient", model_name: str,
               manage_lifespan: bool = True) -> FastAPI:
    """Build the app. With `manage_lifespan` the async engine starts/stops with the server."""

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if manage_lifespan:
            async_engine.start()
        diag.install("api")  # EMBERSERVE_STEP_LOG (GC pauses) / EMBERSERVE_GC, once the engine is up
        try:
            yield
        finally:
            if manage_lifespan:
                async_engine.stop()

    app = FastAPI(title="emberserve", lifespan=lifespan)
    created = now()

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(400, str(exc.errors()[0].get("msg", exc)), "invalid_request_error")

    @app.exception_handler(HTTPException)
    async def _http(_: Request, exc: HTTPException) -> JSONResponse:
        types = {400: "invalid_request_error", 503: "service_unavailable"}
        return _error(exc.status_code, str(exc.detail), types.get(exc.status_code, "api_error"))

    @app.exception_handler(Exception)
    async def _internal(_: Request, exc: Exception) -> JSONResponse:
        if isinstance(exc, EngineNotRunningError):
            return _error(503, str(exc), "service_unavailable")
        if isinstance(exc, ValueError):  # engine-side request validation (ids, lengths)
            return _error(400, str(exc), "invalid_request_error")
        return _error(500, f"{type(exc).__name__}: {exc}", "internal_error")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ping")  # Runpod's load-balancing endpoints poll this path (200 = take traffic)
    async def ping() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models() -> ModelList:
        return ModelList(data=[ModelCard(id=model_name, created=created)])

    @app.get("/metrics")
    async def metrics(format: str | None = None):
        snap = async_engine.metrics()
        if format == "prometheus":
            return PlainTextResponse(_prometheus(snap), media_type="text/plain; version=0.0.4")
        return snap

    def tokenizer():
        tok = async_engine.engine.tokenizer
        if tok is None:
            raise HTTPException(503, "engine has no tokenizer; text prompts are unavailable")
        return tok

    def require_running() -> None:
        if not async_engine.is_running:
            raise HTTPException(503, "engine is not running")

    def check_steering(profile: str | None) -> None:
        if profile is None:
            return
        try:
            async_engine.validate_steering_profile(profile)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    def resolve_chat_steer_start(
        tok,
        messages: list[dict[str, Any]],
        prompt_ids: list[int],
        req: ChatCompletionRequest,
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        if req.steer_start_message_idx is None:
            return int(req.steer_start_pos)
        if req.steer_start_pos > 0:
            raise HTTPException(
                400, "specify at most one of steer_start_pos or steer_start_message_idx"
            )
        idx = int(req.steer_start_message_idx)
        if idx > len(messages):
            raise HTTPException(
                400,
                f"steer_start_message_idx={idx} exceeds messages length {len(messages)}",
            )
        if idx == 0:
            return 0
        if idx == len(messages):
            return len(prompt_ids)
        prefix_ids = tok.apply_chat_template(
            messages[:idx], add_generation_prompt=False, tools=tools
        )
        limit = min(len(prefix_ids), len(prompt_ids))
        k = 0
        while k < limit and prefix_ids[k] == prompt_ids[k]:
            k += 1
        return k

    async def stream(request: Request, request_id: str, prompt_ids: list[int],
                     req: CompletionRequest | ChatCompletionRequest, chunk: Chunk,
                     first: dict[str, Any] | None = None,
                     *,
                     steer_start_pos: int = 0) -> AsyncIterator[bytes]:
        """SSE body: an optional leading chunk, one chunk per output, a `[DONE]` sentinel.

        Outputs are taken in batches (`generate_batches`: whatever the engine has queued
        for this request since the last wake-up) and every batch goes out as ONE write,
        several `data:` events in it. When the API process keeps up a batch is one token
        and nothing changes; when it falls behind (the 0.5B saturation point: the engine
        produces tokens faster than one Python process can encode and write them) the
        per-token cost of the task wake-up, the encoder and the socket write is shared
        across the batch instead of paid per token, so the process catches up rather than
        stalling the engine through the pipe.

        Client disconnects are detected by Starlette (the response watches the ASGI receive
        channel and cancels this generator), so the `finally` below aborts the engine
        request; no per-token `request.is_disconnected()` poll."""
        if first is not None:
            yield b"data: " + _dumpb(first) + b"\n\n"
        n_prompt = len(prompt_ids)
        gen = async_engine.generate_batches(
            request_id,
            prompt_ids,
            to_sampling_params(req),
            steering_profile=req.steering_profile,
            steer_start_pos=steer_start_pos,
        )
        try:
            async for batch in gen:
                parts = []
                for out in batch:
                    body = chunk(out)
                    if out.finished:
                        body["usage"] = Usage.of(n_prompt, len(out.output_token_ids)).model_dump()
                    parts.append(b"data: " + _dumpb(body) + b"\n\n")
                yield b"".join(parts)
        finally:
            await gen.aclose()
        yield b"data: [DONE]\n\n"

    async def stream_chat_tools(
        request_id: str,
        prompt_ids: list[int],
        req: ChatCompletionRequest,
        mk: Callable[[ChatDelta, str | None], dict[str, Any]],
        *,
        steer_start_pos: int = 0,
    ) -> AsyncIterator[bytes]:
        """SSE stream when `tools` are active: streams normal text immediately token-by-token,
        holds back only trailing prefixes of `<tool_call>` / `<|python_tag|>` so raw tool XML
        never leaks into `content`, and emits `ToolCallChunk`s + `finish_reason="tool_calls"`."""
        yield b"data: " + _dumpb(mk(ChatDelta(role="assistant"), None)) + b"\n\n"
        n_prompt = len(prompt_ids)
        forced_json = req.tool_choice == "required" or isinstance(req.tool_choice, dict)
        pending = ""
        tool_buffer = ""
        buffering_tools = False
        emitted_content = False

        gen = async_engine.generate_batches(
            request_id,
            prompt_ids,
            to_sampling_params(req),
            steering_profile=req.steering_profile,
            steer_start_pos=steer_start_pos,
        )
        try:
            async for batch in gen:
                parts: list[bytes] = []
                for out in batch:
                    delta = out.text_delta
                    if buffering_tools:
                        tool_buffer += delta
                    elif delta:
                        pending += delta
                        hit = _earliest_tool_marker(pending)
                        if hit is not None:
                            before = pending[:hit]
                            if before and (emitted_content or before.strip()):
                                parts.append(
                                    b"data: " + _dumpb(mk(ChatDelta(content=before), None)) + b"\n\n"
                                )
                                emitted_content = True
                            tool_buffer = pending[hit:]
                            pending = ""
                            buffering_tools = True
                        elif forced_json and not emitted_content and pending.lstrip().startswith("{"):
                            tool_buffer = pending
                            pending = ""
                            buffering_tools = True
                        elif not emitted_content and not pending.strip():
                            pass
                        else:
                            hold = _tool_marker_prefix_len(pending)
                            emit_now = pending[: len(pending) - hold] if hold else pending
                            pending = pending[len(pending) - hold :] if hold else ""
                            if emit_now:
                                parts.append(
                                    b"data: "
                                    + _dumpb(mk(ChatDelta(content=emit_now), None))
                                    + b"\n\n"
                                )
                                emitted_content = True

                    if out.finished:
                        raw_finish = _finish(out)
                        usage_dict = Usage.of(n_prompt, len(out.output_token_ids)).model_dump()
                        if buffering_tools:
                            rem_content, tool_calls = parse_tool_calls_from_text(
                                tool_buffer, allow_raw_json=True
                            )
                            if tool_calls:
                                if rem_content:
                                    parts.append(
                                        b"data: "
                                        + _dumpb(mk(ChatDelta(content=rem_content), None))
                                        + b"\n\n"
                                    )
                                tc_chunks = [
                                    ToolCallChunk(
                                        index=i,
                                        id=tc.id,
                                        type="function",
                                        function=FunctionCallDelta(
                                            name=tc.function.name,
                                            arguments=tc.function.arguments,
                                        ),
                                    )
                                    for i, tc in enumerate(tool_calls)
                                ]
                                parts.append(
                                    b"data: "
                                    + _dumpb(mk(ChatDelta(tool_calls=tc_chunks), None))
                                    + b"\n\n"
                                )
                                fin = "tool_calls" if raw_finish != "length" else raw_finish
                                final_body = mk(ChatDelta(), fin)
                                final_body["usage"] = usage_dict
                                parts.append(b"data: " + _dumpb(final_body) + b"\n\n")
                            else:
                                final_body = mk(
                                    ChatDelta(content=tool_buffer or None), raw_finish
                                )
                                final_body["usage"] = usage_dict
                                parts.append(b"data: " + _dumpb(final_body) + b"\n\n")
                        else:
                            if pending:
                                final_delta = ChatDelta(content=pending)
                            elif not emitted_content:
                                final_delta = ChatDelta(content="")
                            else:
                                final_delta = ChatDelta()
                            final_body = mk(final_delta, raw_finish)
                            final_body["usage"] = usage_dict
                            parts.append(b"data: " + _dumpb(final_body) + b"\n\n")
                if parts:
                    yield b"".join(parts)
        finally:
            await gen.aclose()
        yield b"data: [DONE]\n\n"

    async def collect(request_id: str, prompt_ids: list[int],
                      req: CompletionRequest | ChatCompletionRequest,
                      *,
                      steer_start_pos: int = 0) -> tuple[str, RequestOutput]:
        parts: list[str] = []
        async for out in async_engine.generate(
            request_id,
            prompt_ids,
            to_sampling_params(req),
            steering_profile=req.steering_profile,
            steer_start_pos=steer_start_pos,
        ):
            parts.append(out.text_delta)
        return "".join(parts), out

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, request: Request, response: Response):
        require_running()
        check_steering(req.steering_profile)
        p = req.prompt
        if isinstance(p, str):
            prompt_ids = tokenizer().encode(p)
        elif p and all(isinstance(x, int) for x in p):
            prompt_ids = list(p)
            if max(prompt_ids) >= async_engine.vocab_size or min(prompt_ids) < 0:
                raise HTTPException(400, f"prompt token id out of vocabulary "
                                         f"(vocab_size {async_engine.vocab_size})")
        else:
            raise HTTPException(400, "prompt must be a string or a list of token ids")
        rid = new_id("cmpl-")
        base = {"id": rid, "object": "text_completion", "created": now(), "model": req.model}
        if req.stream:
            def chunk(out: RequestOutput) -> dict[str, Any]:
                return {**base, "choices": [{"index": 0, "text": out.text_delta,
                                             "finish_reason": _finish(out)}]}
            return _sse_response(
                stream(request, rid, prompt_ids, req, chunk, steer_start_pos=req.steer_start_pos),
                prompt_cache_key=req.prompt_cache_key,
            )
        if req.prompt_cache_key:
            response.headers["x-prompt-cache-key"] = req.prompt_cache_key
        text, last = await collect(rid, prompt_ids, req, steer_start_pos=req.steer_start_pos)
        return CompletionResponse(
            id=rid, created=base["created"], model=req.model,
            choices=[CompletionChoice(text=text, finish_reason=_finish(last))],
            usage=Usage.of(len(prompt_ids), len(last.output_token_ids)))

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request, response: Response):
        require_running()
        check_steering(req.steering_profile)
        tok = tokenizer()
        eff_tools = req.tools if (req.tools and req.tool_choice != "none") else None
        try:
            messages = [m.to_template_dict() for m in req.messages]
            prompt_ids = tok.apply_chat_template(
                messages, add_generation_prompt=True, tools=eff_tools
            )
            start_pos = resolve_chat_steer_start(
                tok, messages, prompt_ids, req, tools=eff_tools
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        rid = new_id("chatcmpl-")
        created_at = now()
        if req.stream:
            def mk(delta: ChatDelta, finish: str | None = None) -> dict[str, Any]:
                return ChatCompletionChunk(
                    id=rid, created=created_at, model=req.model,
                    choices=[ChatCompletionChunkChoice(delta=delta, finish_reason=finish)],
                ).model_dump(exclude_none=True)

            if eff_tools:
                return _sse_response(
                    stream_chat_tools(rid, prompt_ids, req, mk, steer_start_pos=start_pos),
                    prompt_cache_key=req.prompt_cache_key,
                )

            def chunk(out: RequestOutput) -> dict[str, Any]:
                return mk(ChatDelta(content=out.text_delta), _finish(out))
            return _sse_response(
                stream(
                    request,
                    rid,
                    prompt_ids,
                    req,
                    chunk,
                    first=mk(ChatDelta(role="assistant", content="")),
                    steer_start_pos=start_pos,
                ),
                prompt_cache_key=req.prompt_cache_key,
            )

        if req.prompt_cache_key:
            response.headers["x-prompt-cache-key"] = req.prompt_cache_key
        text, last = await collect(rid, prompt_ids, req, steer_start_pos=start_pos)
        finish_reason = _finish(last)
        if req.tool_choice != "none" and (
            eff_tools or "<tool_call>" in text or "<|python_tag|>" in text
        ):
            rem_content, tool_calls = parse_tool_calls_from_text(
                text, allow_raw_json=bool(eff_tools)
            )
            if tool_calls:
                if finish_reason != "length":
                    finish_reason = "tool_calls"
                msg = ChatCompletionMessage(content=rem_content, tool_calls=tool_calls)
            else:
                msg = ChatCompletionMessage(content=text)
        else:
            msg = ChatCompletionMessage(content=text)
        return ChatCompletionResponse(
            id=rid, created=created_at, model=req.model,
            choices=[ChatCompletionChoice(message=msg, finish_reason=finish_reason)],
            usage=Usage.of(len(prompt_ids), len(last.output_token_ids)))

    return app


def build_app_from_args(model_dir: str, engine_config: EngineConfig,
                        served_model_name: str | None = None,
                        engine_process: bool = False, core=None) -> FastAPI:
    """Load a model from `model_dir` and wrap it in a served app. With `engine_process`
    the engine runs in its own process (`server/engine_core.py`) and this process keeps
    only the tokenizer."""
    if engine_process:

        from emberserve.server.async_engine import AsyncEngineCoreClient
        from emberserve.server.engine_core import EngineSpec
        from emberserve.tokenizer import Tokenizer, has_tokenizer

        tokenizer = Tokenizer(model_dir) if has_tokenizer(model_dir) else None
        client = AsyncEngineCoreClient(EngineSpec(engine_config, model_dir=model_dir), tokenizer, core=core)
        return create_app(client, served_model_name or model_dir)
    engine = LLMEngine.from_pretrained(model_dir, engine_config)
    return create_app(AsyncLLMEngine(engine), served_model_name or model_dir)
