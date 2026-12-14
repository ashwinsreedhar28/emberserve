"""Byte-level stand-in for `emberserve.tokenizer.Tokenizer` (no `transformers` needed).

Ids are bytes 0-255, which matches the tiny test model's 256-token vocab. Id 1 is EOS.
"""

from __future__ import annotations

import json

from emberserve.engine import LLMEngine
from emberserve.tokenizer import IncrementalDetokenizer

EOS = 1


class StubTokenizer:
    eos_token_id: int = EOS

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode())

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        if skip_special_tokens:
            ids = [i for i in ids if i != EOS]
        return bytes(ids).decode(errors="replace")

    def decode_batch(self, batch: list[list[int]], skip_special_tokens: bool = False) -> list[str]:
        return [self.decode(ids, skip_special_tokens) for ids in batch]

    def apply_chat_template(
        self,
        messages: list[dict],
        add_generation_prompt: bool = True,
        tools: list[dict] | None = None,
    ) -> list[int]:
        parts: list[str] = []
        if tools:
            parts.append(f"<tools>{json.dumps(tools, sort_keys=True, separators=(',', ':'))}\n")
        for m in messages:
            role = m["role"]
            content = m.get("content") or ""
            if role == "tool":
                tcid = m.get("tool_call_id") or m.get("name") or ""
                tag = f"tool:{tcid}" if tcid else "tool"
                parts.append(f"<{tag}>{content}\n")
            else:
                body = content
                tcs = m.get("tool_calls")
                if tcs:
                    tc_str = "".join(
                        f"<tool_call>{json.dumps(tc, sort_keys=True, separators=(',', ':'))}</tool_call>"
                        for tc in tcs
                    )
                    body = f"{body}{tc_str}"
                parts.append(f"<{role}>{body}\n")
        if add_generation_prompt:
            parts.append("<assistant>")
        return self.encode("".join(parts))


def install(engine: LLMEngine) -> LLMEngine:
    """Give a tokenizer-less test engine the stub so text prompts and deltas work."""
    engine.tokenizer = StubTokenizer()
    engine.detok = IncrementalDetokenizer(engine.tokenizer)
    engine.eos_token_id = EOS
    engine.eos_token_ids = frozenset({EOS})
    return engine
