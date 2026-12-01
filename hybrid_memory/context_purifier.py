# -*- coding: utf-8 -*-
"""
ContextPurifier (Multi-Turn History Dehydration & Token Defense Shield)
=======================================================================
Addresses real-world production token bloat in long-running LLM Agents:
1. Strips historical `<think>` / `reasoning_content` blocks so past CoT chains are not re-billed every turn.
2. Dehydrates oversized historical `tool` outputs while preserving OpenAI/DeepSeek `tool_calls` <-> `tool_call_id` pairing.
3. Replaces historical inline Base64 `image_url` payloads with compact placeholders (preventing multi-megabyte context explosions).
4. Enforces deterministic sliding-window truncation by turn count without calling a secondary summarization LLM.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import re
from typing import Any

_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.IGNORECASE)
_BASE64_DATA_URI_RE = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{128,}")


@dataclass
class PurificationStats:
    """Telemetry returned after purifying a conversation message list."""

    original_chars: int = 0
    purified_chars: int = 0
    think_blocks_stripped: int = 0
    tool_outputs_truncated: int = 0
    base64_images_compressed: int = 0
    messages_dropped_by_window: int = 0

    @property
    def saved_chars(self) -> int:
        return max(0, self.original_chars - self.purified_chars)

    @property
    def compression_ratio(self) -> float:
        if self.original_chars <= 0:
            return 0.0
        return round(self.saved_chars / self.original_chars, 4)


class ContextPurifier:
    """Deterministic pre-flight context sanitizer for OpenAI/DeepSeek/Gemini compatible message lists."""

    def __init__(
        self,
        max_tool_chars: int = 300,
        max_turns: int = 20,
        image_placeholder: str = "[Historical image omitted to save context tokens]",
    ) -> None:
        self.max_tool_chars = max_tool_chars
        self.max_turns = max_turns
        self.image_placeholder = image_placeholder

    @staticmethod
    def _estimate_chars(messages: list[dict[str, Any]]) -> int:
        return len(json.dumps(messages, ensure_ascii=False))

    def purify(
        self,
        messages: list[dict[str, Any]],
        in_place: bool = False,
        preserve_system: bool = True,
    ) -> tuple[list[dict[str, Any]], PurificationStats]:
        """Sanitize historical messages and return `(purified_messages, stats)`."""
        work = messages if in_place else copy.deepcopy(messages)
        stats = PurificationStats(original_chars=self._estimate_chars(work))

        # 1. Sliding-window turn truncation (never drops leading system prompt when preserve_system=True)
        if self.max_turns > 0:
            system_prefix: list[dict[str, Any]] = []
            body = work
            if preserve_system and work and work[0].get("role") == "system":
                system_prefix = [work[0]]
                body = work[1:]

            user_indices = [i for i, m in enumerate(body) if m.get("role") == "user"]
            if len(user_indices) > self.max_turns:
                cut_idx = user_indices[-self.max_turns]
                stats.messages_dropped_by_window = cut_idx
                body = body[cut_idx:]
            work = system_prefix + body

        # Keep the final message untouched if it's the active user turn carrying a fresh image
        last_idx = len(work) - 1

        for idx, msg in enumerate(work):
            role = msg.get("role", "")
            content = msg.get("content")

            # 2. Strip reasoning_content / <think> from historical assistant turns
            if role == "assistant":
                if "reasoning_content" in msg and msg["reasoning_content"]:
                    msg["reasoning_content"] = ""
                    stats.think_blocks_stripped += 1

                if isinstance(content, str):
                    cleaned, n_sub = _THINK_TAG_RE.subn("", content)
                    if n_sub:
                        msg["content"] = cleaned.strip()
                        stats.think_blocks_stripped += n_sub
                elif isinstance(content, list):
                    new_parts: list[Any] = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "think":
                            stats.think_blocks_stripped += 1
                            continue
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            stats.base64_images_compressed += 1
                            new_parts.append({"type": "text", "text": self.image_placeholder})
                            continue
                        new_parts.append(part)
                    has_tools = bool(msg.get("tool_calls"))
                    msg["content"] = new_parts if new_parts else (None if has_tools else "")

            # 3. Dehydrate oversized historical tool outputs (keeping tool_call_id intact)
            elif role == "tool":
                raw_str = str(content or "")
                # Also scrub any embedded base64 blobs inside tool output
                raw_str, n_b64 = _BASE64_DATA_URI_RE.subn(self.image_placeholder, raw_str)
                stats.base64_images_compressed += n_b64

                if len(raw_str) > self.max_tool_chars:
                    stats.tool_outputs_truncated += 1
                    msg["content"] = (
                        raw_str[: self.max_tool_chars]
                        + f"\n...[Tool output dehydrated; original length: {len(raw_str)} chars, status: OK]"
                    )
                elif n_b64:
                    msg["content"] = raw_str

            # 4. Compress historical user Base64 images (do not touch the latest user turn)
            elif role == "user" and idx < last_idx:
                if isinstance(content, str):
                    cleaned, n_b64 = _BASE64_DATA_URI_RE.subn(self.image_placeholder, content)
                    if n_b64:
                        msg["content"] = cleaned
                        stats.base64_images_compressed += n_b64
                elif isinstance(content, list):
                    new_parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            stats.base64_images_compressed += 1
                            new_parts.append({"type": "text", "text": self.image_placeholder})
                        else:
                            new_parts.append(part)
                    msg["content"] = new_parts

        stats.purified_chars = self._estimate_chars(work)
        return work, stats
