"""Thin OpenAI API wrapper with Structured Outputs, tool calling, token tracking, and disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Type, TypeVar

from dotenv import load_dotenv
from openai import LengthFinishReasonError, OpenAI
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

# Approximate USD per 1M tokens (input, output) for cost reporting
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1": (2.00, 8.00),
}


@dataclass
class UsageStats:
    api_calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    elapsed_seconds: float = 0.0

    def estimated_cost_usd(self, model: str) -> float:
        in_rate, out_rate = MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
        return (self.prompt_tokens * in_rate + self.completion_tokens * out_rate) / 1_000_000


class LLMClient:
    """Thread-safe OpenAI client with optional JSON disk caching and usage accounting."""

    def __init__(self, model: str = "gpt-4o-mini", cache_dir: str | Path = "results/cache") -> None:
        load_dotenv()
        api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_KEY")
        if not api_key:
            raise RuntimeError("Missing OpenAI API key. Set OPENAI_API_KEY or OPENAI_KEY in .env")
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.stats = UsageStats()
        self._lock = threading.Lock()

    def _cache_key(self, payload: dict) -> Path:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def parse_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: Type[T],
        tools: list[dict] | None = None,
        tool_executor: Callable[[str, str], str] | None = None,
        max_tool_rounds: int = 2,
    ) -> T:
        """Call OpenAI Structured Outputs, optionally allowing tool calls before the final parse."""
        cache_path = self._cache_key(
            {
                "model": self.model,
                "schema": schema.__name__,
                "system": system_prompt,
                "user": user_prompt,
                "has_tools": bool(tools),
            }
        )
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            with self._lock:
                self.stats.cache_hits += 1
            return schema.model_validate(cached)

        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        t0 = time.perf_counter()
        parsed_result: T | None = None

        for round_idx in range(max_tool_rounds + 1):
            use_tools = tools if (tools and round_idx < max_tool_rounds) else None
            kwargs: dict = {
                "model": self.model,
                "messages": messages,
                "response_format": schema,
                "temperature": 0.0,
                "max_completion_tokens": 800,
            }
            if use_tools:
                kwargs["tools"] = use_tools

            try:
                resp = self.client.beta.chat.completions.parse(**kwargs)
            except LengthFinishReasonError:
                # Break repetition loops: drop tools, add frequency_penalty, and trim oversized prompt context
                kwargs.pop("tools", None)
                kwargs["temperature"] = 0.2
                kwargs["frequency_penalty"] = 0.6
                kwargs["max_completion_tokens"] = 800
                trimmed_user = user_prompt[:3000] if len(user_prompt) > 3000 else user_prompt
                kwargs["messages"] = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": trimmed_user
                        + "\n\nIMPORTANT: Keep your rationale and every updated_state field brief (under 20 words each). Output valid JSON.",
                    },
                ]
                resp = self.client.beta.chat.completions.parse(**kwargs)
            with self._lock:
                self.stats.api_calls += 1
                if resp.usage:
                    self.stats.prompt_tokens += resp.usage.prompt_tokens
                    self.stats.completion_tokens += resp.usage.completion_tokens

            msg = resp.choices[0].message

            if msg.tool_calls and tool_executor is not None and round_idx < max_tool_rounds:
                messages.append(msg.model_dump(exclude_none=True))
                for tc in msg.tool_calls:
                    with self._lock:
                        self.stats.tool_calls += 1
                    tool_out = tool_executor(tc.function.name, tc.function.arguments)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_out,
                        }
                    )
                continue

            parsed_result = msg.parsed
            break

        elapsed = time.perf_counter() - t0
        with self._lock:
            self.stats.elapsed_seconds += elapsed

        if parsed_result is None:
            raise RuntimeError(f"Failed to parse structured output for schema {schema.__name__}")

        cache_path.write_text(parsed_result.model_dump_json(indent=2), encoding="utf-8")
        return parsed_result
