"""Test 1: Simple stateless LLM pass (no grammar injection, no memory tools, no specialist agents)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from src.data import DIMENSIONS, Clause
from src.llm_client import LLMClient
from src.prompts import TEST1_SIMPLE_SYSTEM_PROMPT
from src.schemas import SimpleShiftPrediction


def _format_user_prompt(clauses: list[Clause], idx: int, window: int = 5) -> str:
    start = max(0, idx - window)
    prev_lines = [f"  [{c.clause_id}] {c.text}" for c in clauses[start:idx]]
    history_str = "\n".join(prev_lines) if prev_lines else "  (Start of story — no previous clauses.)"
    target = clauses[idx]
    return (
        f"Recent prior clauses:\n{history_str}\n\n"
        f"Target clause [{target.clause_id}]:\n  {target.text}\n\n"
        "Predict whether each of the 6 situational shifts occurred in the target clause."
    )


def run_test1_on_story(
    clauses: list[Clause],
    llm: LLMClient,
    window: int = 5,
    max_workers: int = 8,
) -> list[dict]:
    """Run Test 1 (simple single-pass LLM) over all clauses in one story."""
    results: list[dict | None] = [None] * len(clauses)

    def _predict_one(i: int) -> tuple[int, dict]:
        user_prompt = _format_user_prompt(clauses, i, window=window)
        pred = llm.parse_structured(
            system_prompt=TEST1_SIMPLE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=SimpleShiftPrediction,
        )
        c = clauses[i]
        return i, {
            "clause_id": c.clause_id,
            "story": c.story,
            "text": c.text,
            "pred": {dim: int(getattr(pred, dim)) for dim in DIMENSIONS},
            "gold": c.labels,
            "num_changes": c.num_changes,
            "mean_predictability": c.mean_predictability,
        }

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_predict_one, i) for i in range(len(clauses))]
        for fut in tqdm(as_completed(futures), total=len(clauses), desc=f"Test1 Story {clauses[0].story}"):
            i, record = fut.result()
            results[i] = record

    return [r for r in results if r is not None]
