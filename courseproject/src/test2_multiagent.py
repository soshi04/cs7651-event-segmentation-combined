"""Test 2: Full Multi-Agent System (Wave 1 -> Wave 2 -> Wave 3 Coordinator + Grammar + Memory)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from src.data import DIMENSIONS, Clause
from src.grammar import extract_all_grammar, filter_grammar_for_dimension
from src.llm_client import LLMClient
from src.memory import (
    WAVE1_TOOLS,
    WAVE2_TOOLS,
    StoryMemory,
    dispatch_memory_tool,
)
from src.prompts import COORDINATOR_PROMPT, SPECIALIST_PROMPTS
from src.schemas import SPECIALIST_SCHEMAS, CoordinatorOutput

WAVE1_DIMS = ["CharacterNew", "SpaceNew", "ObjectNew", "Time"]
WAVE2_DIMS = ["Cause", "Goal"]


def _build_specialist_user_prompt(
    clause: Clause,
    dimension: str,
    grammar_slice: dict,
    memory: StoryMemory,
    include_wave1_blackboard: bool = False,
) -> str:
    prev_state = memory.states.get(dimension, "(Start of story — no prior state yet.)")
    recent_k = 3 if not include_wave1_blackboard else 5
    recent = memory.get_recent_clauses(k=recent_k)
    recent_str = (
        "\n".join(f"  [{r['clause_id']}] {r['text']}" for r in recent)
        if recent
        else "  (Start of story — no previous clauses.)"
    )

    parts = [
        f"Recent clauses:\n{recent_str}",
        f"Current clause [{clause.clause_id}]:\n  {clause.text}",
        f"Pre-parsed grammatical cues ({dimension}):\n{json.dumps(grammar_slice, indent=2)}",
        f"Your previous {dimension} state:\n{json.dumps(prev_state, indent=2) if isinstance(prev_state, dict) else prev_state}",
    ]

    if include_wave1_blackboard:
        bb = memory.read_blackboard(WAVE1_DIMS)
        parts.append(f"Wave-1 Shared Blackboard (for current clause):\n{json.dumps(bb, indent=2)}")

    parts.append(
        "Decide whether a shift occurred on your dimension for the current clause and return your updated state."
    )
    return "\n\n".join(parts)


def _run_specialist(
    clause: Clause,
    dimension: str,
    all_grammar: dict,
    memory: StoryMemory,
    llm: LLMClient,
    is_wave2: bool,
) -> tuple[str, dict]:
    grammar_slice = filter_grammar_for_dimension(all_grammar, dimension)
    user_prompt = _build_specialist_user_prompt(
        clause=clause,
        dimension=dimension,
        grammar_slice=grammar_slice,
        memory=memory,
        include_wave1_blackboard=is_wave2,
    )
    tools = WAVE2_TOOLS if is_wave2 else WAVE1_TOOLS
    schema = SPECIALIST_SCHEMAS[dimension]

    out = llm.parse_structured(
        system_prompt=SPECIALIST_PROMPTS[dimension],
        user_prompt=user_prompt,
        schema=schema,
        tools=tools,
        tool_executor=lambda name, args: dispatch_memory_tool(memory, name, args),
        max_tool_rounds=2,
    )
    return dimension, out.model_dump()


def _run_coordinator(clause: Clause, memory: StoryMemory, llm: LLMClient) -> CoordinatorOutput:
    recent = memory.get_recent_clauses(k=3)
    recent_str = (
        "\n".join(f"  [{r['clause_id']}] {r['text']}" for r in recent)
        if recent
        else "  (Start of story — no previous clauses.)"
    )
    bb_summary = {
        dim: {
            "shift": entry["shift"],
            "confidence": entry["confidence"],
            "rationale": entry["rationale"],
        }
        for dim, entry in memory.current_blackboard.items()
    }
    user_prompt = (
        f"Recent clauses:\n{recent_str}\n\n"
        f"Current clause [{clause.clause_id}]:\n  {clause.text}\n\n"
        f"Specialist Blackboard Proposals:\n{json.dumps(bb_summary, indent=2)}\n\n"
        "Output the final 6 boolean shift labels."
    )
    return llm.parse_structured(
        system_prompt=COORDINATOR_PROMPT,
        user_prompt=user_prompt,
        schema=CoordinatorOutput,
    )


def run_test2_on_story(clauses: list[Clause], llm: LLMClient) -> list[dict]:
    """Run Test 2 (6 specialists + blackboard + coordinator + grammar + memory) sequentially on one story."""
    memory = StoryMemory()
    results: list[dict] = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        for clause in tqdm(clauses, desc=f"Test2 Story {clauses[0].story}"):
            memory.reset_blackboard()

            # Step 0: Deterministic grammar pre-pass (Option A)
            all_grammar = extract_all_grammar(clause.text)

            # Wave 1: Parallel Entity/Perceptual Specialists
            w1_futures = [
                pool.submit(_run_specialist, clause, dim, all_grammar, memory, llm, False)
                for dim in WAVE1_DIMS
            ]
            for fut in w1_futures:
                dim, entry = fut.result()
                memory.write_blackboard(dim, entry)

            # Wave 2: Parallel Intentional/Causal Specialists (reading Wave-1 blackboard)
            w2_futures = [
                pool.submit(_run_specialist, clause, dim, all_grammar, memory, llm, True)
                for dim in WAVE2_DIMS
            ]
            for fut in w2_futures:
                dim, entry = fut.result()
                memory.write_blackboard(dim, entry)

            # Wave 3: Coordinator finalizes the 6-label vector
            final_pred = _run_coordinator(clause, memory, llm)

            # Commit updated specialist states and append clause to story memory
            memory.commit_states()
            memory.record_clause(clause)

            results.append(
                {
                    "clause_id": clause.clause_id,
                    "story": clause.story,
                    "text": clause.text,
                    "pred": {dim: int(getattr(final_pred, dim)) for dim in DIMENSIONS},
                    "wave12_pred": {dim: int(memory.current_blackboard[dim]["shift"]) for dim in DIMENSIONS},
                    "overrides": final_pred.overrides,
                    "gold": clause.labels,
                    "num_changes": clause.num_changes,
                    "mean_predictability": clause.mean_predictability,
                }
            )

    return results
