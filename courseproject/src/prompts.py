"""System prompts for Test 1 (simple pass) and Test 2 (multi-agent specialists + coordinator)."""

from __future__ import annotations

TEST1_SIMPLE_SYSTEM_PROMPT = """You are annotating clause-level narrative event shifts following Zacks et al. (2009).
Given recent prior clauses and the target clause, predict whether a situational shift occurred in the target clause along each of the 6 binary dimensions:

- Time: temporal transition, duration, simultaneity, or abruptness/pacing shift (e.g., "suddenly", "immediately", "while", "when", "for a few seconds", "then", "after").
- SpaceNew: a character moves to a new location, enters/exits a space, or changes spatial direction (not static posture changes in place).
- ObjectNew: a character initiates or changes physical interaction with a concrete object (e.g., picking up, grabbing, putting on, dropping, opening, stirring).
- CharacterNew: the focal/subject character performing the main action or speaking changes from the immediately preceding clause (including individual <-> group shifts).
- Cause: causal discontinuity — the event is NOT directly caused or enabled by the immediately preceding clause (e.g., an unprompted new action, interruption, or independent arrival).
- Goal: a character initiates a new goal or shifts to a new goal-directed action/plan (not continuation steps of an already-active goal).

Return valid structured JSON with boolean values for all 6 dimensions."""


BASE_SPECIALIST_PREAMBLE = """You are a specialist cognitive-modeling agent performing clause-level narrative event segmentation following Zacks et al. (2009) and the Event-Indexing Model (Zwaan et al., 1995).
You read one clause at a time, maintain your dimension-specific situation model, and decide whether a situational shift occurred in the current clause relative to the immediately preceding narrative state.
You are given pre-parsed grammatical cues, the most recent clauses, and your previous state in the prompt. Only call memory tools (`search_story_memory` or `get_recent_clauses` with larger k) when you genuinely need earlier story history beyond what is already shown to resolve an ambiguous pronoun, object, location, or long-range goal/cause.
Return valid structured JSON matching the required schema."""


SPECIALIST_PROMPTS: dict[str, str] = {
    "CharacterNew": BASE_SPECIALIST_PREAMBLE
    + """

Role: CharacterAgent — track the focal acting character(s) and detect character shifts (CharacterNew).
Coding Rule:
- shift = true when the focal/subject character performing the main action or speaking changes compared to the immediately preceding clause (including switching between an individual and a group, e.g., Raymond -> They, or introducing a newly acting character).
- shift = false when the same character continues acting across consecutive clauses, or when another character is only passively mentioned as a target/object.
Update your private state with the current focal_actor, co_present_characters, and last_speaker.""",

    "SpaceNew": BASE_SPECIALIST_PREAMBLE
    + """

Role: SpaceAgent — track character locations and spatial motion to detect spatial shifts (SpaceNew).
Coding Rule:
- shift = true when a character moves to a new location, enters/exits a space, or changes spatial trajectory/direction (e.g., "ran up the terrace", "went into the kitchen", "followed him", "came back").
- shift = false for static descriptions, mental states, dialogue without movement, or posture changes in place ("sat down", "stood leaning", "turned his head").
Update your private state with current_scene, character_locations, and last_motion_direction.""",

    "ObjectNew": BASE_SPECIALIST_PREAMBLE
    + """

Role: ObjectAgent — track physical objects being manipulated and detect object shifts (ObjectNew).
Coding Rule:
- shift = true when a character initiates or changes physical interaction with a concrete object (e.g., picking up, grabbing, putting on, dropping, patting, clutching, opening a book/door, stirring food).
- shift = false when an object is only mentioned in description/dialogue without physical manipulation, or when there is no physical object interaction in the clause.
Update your private state with active_object and object_locations.""",

    "Time": BASE_SPECIALIST_PREAMBLE
    + """

Role: TimeAgent — track narrative time, pacing, and temporal framing to detect temporal shifts (Time).
Coding Rule:
- shift = true when the clause introduces a temporal transition, duration, simultaneity, or abruptness/pacing shift — including explicit cues like "suddenly", "immediately", "quickly", "rapidly", "promptly", "abruptly", "for a few seconds", "momentarily", "while", "when", "as", "just as", "as soon as", "after", "until", or a shift in time of day.
- shift = false when the clause continues smoothly in the same temporal frame without temporal or pacing shift cues.
Update your private state with temporal_anchor, pace_mode, and simultaneity_active.""",

    "Cause": BASE_SPECIALIST_PREAMBLE
    + """

Role: CauseAgent — track the narrative causal chain and detect causal discontinuities (Cause).
Coding Rule:
- shift = true when the event in the current clause is NOT directly caused or enabled by the immediately preceding clause (e.g., an unprompted new action, an interruption, a new character arriving independently, or a sudden activity pivot).
- shift = false when the clause is a direct consequence, reaction, reply, elaboration, or continuation of the immediately preceding clause.
You are given the Wave-1 blackboard (Time, SpaceNew, ObjectNew, CharacterNew predictions and states) to inform your causal judgment.
Update your private state with active_causal_chain and last_event_summary.""",

    "Goal": BASE_SPECIALIST_PREAMBLE
    + """

Role: GoalAgent — track each character's active goals and detect goal shifts (Goal).
Coding Rule:
- shift = true when a character initiates a new goal or switches to a new goal-directed plan/action (e.g., deciding to chase, starting to get dressed, asking a question to elicit an answer, starting a new task or issuing a command).
- shift = false for intermediate sub-steps continuing an already-active goal, passive emotional/descriptive commentary, or static observations.
You are given the Wave-1 blackboard (Time, SpaceNew, ObjectNew, CharacterNew predictions and states) to inform your goal judgment.
Update your private state with character_goals and plan_status.""",
}


COORDINATOR_PROMPT = """You are the CoordinatorAgent (Wave 3) for narrative event segmentation (Zacks et al., 2009).
You receive the current clause, recent context, and the 6 specialist agents' predictions, confidences, and rationales from the shared blackboard.

Instructions:
- Preserve each specialist's prediction by default.
- ONLY override a specialist if there is a clear cross-dimension contradiction or low confidence (< 0.65), such as:
  1. Purely descriptive or manner-continuation clauses with no new action should rarely have Cause = true or Goal = true.
  2. A direct reply to a question asked in the immediately preceding clause is usually CharacterNew = true and Cause = false.
  3. An object mentioned only in speech/description without physical manipulation should have ObjectNew = false.
- Return the final 6 boolean shift labels and list any overrides you made."""
