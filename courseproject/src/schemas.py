"""Pydantic schemas for OpenAI Structured Outputs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SimpleShiftPrediction(BaseModel):
    """Output schema for Test 1 (single-pass LLM predicting all 6 shifts)."""

    Time: bool
    SpaceNew: bool
    ObjectNew: bool
    CharacterNew: bool
    Cause: bool
    Goal: bool


class CharacterState(BaseModel):
    focal_actor: str = Field(description="Current primary acting or speaking character(s).")
    co_present_characters: list[str] = Field(default_factory=list)
    last_speaker: str = Field(default="")


class SpaceState(BaseModel):
    current_scene: str = Field(description="Current overall scene or location.")
    character_locations: str = Field(description="Brief summary of where key characters are.")
    last_motion_direction: str = Field(default="")


class ObjectState(BaseModel):
    active_object: str = Field(default="none", description="Object currently being physically manipulated.")
    object_locations: str = Field(default="", description="Brief note on key objects and who holds them.")


class TimeState(BaseModel):
    temporal_anchor: str = Field(default="present narrative moment")
    pace_mode: str = Field(default="normal")
    simultaneity_active: bool = Field(default=False)


class CauseState(BaseModel):
    active_causal_chain: str = Field(description="Brief summary of the ongoing causal chain.")
    last_event_summary: str = Field(description="What just happened in the last clause.")


class GoalState(BaseModel):
    character_goals: str = Field(description="Brief summary of active character goals.")
    plan_status: str = Field(default="in_progress")


class CharacterOutput(BaseModel):
    shift: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    updated_state: CharacterState


class SpaceOutput(BaseModel):
    shift: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    updated_state: SpaceState


class ObjectOutput(BaseModel):
    shift: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    updated_state: ObjectState


class TimeOutput(BaseModel):
    shift: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    updated_state: TimeState


class CauseOutput(BaseModel):
    shift: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    updated_state: CauseState


class GoalOutput(BaseModel):
    shift: bool
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    updated_state: GoalState


class CoordinatorOutput(BaseModel):
    """Output schema for Wave 3 CoordinatorAgent."""

    Time: bool
    SpaceNew: bool
    ObjectNew: bool
    CharacterNew: bool
    Cause: bool
    Goal: bool
    overrides: list[str] = Field(
        default_factory=list,
        description="List any dimension names overridden from Wave 1/2, with brief reason.",
    )


SPECIALIST_SCHEMAS = {
    "CharacterNew": CharacterOutput,
    "SpaceNew": SpaceOutput,
    "ObjectNew": ObjectOutput,
    "Time": TimeOutput,
    "Cause": CauseOutput,
    "Goal": GoalOutput,
}
