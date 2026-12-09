"""Per-story narrative memory store, shared blackboard, and OpenAI memory tools."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from src.data import Clause


@dataclass
class StoryMemory:
    """Stores seen clauses in the current story and each specialist's persistent state."""

    seen_clauses: list[Clause] = field(default_factory=list)
    states: dict[str, dict] = field(default_factory=dict)
    current_blackboard: dict[str, dict] = field(default_factory=dict)

    def reset_blackboard(self) -> None:
        self.current_blackboard = {}

    def record_clause(self, clause: Clause) -> None:
        self.seen_clauses.append(clause)

    def write_blackboard(self, dimension: str, entry: dict) -> None:
        self.current_blackboard[dimension] = entry

    def commit_states(self) -> None:
        for dim, entry in self.current_blackboard.items():
            if "updated_state" in entry:
                self.states[dim] = entry["updated_state"]

    # --- Tool implementations ---

    def get_recent_clauses(self, k: int = 5) -> list[dict]:
        k = max(1, min(int(k), 15))
        recent = self.seen_clauses[-k:]
        return [{"clause_id": c.clause_id, "text": c.text} for c in recent]

    def search_story_memory(self, query: str, max_results: int = 5) -> list[dict]:
        terms = [t.lower() for t in query.split() if len(t) > 1]
        if not terms:
            return []
        matches = []
        for c in reversed(self.seen_clauses):
            text_l = c.text.lower()
            if any(t in text_l for t in terms):
                matches.append({"clause_id": c.clause_id, "text": c.text})
                if len(matches) >= max_results:
                    break
        return list(reversed(matches))

    def read_blackboard(self, dimensions: list[str]) -> dict:
        return {
            dim: self.current_blackboard[dim]
            for dim in dimensions
            if dim in self.current_blackboard
        }


# OpenAI strict function-tool schemas (required by chat.completions.parse)
TOOL_GET_RECENT_CLAUSES = {
    "type": "function",
    "function": {
        "name": "get_recent_clauses",
        "description": "Retrieve the previous k clauses from the current story for recent narrative context.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "k": {
                    "type": "integer",
                    "description": "Number of previous clauses to retrieve (1 to 15).",
                }
            },
            "required": ["k"],
            "additionalProperties": False,
        },
    },
}

TOOL_SEARCH_STORY_MEMORY = {
    "type": "function",
    "function": {
        "name": "search_story_memory",
        "description": "Search earlier clauses in the current story mentioning a specific character, object, location, or keyword.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Entity name or keyword to search for (e.g. 'jacket', 'terrace', 'Susan').",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matching clauses to return (e.g. 5).",
                },
            },
            "required": ["query", "max_results"],
            "additionalProperties": False,
        },
    },
}

TOOL_READ_BLACKBOARD = {
    "type": "function",
    "function": {
        "name": "read_blackboard",
        "description": "Read the current clause's shift predictions, rationales, and updated states from other specialist agents.",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "dimensions": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["Time", "SpaceNew", "ObjectNew", "CharacterNew", "Cause", "Goal"],
                    },
                    "description": "List of dimensions to read from the shared blackboard.",
                }
            },
            "required": ["dimensions"],
            "additionalProperties": False,
        },
    },
}

WAVE1_TOOLS = [TOOL_GET_RECENT_CLAUSES, TOOL_SEARCH_STORY_MEMORY]
WAVE2_TOOLS = [TOOL_GET_RECENT_CLAUSES, TOOL_SEARCH_STORY_MEMORY, TOOL_READ_BLACKBOARD]


def dispatch_memory_tool(memory: StoryMemory, tool_name: str, arguments_json: str) -> str:
    """Execute a memory tool call and return a JSON string result."""
    args = json.loads(arguments_json) if arguments_json else {}
    if tool_name == "get_recent_clauses":
        result = memory.get_recent_clauses(k=args.get("k", 5))
    elif tool_name == "search_story_memory":
        result = memory.search_story_memory(
            query=args.get("query", ""),
            max_results=args.get("max_results", 5),
        )
    elif tool_name == "read_blackboard":
        result = memory.read_blackboard(dimensions=args.get("dimensions", []))
    else:
        result = {"error": f"Unknown tool: {tool_name}"}
    return json.dumps(result)
