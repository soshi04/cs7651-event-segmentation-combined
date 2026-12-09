"""Deterministic grammar and lexical-cue extraction using spaCy."""

from __future__ import annotations

import re
import threading
from functools import lru_cache

import spacy

_SPACY_LOCK = threading.Lock()

TEMPORAL_MARKERS = [
    "suddenly", "immediately", "quickly", "rapidly", "promptly", "abruptly",
    "momentarily", "briefly", "finally", "soon", "then", "while", "when",
    "as soon as", "just as", "just then", "after", "until", "for a few seconds",
    "for a moment", "for a minute", "at the same time", "still", "again",
    "meanwhile", "the whole time", "half a minute", "in the morning",
]

MOTION_VERBS = {
    "walk", "run", "race", "chase", "follow", "go", "come", "enter", "leave",
    "return", "step", "move", "hurry", "dash", "amble", "wander", "slip",
    "march", "climb", "jump", "pursue", "ride", "turn", "approach", "shove",
}

SPATIAL_PREPS = {
    "into", "onto", "toward", "towards", "across", "through", "up", "down",
    "over", "out", "from", "to", "behind", "past", "around", "near", "back",
}

CAUSAL_CONNECTIVES = [
    "because", "so that", "therefore", "since", "as a result", "for", "but", "however",
]

PURPOSE_MARKERS = [
    "to ", "in order to", "so that", "trying to", "wanted to", "needed to", "as if to",
]


@lru_cache(maxsize=1)
def _load_nlp():
    return spacy.load("en_core_web_sm")


def parse_clause_grammar(clause_text: str) -> dict:
    """Extract core syntactic structure and entities from a single clause."""
    nlp = _load_nlp()
    doc = nlp(clause_text)

    subjects = [tok.text for tok in doc if tok.dep_ in ("nsubj", "nsubjpass")]
    root = next((tok for tok in doc if tok.dep_ == "ROOT"), None)
    main_verb = root.lemma_ if root is not None else ""
    verb_tense = root.tag_ if root is not None else ""
    direct_objects = [tok.text for tok in doc if tok.dep_ in ("dobj", "obj")]
    prep_objects = [
        f"{tok.head.text} {tok.text}"
        for tok in doc
        if tok.dep_ == "pobj" and tok.head.dep_ == "prep"
    ]
    named_entities = [f"{ent.text} ({ent.label_})" for ent in doc.ents]
    pronouns = [tok.text for tok in doc if tok.pos_ == "PRON"]
    is_subordinate = any(tok.dep_ in ("mark", "advcl") for tok in doc)

    return {
        "subject": subjects,
        "main_verb": main_verb,
        "direct_object": direct_objects,
        "prepositional_objects": prep_objects,
        "verb_tense": verb_tense,
        "is_subordinate": is_subordinate,
        "named_entities": named_entities,
        "pronouns": pronouns,
    }


def extract_lexical_cues(clause_text: str) -> dict:
    """Extract surface lexical cues relevant to temporal, spatial, causal, and goal shifts."""
    nlp = _load_nlp()
    doc = nlp(clause_text)
    lower = clause_text.lower()

    temporal = [m for m in TEMPORAL_MARKERS if re.search(rf"\b{re.escape(m)}\b", lower)]
    motion = sorted({tok.lemma_.lower() for tok in doc if tok.pos_ == "VERB" and tok.lemma_.lower() in MOTION_VERBS})
    spatial_preps = sorted({tok.text.lower() for tok in doc if tok.text.lower() in SPATIAL_PREPS})
    causal = [c for c in CAUSAL_CONNECTIVES if re.search(rf"\b{re.escape(c)}\b", lower)]
    purpose = [p.strip() for p in PURPOSE_MARKERS if p in lower]
    has_dialogue = ('"' in clause_text) or ("'" in clause_text and "said" in lower)

    return {
        "temporal_markers": temporal,
        "motion_verbs": motion,
        "spatial_prepositions": spatial_preps,
        "causal_connectives": causal,
        "purpose_markers": purpose,
        "has_dialogue": has_dialogue,
    }


def extract_all_grammar(clause_text: str) -> dict:
    """Run both deterministic grammar extractors once per clause (thread-safe)."""
    with _SPACY_LOCK:
        return {
            **parse_clause_grammar(clause_text),
            **extract_lexical_cues(clause_text),
        }


DIMENSION_GRAMMAR_FIELDS = {
    "CharacterNew": ["subject", "named_entities", "pronouns", "has_dialogue"],
    "ObjectNew": ["main_verb", "direct_object", "prepositional_objects", "pronouns"],
    "SpaceNew": ["main_verb", "motion_verbs", "spatial_prepositions", "prepositional_objects"],
    "Time": ["verb_tense", "is_subordinate", "temporal_markers"],
    "Cause": ["main_verb", "is_subordinate", "causal_connectives"],
    "Goal": ["main_verb", "purpose_markers", "has_dialogue"],
}


def filter_grammar_for_dimension(all_grammar: dict, dimension: str) -> dict:
    """Return only the grammatical fields relevant to a specific specialist agent."""
    fields = DIMENSION_GRAMMAR_FIELDS[dimension]
    return {k: all_grammar[k] for k in fields}
