# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Questions for the Hume Audio Decisions API, in Hume's own format, and the presets that offer them.

Both frameworks' Generic Assistants ask Hume questions about the user's audio on each turn. This module checks the
questions against Hume's limits, loads an example's presets, and validates the session's choice, so a question from
Hume's documentation can be pasted as is: `{"type": ..., "instructions": ..., "criteria": ...}`.
"""

from __future__ import annotations

import functools
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

MAX_CLIP_SECONDS = 300.0  # Hume takes 1 second to 5 minutes per request, so a longer clip sends its last 5 minutes
MIN_CLIP_SECONDS = 1.0  # Hume rejects shorter audio
WAIT_LIMIT_SECONDS = 1.5  # how long after the user stops speaking the reply waits for the answer
# Only clear answers reach the LLM. Hume recommends no cut-offs, so each session sets its own, starting from the
# preset's or these: a noul answer at or above this share of raters saying yes,
DEFAULT_THRESHOLD = 0.6
# and a choice or score answer at or above this rater agreement, Hume's `confidence`. Hume's example of a clear lead,
# 54% against 39% of three options, has a confidence of 0.31.
DEFAULT_AGREEMENT = 0.3

MODELS = ("hume", "none")
# The file, beside an example's module, that holds the example's presets under `audio_decision_presets`.
PRESETS_FILE_NAME = "hume_audio_decision_presets.yaml"
PRIMITIVES = ("noul", "choice", "score")  # the question types that both frameworks' Hume clients send

# Hume's limits, from https://dev.hume.ai/audio-decisions/docs/limits-and-errors.
MAX_QUESTIONS = 20  # noul, choice, and score questions together
MAX_INSTRUCTIONS_CHARS = 500
MAX_CONTEXT_CHARS = 1000
MAX_NOUL_CRITERION_CHARS = 300
CHOICE_OPTIONS = (2, 20)
MAX_OPTION_NAME_CHARS = 50
MAX_OPTION_DESCRIPTION_CHARS = 100  # ours, not Hume's: an option is a short label
SCORE_LEVELS = (2, 10)
MAX_LEVEL_CHARS = 150
MAX_QUESTION_TEXT_CHARS = 2000  # a question's instructions and criteria together
MAX_GUIDANCE_CHARS = 2000  # ours, not Hume's: it goes into the LLM's prompt
MAX_QUESTION_ID_CHARS = 40  # ours, not Hume's
# Stricter than Hume, which takes any ID: the ID names the answer the LLM reads.
QUESTION_ID = re.compile(rf"[a-z][a-z0-9_]{{0,{MAX_QUESTION_ID_CHARS - 1}}}")
# The most that a valid choice takes in a request body, for a server's body limit: every text at its limit, at 6 bytes
# a character (a JSON `\u` escape), and 64 bytes for the JSON around each question and option.
MAX_CHOICE_BYTES = 6 * (
    MAX_QUESTIONS * (MAX_QUESTION_ID_CHARS + MAX_QUESTION_TEXT_CHARS) + MAX_CONTEXT_CHARS + MAX_GUIDANCE_CHARS
) + 64 * (MAX_QUESTIONS * (1 + CHOICE_OPTIONS[1]) + 1)

Question = dict[str, Any]


@dataclass(frozen=True)
class AudioPreset:
    """A preset of the slot: questions for Hume, and how the reply acts on the answers."""

    id: str
    name: str
    tag: str  # labels the clear answers in front of a user message, such as "Emotion" in "[Emotion: sadness 99%] ..."
    clip_seconds: float | None  # Hume hears only the last this many seconds of each turn. None for the whole turn
    threshold: float  # a noul answer reaches the LLM at or above this share of raters saying yes
    agreement: float  # a choice or score answer reaches the LLM at or above this confidence
    context: str  # what Hume reads about the recording along with each question
    questions: dict[str, Question]  # question ID -> question in Hume's format. Empty for a preset that starts blank
    guidance: str


@dataclass(frozen=True)
class AudioChoice:
    """The session's Hume settings, which the user may have edited from the preset's."""

    preset: AudioPreset
    clip_seconds: float | None
    threshold: float
    agreement: float
    context: str
    questions: dict[str, Question]
    guidance: str

    @classmethod
    def of(cls, preset: AudioPreset) -> AudioChoice:
        """Return the preset's own settings."""
        return cls(
            preset,
            preset.clip_seconds,
            preset.threshold,
            preset.agreement,
            preset.context,
            preset.questions,
            preset.guidance,
        )


def _text(raw: object, limit: int, what: str) -> str:
    if not isinstance(raw, str) or not raw.strip() or len(raw.strip()) > limit:
        raise ValueError(f"{what} must be text of 1 to {limit} characters")
    return raw.strip()


def _distinct(values: list[str], what: str) -> list[str]:
    if len(set(values)) != len(values):
        raise ValueError(f"{what} must be distinct")
    return values


def _count(raw: object, bounds: tuple[int, int], what: str) -> list[Any]:
    if not isinstance(raw, list) or not bounds[0] <= len(raw) <= bounds[1]:
        raise ValueError(f"{what} must number {bounds[0]} to {bounds[1]}")
    return raw


def _noul_criteria(question_id: str, raw: object) -> dict[str, str]:
    """Return what counts as yes (`true`) and as no (`false`), each optional. Empty for none."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or set(raw) - {"true", "false"}:
        raise ValueError(f"the criteria of {question_id!r} must have only `true` and `false`")
    criteria = {}
    for key in ("true", "false"):
        value = raw.get(key)
        if isinstance(value, str) and not value.strip():
            continue  # an empty criterion is no criterion
        if value is not None:
            criteria[key] = _text(value, MAX_NOUL_CRITERION_CHARS, f"the {key} criterion of {question_id!r}")
    return criteria


def _question_text(question: Question) -> int:
    criteria = question.get("criteria") or []
    if isinstance(criteria, Mapping):
        texts = list(criteria.values())
    else:
        texts = [part for item in criteria for part in (item.values() if isinstance(item, Mapping) else [item])]
    return len(question["instructions"]) + sum(map(len, texts))


def question(question_id: str, raw: object, *, noul_criteria: bool) -> Question:
    """Return a question in Hume's format, trimmed.

    Args:
        question_id: The question's ID, named in errors.
        raw: The question in Hume's format.
        noul_criteria: Whether the framework's Hume client sends a noul question's criteria. Without it, they are
            dropped.

    Raises:
        ValueError: The question does not fit Hume's limits, or the framework's Hume client cannot send it.
    """
    if not isinstance(raw, Mapping):
        raise ValueError(f"question {question_id!r} must be an object")
    kind = raw.get("type")
    if kind not in PRIMITIVES:
        raise ValueError(f"question {question_id!r} must have a type of {', '.join(PRIMITIVES)}")
    instructions = _text(raw.get("instructions"), MAX_INSTRUCTIONS_CHARS, f"the instructions of {question_id!r}")
    if kind == "noul":
        criteria = _noul_criteria(question_id, raw.get("criteria")) if noul_criteria else {}
        result: Question = {"type": kind, "instructions": instructions} | ({"criteria": criteria} if criteria else {})
    elif kind == "choice":
        options = []
        for option in _count(raw.get("criteria"), CHOICE_OPTIONS, f"the options of {question_id!r}"):
            option = option if isinstance(option, Mapping) else {}
            name = _text(option.get("name"), MAX_OPTION_NAME_CHARS, f"an option name of {question_id!r}")
            description = option.get("description", "")  # only a missing one is empty, not `0`, `false`, or `[]`
            if not isinstance(description, str):
                raise ValueError(f"the description of {name!r} must be text")
            options.append(
                {"name": name}
                | (
                    {"description": _text(description, MAX_OPTION_DESCRIPTION_CHARS, f"the description of {name!r}")}
                    if description.strip()
                    else {}
                )
            )
        _distinct([option["name"] for option in options], f"the option names of {question_id!r}")
        result = {"type": kind, "instructions": instructions, "criteria": options}
    else:
        levels = [
            _text(level, MAX_LEVEL_CHARS, f"a level of {question_id!r}")
            for level in _count(raw.get("criteria"), SCORE_LEVELS, f"the levels of {question_id!r}")
        ]
        result = {
            "type": kind,
            "instructions": instructions,
            "criteria": _distinct(levels, f"the levels of {question_id!r}"),
        }
    if _question_text(result) > MAX_QUESTION_TEXT_CHARS:
        raise ValueError(
            f"question {question_id!r} must have at most {MAX_QUESTION_TEXT_CHARS} characters of instructions and "
            "criteria together"
        )
    return result


def questions(raw: object, *, noul_criteria: bool) -> dict[str, Question]:
    """Return the questions in Hume's format, keyed by ID.

    Raises:
        ValueError: There are none or too many, or an ID or a question is not usable.
    """
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("Hume needs at least one question")
    if len(raw) > MAX_QUESTIONS:
        raise ValueError(f"Hume answers at most {MAX_QUESTIONS} questions")
    for question_id in raw:
        if not isinstance(question_id, str) or not QUESTION_ID.fullmatch(question_id):
            raise ValueError(
                f"question ID {question_id!r} must start with a lowercase letter and use only a-z, 0-9 and _, "
                f"up to {MAX_QUESTION_ID_CHARS} characters"
            )
    return {
        question_id: question(question_id, entry, noul_criteria=noul_criteria) for question_id, entry in raw.items()
    }


def context(raw: object) -> str:
    """Return the request's context, trimmed. Empty for none.

    Raises:
        ValueError: The context is not text, or is longer than Hume takes.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ""
    return _text(raw, MAX_CONTEXT_CHARS, "the context")


def guidance(raw: object) -> str:
    """Return how the reply acts on the answers, trimmed. Empty for none.

    Raises:
        ValueError: The guidance is not text, or is longer than `MAX_GUIDANCE_CHARS`.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ""
    return _text(raw, MAX_GUIDANCE_CHARS, "the guidance")


def clip_seconds(raw: object) -> float | None:
    """Return how many seconds at the end of each turn Hume hears, or None for the whole turn.

    Raises:
        ValueError: The value is not a number from `MIN_CLIP_SECONDS` to `MAX_CLIP_SECONDS`.
    """
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not MIN_CLIP_SECONDS <= raw <= MAX_CLIP_SECONDS:
        raise ValueError(
            f"the clip must be {MIN_CLIP_SECONDS:g} to {MAX_CLIP_SECONDS:g} seconds, or null for the whole turn"
        )
    return float(raw)


def cut_off(raw: object, what: str) -> float:
    """Return a cut-off for answers to reach the LLM: the noul `threshold` or the choice and score `agreement`.

    Raises:
        ValueError: The value is not a number from 0 to 1.
    """
    if isinstance(raw, bool) or not isinstance(raw, int | float) or not 0 <= raw <= 1:
        raise ValueError(f"the {what} must be a number from 0 to 1")
    return float(raw)


def load_audio_presets(path: Path, *, noul_criteria: bool) -> dict[str, AudioPreset]:
    """Return the presets under `audio_decision_presets` in a YAML file, in file order. The first is the default."""
    raw = yaml.safe_load(path.read_text())["audio_decision_presets"]
    return {
        preset_id: AudioPreset(
            id=preset_id,
            name=entry["name"],
            tag=entry.get("tag", entry["name"]),
            clip_seconds=clip_seconds(entry.get("clip_seconds")),
            threshold=cut_off(entry.get("threshold", DEFAULT_THRESHOLD), "threshold"),
            agreement=cut_off(entry.get("agreement", DEFAULT_AGREEMENT), "agreement"),
            context=context(entry.get("context")),
            # A session needs a question, but a preset may start without one for the user to add.
            questions=questions(entry["questions"], noul_criteria=noul_criteria) if entry.get("questions") else {},
            guidance=guidance(entry.get("guidance")),
        )
        for preset_id, entry in raw.items()
    }


@functools.cache
def example_audio_presets(example_dir: Path, *, noul_criteria: bool) -> dict[str, AudioPreset]:
    """Return the presets of the example in `example_dir`. Empty for an example without a presets file."""
    path = example_dir / PRESETS_FILE_NAME
    return load_audio_presets(path, noul_criteria=noul_criteria) if path.is_file() else {}


def audio_preset_catalog(presets: Mapping[str, AudioPreset]) -> list[dict[str, Any]]:
    """Return what a UI needs to offer the presets. The first is the default."""
    return [
        {
            "id": preset.id,
            "name": preset.name,
            "clip_seconds": preset.clip_seconds,
            "threshold": preset.threshold,
            "agreement": preset.agreement,
            "context": preset.context,
            "guidance": preset.guidance,
            "questions": preset.questions,
            "default": index == 0,
        }
        for index, preset in enumerate(presets.values())
    ]


def validate_audio_choice(raw: object, presets: Mapping[str, AudioPreset], *, noul_criteria: bool) -> dict[str, Any]:
    """Return the session's choice, validated, for the agent to read with `read_audio_choice`.

    Args:
        raw: `{"model": "none"}`, or `{"model": "hume", "preset": ..., "clip_seconds": ..., "threshold": ...,
            "agreement": ..., "context": ..., "questions": {...}, "guidance": ...}` with the questions in Hume's
            format. Without `clip_seconds`, `threshold`, or `agreement`, the preset's own.
        presets: The example's presets.
        noul_criteria: Whether the framework's Hume client sends a noul question's criteria.

    Raises:
        ValueError: A field has the wrong type or value. The message says why, for the UI.
    """
    if not isinstance(raw, Mapping) or raw.get("model") not in MODELS:
        raise ValueError(f"the Audio Decisions model must be one of {', '.join(MODELS)}")
    if raw["model"] == "none":
        return {"model": "none"}
    if not isinstance(raw.get("preset"), str) or raw["preset"] not in presets:
        raise ValueError(f"the Audio Decisions preset must be one of {', '.join(presets)}")
    preset = presets[raw["preset"]]
    return {
        "model": "hume",
        "preset": preset.id,
        "clip_seconds": clip_seconds(raw.get("clip_seconds", preset.clip_seconds)),
        "threshold": cut_off(raw.get("threshold", preset.threshold), "threshold"),
        "agreement": cut_off(raw.get("agreement", preset.agreement), "agreement"),
        "context": context(raw.get("context")),
        "questions": questions(raw.get("questions"), noul_criteria=noul_criteria),
        "guidance": guidance(raw.get("guidance")),
    }


def read_audio_choice(choice: object, presets: Mapping[str, AudioPreset], hume_available: bool) -> AudioChoice | None:
    """Return the session's choice from `validate_audio_choice`'s output, or None for no audio decisions.

    Without a choice, as on a phone call or from an API client, Hume asks the default preset's questions when it is
    available.
    """
    if not isinstance(choice, Mapping):
        return AudioChoice.of(next(iter(presets.values()))) if hume_available and presets else None
    if choice.get("model") != "hume" or choice.get("preset") not in presets:
        return None
    preset = presets[choice["preset"]]
    return AudioChoice(
        preset,
        choice.get("clip_seconds", preset.clip_seconds),
        choice.get("threshold", preset.threshold),
        choice.get("agreement", preset.agreement),
        choice.get("context", ""),
        choice["questions"],
        choice.get("guidance", ""),
    )


def hume_api_key(env: Mapping[str, str] = os.environ) -> str:
    """Return `HUME_API_KEY`, or an empty string when it is unset or blank."""
    return env.get("HUME_API_KEY", "").strip()
