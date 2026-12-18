# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Hume Audio Decisions API in the Generic Assistant: the session's questions about the user's audio on each turn.

With ``HUME_API_KEY`` set, Pipecat's ``PerceptionReader`` sends Hume each user turn's speech with the session's
questions, a preset from ``hume_audio_decision_presets.yaml`` or the user's own, and the user aggregator writes the
answers at the head of the user's message, such as ``([noise value=0.85]) my account number is 4417``. A noul answer
below the session's threshold is left out. Choice and score answers always reach the LLM, since Pipecat's readings do
not carry Hume's ``confidence``.
"""

from pathlib import Path

from loguru import logger
from pipecat.classifiers.base_classifier import ChoiceQuestion, ClassifierQuestion, ScoreQuestion, YesNoQuestion
from pipecat.classifiers.hume.audio_decisions.classifier import HumeAudioClassifier
from pipecat.expressive.perception import PerceptionSignal, format_perception
from pipecat.expressive.policy import ExpressionPolicy
from pipecat.expressive.processors.perception_reader import PerceptionQuestion, PerceptionReader, PerceptionSource
from pipecat.frames.frames import Frame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from nemotron_voice_agent.core.hume_audio_decisions import (
    AudioChoice,
    Question,
    example_audio_presets,
    read_audio_choice,
    validate_audio_choice,
)

# Pipecat's HumeAudioClassifier sends a noul question's criteria.
AUDIO_PRESETS = example_audio_presets(Path(__file__).parent, noul_criteria=True)

# The history summarizer's own system instruction. With Hume on, the prompt is the LLM's system instruction, which a
# summary request would otherwise inherit, along with its reply-length limits.
# Every session's guidance ends with this, the preset's or the user's own: the LLM otherwise speaks of the readings,
# such as "the RCS reading you provided", which the user never sees.
SPOKEN_GUIDANCE = (
    "The readings come from listening to the user's voice, so you can hear how the user sounds. Speak of it as someone "
    'listening, such as "you sound" or "I can hear". Never say that you cannot hear the user, and never mention '
    "readings, messages, RCS, or values to the user."
)

SUMMARY_SYSTEM_INSTRUCTION = "You summarize conversations. Follow the instructions in the user's message."


class ClippedHumeAudioClassifier(HumeAudioClassifier):
    """A ``HumeAudioClassifier`` that hears at most the last ``clip_seconds`` of each turn."""

    def __init__(self, *, clip_seconds: float | None, **kwargs):
        """Hear at most ``clip_seconds``, or up to Hume's limit for None, and build the classifier from ``kwargs``."""
        self._clip_seconds = clip_seconds  # first: the base class may read the clip lengths while it starts
        super().__init__(**kwargs)

    @property
    def max_audio_secs(self) -> float:
        """The preset's clip, or Hume's limit."""
        return self._clip_seconds or super().max_audio_secs

    @property
    def preferred_audio_secs(self) -> float:
        """Hume's preferred length, within the clip."""
        return min(super().preferred_audio_secs, self.max_audio_secs)


class NoulThresholdFilter(FrameProcessor):
    """Leaves the noul answers below the threshold out of each transcription's reading, and logs every answer."""

    def __init__(self, *, noul_names: set[str], threshold: float, **kwargs):
        """Filter the signals named ``noul_names`` at ``threshold``."""
        super().__init__(**kwargs)
        self._noul_names = noul_names
        self._threshold = threshold
        # The reader sets one reading on each transcription of a turn, so the filter logs a reading once.
        self._logged_reading: list[PerceptionSignal] | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Drop unclear noul signals from a transcription's perception, then pass every frame on."""
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and frame.perception:
            unclear = {
                signal.name
                for signal in frame.perception
                if signal.name in self._noul_names and (signal.value or 0.0) < self._threshold
            }
            if frame.perception is not self._logged_reading:
                self._logged_reading = frame.perception
                left_out = f", left out below {self._threshold:g}: {', '.join(sorted(unclear))}" if unclear else ""
                logger.info(f"Hume: {format_perception(frame.perception)}{left_out}")
            frame.perception = [signal for signal in frame.perception if signal.name not in unclear] or None
        await self.push_frame(frame, direction)


def _classifier_question(question: Question) -> ClassifierQuestion:
    if question["type"] == "choice":
        options = {option["name"]: option.get("description") for option in question["criteria"]}
        return ChoiceQuestion(instructions=question["instructions"], options=options)
    if question["type"] == "score":
        return ScoreQuestion(instructions=question["instructions"], levels=list(question["criteria"]))
    criteria = question.get("criteria") or {}
    return YesNoQuestion(instructions=question["instructions"], yes=criteria.get("true"), no=criteria.get("false"))


def _description(question: Question, threshold: float) -> str:
    """How the LLM reads the question's signal."""
    if question["type"] == "choice":
        return f'Answers "{question["instructions"]}": the likeliest options, each with its share of listeners.'
    if question["type"] == "score":
        levels = ", ".join(f"{index} {level}" for index, level in enumerate(question["criteria"]))
        return f'Answers "{question["instructions"]}": the mean level listeners would pick, from {levels}.'
    return (
        f'The share of listeners who would answer yes to "{question["instructions"]}", from 0 to 1. It appears only '
        f"at {threshold:g} or above."
    )


def session_audio_choice(raw: object, api_key: str) -> AudioChoice | None:
    """Return the session's Hume settings, the default preset's without a choice, or None for no audio decisions.

    The choice is validated again here: a WebRTC offer's request data reaches the bot without the server's checks.

    Raises:
        ValueError: The choice does not fit Hume's limits.
    """
    if not api_key:
        return None
    choice = validate_audio_choice(raw, AUDIO_PRESETS, noul_criteria=True) if raw is not None else None
    return read_audio_choice(choice, AUDIO_PRESETS, True)


def create_hume_processors(choice: AudioChoice, api_key: str) -> list[FrameProcessor]:
    """Return the processors that ask Hume the session's questions, for between the STT and the user aggregator."""
    questions = {
        name: PerceptionQuestion(
            question=_classifier_question(question), description=_description(question, choice.threshold)
        )
        for name, question in choice.questions.items()
    }
    classifier = ClippedHumeAudioClassifier(clip_seconds=choice.clip_seconds, api_key=api_key)
    noul_names = {name for name, question in choice.questions.items() if question["type"] == "noul"}
    return [
        PerceptionReader(sources=[PerceptionSource(classifier=classifier, questions=questions)]),
        NoulThresholdFilter(noul_names=noul_names, threshold=choice.threshold),
    ]


def hume_expression_policy(choice: AudioChoice) -> ExpressionPolicy:
    """Return the policy whose guidance tells the LLM how to act on the session's answers."""
    return ExpressionPolicy(guidance=[*([choice.guidance] if choice.guidance else []), SPOKEN_GUIDANCE])
