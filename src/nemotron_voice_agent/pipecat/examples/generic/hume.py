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
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame

from nemotron_voice_agent.core.hume_audio_decisions import (
    WAIT_LIMIT_SECONDS,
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

# The RTVI server message that shows each turn's answers in the browser's transcript.
ANSWERS_MESSAGE_TYPE = "hume-audio-decisions"
SHOWN_YES_NO_ANSWERS = 2  # the transcript shows the highest yes/no answers, then every choice and score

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


def shown_answers(reading: list[PerceptionSignal], questions: dict[str, Question]) -> list[dict[str, str]]:
    """Return what the browser's transcript shows of a reading: the highest yes/no answers, then each choice and score.

    As LiveKit's transcript shows them, such as ``anger 71%``, ``tone warm 54%``, and ``naturalness 2.9 of 4``.
    """
    signals = {signal.name: signal for signal in reading if signal.name in questions}
    yes_no = sorted(
        (signal for name, signal in signals.items() if questions[name]["type"] == "noul"),
        key=lambda signal: signal.value or 0.0,
        reverse=True,
    )[:SHOWN_YES_NO_ANSWERS]
    shown = [{"name": signal.name, "value": f"{signal.value or 0.0:.0%}"} for signal in yes_no]
    for name, signal in signals.items():
        kind = questions[name]["type"]
        if kind == "choice" and signal.labels:
            label, share = signal.labels[0]
            shown.append({"name": name, "value": f"{label} {share:.0%}"})
        elif kind == "score" and signal.value is not None:
            shown.append({"name": name, "value": f"{signal.value:.1f} of {len(questions[name]['criteria']) - 1}"})
    return shown


class NoulThresholdFilter(FrameProcessor):
    """Leaves the noul answers below the threshold out of each transcription's reading.

    It also logs every answer of each turn, and sends the browser what its transcript shows of them, whether or not they
    reach the LLM.
    """

    def __init__(self, *, questions: dict[str, Question], threshold: float, **kwargs):
        """Filter the noul answers to ``questions`` at ``threshold``."""
        super().__init__(**kwargs)
        self._questions = questions
        self._noul_names = {name for name, question in questions.items() if question["type"] == "noul"}
        self._threshold = threshold
        # The reader gives each transcription of a turn its own list of the same answers, so the filter reports
        # a turn once by those answers' identity. Holding them keeps a later turn's answers from reusing their ids.
        self._reported_reading: list[PerceptionSignal] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Drop unclear noul signals from a transcription's perception, then pass every frame on."""
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and frame.perception:
            unclear = {
                signal.name
                for signal in frame.perception
                if signal.name in self._noul_names and (signal.value or 0.0) < self._threshold
            }
            if not self._is_reported(frame.perception):
                self._reported_reading = list(frame.perception)
                left_out = f", left out below {self._threshold:g}: {', '.join(sorted(unclear))}" if unclear else ""
                logger.info(f"Hume: {format_perception(frame.perception)}{left_out}")
                if answers := shown_answers(frame.perception, self._questions):
                    message = {"type": ANSWERS_MESSAGE_TYPE, "answers": answers}
                    await self.push_frame(RTVIServerMessageFrame(data=message), FrameDirection.DOWNSTREAM)
            frame.perception = [signal for signal in frame.perception if signal.name not in unclear] or None
        await self.push_frame(frame, direction)

    def _is_reported(self, reading: list[PerceptionSignal]) -> bool:
        """Whether this reading's answers are the ones last reported."""
        reported = self._reported_reading
        return len(reading) == len(reported) and all(new is old for new, old in zip(reading, reported, strict=True))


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
    return [
        PerceptionReader(
            sources=[PerceptionSource(classifier=classifier, questions=questions, timeout=WAIT_LIMIT_SECONDS)]
        ),
        NoulThresholdFilter(questions=choice.questions, threshold=choice.threshold),
    ]


def hume_expression_policy(choice: AudioChoice) -> ExpressionPolicy:
    """Return the policy whose guidance tells the LLM how to act on the session's answers."""
    return ExpressionPolicy(guidance=[*([choice.guidance] if choice.guidance else []), SPOKEN_GUIDANCE])
