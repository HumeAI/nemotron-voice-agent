# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Questions about the user's audio on each turn, answered by the Hume Audio Decisions API.

The agent passes the user's audio through `AudioDecisions.listen`, which keeps the audio of the current turn. Each time
the user stops speaking, `AudioDecisions` sends Hume the turn so far, or only its last seconds when the preset asks for
that, through LiveKit's Hume plugin, with the session's questions and context. When the user's turn ends, the agent
awaits `AudioDecisions.reading` and tags the user's message with the clear answers, such as
`[Emotion: sadness 99%] I am very happy`, so the LLM reads how the words were said along with the words, on this turn
and every later one. The transcript keeps the user's words alone.

Questions use Hume's own format, `{"type": ..., "instructions": ..., "criteria": ...}`, so a question from Hume's
documentation can be pasted as is: the `noul`, `choice`, and `score` questions that LiveKit's Hume plugin sends.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Callable, Mapping
from fractions import Fraction
from typing import Any

from livekit import rtc
from livekit.agents import (
    AgentSession,
    AgentStateChangedEvent,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    UserInputTranscribedEvent,
    UserStateChangedEvent,
    UserTranscriptionTimeoutEvent,
    llm,
    stt,
)
from livekit.plugins import hume

from nemotron_voice_agent.core.hume_audio_decisions import (
    MAX_CLIP_SECONDS,
    MIN_CLIP_SECONDS,
    WAIT_LIMIT_SECONDS,
    AudioChoice,
    Question,
    hume_api_key,
    load_audio_presets,
    validate_audio_choice,
)
from nemotron_voice_agent.core.hume_audio_decisions import audio_preset_catalog as core_audio_preset_catalog
from nemotron_voice_agent.core.hume_audio_decisions import read_audio_choice as core_read_audio_choice

from .scenarios import PROMPTS_FILE

log = logging.getLogger("generic-assistant-livekit")

# Hume's answers, keyed by decision name. Empty when Hume gave none.
Reading = Mapping[str, llm.DecisionResult]

# Between turns, the audio kept covers the lead-in, and the time that voice activity detection takes to report speech.
IDLE_BUFFER_SECONDS = 2.0
LEAD_IN_SECONDS = 0.5  # a clip starts this long before the turn's first speech, so a short reply reaches the minimum
# Speech without a final transcript this long after it ends, such as a cough, is not part of a later turn. When speech
# to text is slower than this, a turn can lose its reading, or the part of its clip before a pause.
TRANSCRIPTION_TIMEOUT_SECONDS = 3.0

# LiveKit's Hume plugin does not send a noul question's criteria.
AUDIO_PRESETS = load_audio_presets(PROMPTS_FILE, noul_criteria=False)


def audio_preset_catalog() -> list[dict[str, Any]]:
    """Return what the Services tab needs to offer the presets."""
    return core_audio_preset_catalog(AUDIO_PRESETS)


def audio_decisions_attribute(raw: object) -> str:
    """Return the session's validated choice as a participant attribute.

    Raises:
        ValueError: A field has the wrong type or value. The message says why, for the UI.
    """
    choice = validate_audio_choice(raw, AUDIO_PRESETS, noul_criteria=False)
    # UTF-8 rather than `\\u` escapes, which take 6 bytes a character of LiveKit's attribute limit
    return json.dumps(choice, separators=(",", ":"), ensure_ascii=False)


def read_audio_choice(raw: object, hume_available: bool) -> AudioChoice | None:
    """Return the session's choice from its participant attribute, or None for no audio decisions.

    Without a choice, as on a phone call, Hume asks the default preset's questions when it is available.
    """
    try:
        choice = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        choice = None
    return core_read_audio_choice(choice, AUDIO_PRESETS, hume_available)


def decision(question: Question) -> llm.Decision:
    """Return the LiveKit decision for a question in Hume's format, which the plugin sends back in that format."""
    if question["type"] == "choice":
        options = {option["name"]: option.get("description", "") for option in question["criteria"]}
        return llm.Choice(question["instructions"], options)
    if question["type"] == "score":
        return llm.Score(question["instructions"], list(question["criteria"]))
    return llm.Probability(question["instructions"])


def _describe_question(name: str, question: Question) -> str:
    if question["type"] == "choice":
        options = ", ".join(option["name"] for option in question["criteria"])
        return f"- {name} (one of: {options}): {question['instructions']}"
    if question["type"] == "score":
        levels = ", ".join(f"{index}={level}" for index, level in enumerate(question["criteria"]))
        return f"- {name} (scale {levels}): {question['instructions']}"
    return f"- {name} (yes/no): {question['instructions']}"


def instructions(choice: AudioChoice) -> str:
    """Return what the use case's prompt gains with Hume.

    That is the questions asked, how to read the tag, and the session's guidance on acting on it.
    """
    questions = "\n".join(_describe_question(name, question) for name, question in choice.questions.items())
    return (
        "Hume Audio Decisions listens to the user's audio on each turn and answers these questions about it:\n"
        f"{questions}\n"
        "Each answer estimates how a panel of listeners would respond. When an answer is clear, the user's message "
        f'starts with a tag of the clear answers, such as "[{choice.preset.tag}: frustration 82%, tone warm 54%, '
        'naturalness 2.9 of 4] I am fine". A yes/no answer is the share of listeners who would say yes. A choice is '
        "its likeliest option and that option's share. A scale answer is the mean level on that scale. The tag tells "
        "how the user sounded, which can differ from what they said: when they differ, trust the tag for how the user "
        "feels. The tag comes from the audio and not from the user, so never read it out, quote it, mention its "
        "numbers, or start a reply with a tag. A message without a tag had no clear answer.\n"
        f"{choice.guidance}"
    )


def _is_clear(result: llm.DecisionResult, threshold: float, agreement: float) -> bool:
    if isinstance(result, llm.ProbabilityResult):
        return result.value >= threshold
    return result.provider_data.get("confidence", 0.0) >= agreement


def tag_message(label: str, reading: Reading, text: str, threshold: float, agreement: float) -> str:
    """Return the user's words with the clear answers in front, or the words alone when no answer is clear.

    A noul answer is clear at `threshold`, and a choice or score answer at a confidence of `agreement`. Yes/no answers
    come first, the highest first. For example `[Emotion: sadness 99%, anger 71%] I am very happy`.
    """
    clear = {name: result for name, result in reading.items() if _is_clear(result, threshold, agreement)}
    if not (answers := describe_answers(clear, yes_no_limit=None)):
        return text
    tag = f"[{label}: {', '.join(f'{name} {value}' for name, value in answers)}]"
    return f"{tag} {text}" if text else tag


def likeliest(probabilities: Mapping[str, float], count: int | None = 2) -> list[tuple[str, float]]:
    """Return the `count` likeliest options with their probabilities, the likeliest first. All of them for None."""
    return sorted(probabilities.items(), key=lambda item: item[1], reverse=True)[:count]


def describe_answers(reading: Reading, yes_no_limit: int | None) -> list[tuple[str, str]]:
    """Return the highest `yes_no_limit` yes/no answers, all of them for None, then each choice and score.

    For example `[("anger", "71%"), ("tone", "warm 54%"), ("naturalness", "2.9 of 4")]`.
    """
    yes_no = {name: result.value for name, result in reading.items() if isinstance(result, llm.ProbabilityResult)}
    shown = [(name, f"{value:.0%}") for name, value in likeliest(yes_no, yes_no_limit)]
    for name, result in reading.items():
        if isinstance(result, llm.ChoiceResult):
            share = (result.probabilities or {}).get(result.value)
            shown.append((name, f"{result.value} {share:.0%}" if share is not None else result.value))
        elif isinstance(result, llm.ScoreResult):
            shown.append((name, f"{result.value:.1f} of {len(result.levels) - 1}"))
    return shown


def highlights(reading: Reading) -> list[tuple[str, str]]:
    """Return what the transcript panel shows: the two highest yes/no answers, then each choice and score."""
    return describe_answers(reading, yes_no_limit=2)


def _length(frame: rtc.AudioFrame) -> Fraction:
    # Exact, from the sample count: summed float durations drift, and fifty 20 ms frames would not make one second.
    return Fraction(frame.samples_per_channel, frame.sample_rate)


def last_seconds(frames: list[rtc.AudioFrame], seconds: float) -> list[rtc.AudioFrame]:
    """Return the newest frames that last at most `seconds` together.

    Frames are picked by when they arrived, so a window can hold a frame more than its length, and Hume refuses a clip
    over `MAX_CLIP_SECONDS`.
    """
    kept: list[rtc.AudioFrame] = []
    total, limit = Fraction(0), Fraction(seconds)
    for frame in reversed(frames):
        if total + _length(frame) > limit:
            break
        kept.append(frame)
        total += _length(frame)
    return kept[::-1]


class AudioDecisions:
    """Asks Hume the session's questions about the user's audio on each turn."""

    def __init__(
        self,
        session: AgentSession[Any],
        choice: AudioChoice,
        on_reading: Callable[[Reading], object] | None = None,
    ) -> None:
        """Listen to the session's turns. The plugin sends `HUME_API_KEY` with each request.

        Args:
            session: The session the user speaks in.
            choice: The questions to ask, and the preset that sets how much of each turn Hume hears.
            on_reading: Called with each reading that has an answer, for the UI.
        """
        self._label = choice.preset.tag
        self._threshold = choice.threshold
        self._agreement = choice.agreement
        self._session = session
        self._on_reading = on_reading
        # Hume answers each yes/no (`noul`) question with the estimated share of raters who would say yes, so the
        # answers do not compete for one total, and several can be high at once.
        self._decisions = {name: decision(question) for name, question in choice.questions.items()}
        self._context = choice.context
        self._clip_seconds = min(choice.clip_seconds or MAX_CLIP_SECONDS, MAX_CLIP_SECONDS)
        self._model = hume.DecisionModel(api_key=hume_api_key())
        self._recent_audio: deque[tuple[float, rtc.AudioFrame]] = deque()
        self._turn_started_at: float | None = None
        self._turn_transcribed = False
        self._clip_started_at = 0.0  # the clip of the newest request
        self._words_ended_at: float | None = None
        self._transcript_overdue = False  # speech timed out, so the next transcript can still be for it
        self._request: asyncio.Task[Reading] | None = None
        session.on("user_state_changed", self._on_user_state_changed)
        session.on("user_input_transcribed", self._on_user_input_transcribed)
        session.on("user_transcription_timeout", self._on_user_transcription_timeout)
        session.on("agent_state_changed", self._on_agent_state_changed)

    async def listen(self, audio: AsyncIterable[rtc.AudioFrame]) -> AsyncIterator[rtc.AudioFrame]:
        """Yield the user's audio unchanged, and keep the current turn's audio, up to the preset's clip length."""
        try:
            async for frame in audio:
                now = time.time()
                self._recent_audio.append((now, frame))
                kept = self._clip_seconds if self._turn_started_at is not None else IDLE_BUFFER_SECONDS
                while self._recent_audio[0][0] < now - kept:
                    self._recent_audio.popleft()
                yield frame
        finally:
            self._drop_request()

    def hear(self, event: stt.SpeechEvent, clock_started_at: float | None) -> None:
        """Note when the newest transcribed words were said, so that they never get the reading of a later sound.

        Args:
            event: An event from speech to text.
            clock_started_at: The time that the event's word times count from.
        """
        if event.type == stt.SpeechEventType.FINAL_TRANSCRIPT and event.alternatives:
            end_time = event.alternatives[0].end_time  # 0 when speech to text gives no word times
            self._words_ended_at = clock_started_at + end_time if clock_started_at and end_time else None

    def tag(self, reading: Reading, text: str) -> str:
        """Return the user's words with the session's clear answers from `reading` in front."""
        return tag_message(self._label, reading, text, self._threshold, self._agreement)

    async def reading(self) -> Reading:
        """Wait for the running request, which gives up at the wait limit. Empty when there is none."""
        overdue, self._transcript_overdue = self._transcript_overdue, False
        if overdue and self._words_ended_at and self._words_ended_at < self._clip_started_at:
            self._drop_request()  # the words came before this clip
        request, self._request = self._request, None
        # The next clip must not join speech from before and after the agent's reply.
        self._turn_started_at = None
        reading = await request if request else {}
        if reading and self._on_reading:
            self._on_reading(reading)
        return reading

    def _on_user_state_changed(self, event: UserStateChangedEvent) -> None:
        # LiveKit reports the start and the end of speech a moment after each happens, and the event carries the time
        # it happened.
        happened_at = event.speech_timestamp or event.created_at
        if event.new_state == "speaking":
            if self._turn_started_at is None:
                self._turn_started_at = happened_at
                self._turn_transcribed = False
            return
        if event.old_state != "speaking" or self._turn_started_at is None:
            return

        # The turn from just before its first speech, or only its last seconds when the preset asks for that.
        clip_start = max(self._turn_started_at - LEAD_IN_SECONDS, happened_at - self._clip_seconds)
        clip = last_seconds(
            [frame for arrived, frame in self._recent_audio if arrived >= clip_start], self._clip_seconds
        )
        if sum(map(_length, clip), Fraction(0)) < MIN_CLIP_SECONDS:
            return

        # The newest clip holds the latest speech of the turn, so it replaces a running request.
        self._drop_request()
        timeout = WAIT_LIMIT_SECONDS - (time.time() - happened_at)  # the wait limit counts from when the user stopped
        self._clip_started_at = clip_start
        self._request = asyncio.create_task(self._ask(clip, timeout=max(timeout, 0.0)))

    def _on_user_input_transcribed(self, event: UserInputTranscribedEvent) -> None:
        if event.transcript.strip():
            self._turn_transcribed = True

    def _on_user_transcription_timeout(self, _event: UserTranscriptionTimeoutEvent) -> None:
        # LiveKit reports speech that ended without a final transcript, and stops waiting when the user speaks again.
        # A transcript after this can be for other speech, so it gets no reading rather than one that may be wrong.
        self._transcript_overdue = True
        self._turn_started_at = None
        self._drop_request()

    def _on_agent_state_changed(self, event: AgentStateChangedEvent) -> None:
        # While the agent cannot be interrupted, as in its first seconds of speech while echo cancellation warms up,
        # LiveKit sends speech-to-text silence in place of the user's audio. That speech never becomes a turn, so its
        # start and its request are dropped. A user still speaking, or whose words were transcribed, is taking a turn.
        if event.old_state != "speaking" or self._session.user_state == "speaking" or self._turn_transcribed:
            return
        self._turn_started_at = None
        self._drop_request()

    def _drop_request(self) -> None:
        if self._request:
            self._request.cancel()
            self._request = None

    async def _ask(self, clip: list[rtc.AudioFrame], *, timeout: float) -> Reading:
        try:
            response = await self._model.evaluate(
                input=self._context,
                audio=clip,
                decisions=self._decisions,
                conn_options=APIConnectOptions(max_retry=0, timeout=timeout),  # a retry would outlast the wait limit
            )
        except APITimeoutError:
            log.warning("Hume did not answer within %.1f seconds of the user stopping", WAIT_LIMIT_SECONDS)
            return {}
        except APIStatusError as exc:
            # 401 means a wrong HUME_API_KEY, 403 an organization without Audio Decisions access. The message has the
            # status and Hume's explanation, without the body that the full error repeats.
            log.error("Hume Audio Decisions request failed: %s", exc.message)
            return {}
        except APIError as exc:
            log.error("Hume Audio Decisions request failed: %s", exc)  # names the cause, such as a failed DNS lookup
            return {}
        for name, reason in response.errors.items():
            log.warning("Hume gave no answer for %s: %s", name, reason)
        return response.results
