# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103, D107

import asyncio
import importlib
from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("livekit.plugins.hume")  # the plugins belong to the example's own environment

from livekit import rtc
from livekit.agents import stt

SAMPLE_RATE = 16000
FRAME_SECONDS = 0.02


class Clock:
    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now


class Session:
    """The part of an `AgentSession` that `AudioDecisions` uses: its events and the user's state."""

    def __init__(self):
        self.handlers = {}
        self.user_state = "listening"

    def on(self, event, handler):
        self.handlers[event] = handler

    def emit(self, event, **fields):
        if handler := self.handlers.get(event):
            handler(SimpleNamespace(**fields))


class Call:
    """A user on a call with a session. Speech and quiet pass on a simulated clock."""

    def __init__(self, module, clock, clip_seconds):
        self.clock = clock
        self.clock_started_at = clock.now - 5  # the session started before the first audio
        self.session = Session()
        self.clips = []  # the seconds of audio, and of sound in it, in each request to Hume
        preset = module.AUDIO_PRESETS["emotion"]
        choice = replace(module.AudioChoice.of(preset), clip_seconds=clip_seconds)
        self.decisions = module.AudioDecisions(self.session, choice)
        self.decisions._ask = self._ask
        self.audio = asyncio.Queue()
        self.listening = asyncio.create_task(self._listen())

    async def _ask(self, clip, *, timeout):
        sound = [frame for frame in clip if any(frame.data)]
        self.clips.append(tuple(round(len(frames) * FRAME_SECONDS, 1) for frames in (clip, sound)))
        return {"clip": len(self.clips)}  # says which clip it answers for

    async def _listen(self):
        async def frames():
            while (frame := await self.audio.get()) is not None:
                yield frame

        async for _ in self.decisions.listen(frames()):
            pass

    async def quiet(self, seconds, sample=b"\0\0"):
        samples = int(SAMPLE_RATE * FRAME_SECONDS)
        for _ in range(round(seconds / FRAME_SECONDS)):
            self.clock.now += FRAME_SECONDS
            self.audio.put_nowait(rtc.AudioFrame(sample * samples, SAMPLE_RATE, 1, samples))
            await asyncio.sleep(0)

    def _user_state(self, state):
        old, self.session.user_state = self.session.user_state, state
        now = self.clock.now
        self.session.emit("user_state_changed", old_state=old, new_state=state, speech_timestamp=now, created_at=now)

    def transcribed(self, transcript, *, is_final=True, words_ended_at=None):
        """Transcribe speech. The transcript counts `words_ended_at` from `clock_started_at`."""
        kind = stt.SpeechEventType.FINAL_TRANSCRIPT if is_final else stt.SpeechEventType.INTERIM_TRANSCRIPT
        end_time = words_ended_at - self.clock_started_at if words_ended_at else 0.0
        words = stt.SpeechData(language="en", text=transcript, end_time=end_time)
        self.decisions.hear(stt.SpeechEvent(type=kind, alternatives=[words]), self.clock_started_at)
        self.session.emit("user_input_transcribed", transcript=transcript, is_final=is_final)

    async def sound(self, seconds, transcript="", *, is_final=True):
        """Make a sound that voice activity detection takes for speech, transcribed as `transcript` if at all."""
        self._user_state("speaking")
        await self.quiet(seconds, sample=b"\1\0")
        if transcript:
            self.transcribed(transcript, is_final=is_final, words_ended_at=self.clock.now)
        self._user_state("listening")
        await asyncio.sleep(0)

    def transcription_times_out(self):
        self.session.emit("user_transcription_timeout")

    async def hang_up(self):
        self.audio.put_nowait(None)
        await self.listening


@pytest.fixture
def on_call(monkeypatch):
    module = importlib.import_module("nemotron_voice_agent.livekit.examples.generic_assistant.audio_decisions")
    monkeypatch.setenv("HUME_API_KEY", "key")
    clock = Clock()
    monkeypatch.setattr(module, "time", clock)

    def run(scenario, clip_seconds=None):
        async def main():
            call = Call(module, clock, clip_seconds)
            await call.quiet(1)
            await scenario(call)
            await call.hang_up()
            return call

        return asyncio.run(main())

    return run


@pytest.mark.parametrize("interim", ["", "uh"])
def test_a_cough_without_a_final_transcript_stays_out_of_the_next_turn(on_call, interim):
    async def scenario(call):
        await call.sound(1, interim, is_final=False)
        await call.quiet(3)
        call.transcription_times_out()
        await call.quiet(117)
        await call.sound(3, "I need to change my flight")

    assert on_call(scenario).clips[-1] == (3.5, 3.0)  # the sentence and its lead-in


def test_a_pause_after_transcribed_words_keeps_the_whole_turn(on_call):
    async def scenario(call):
        await call.sound(2, "I need to")
        await call.quiet(10)  # LiveKit reports no timeout after a final transcript
        await call.sound(3, "change my flight")

    assert on_call(scenario).clips[-1] == (15.5, 5.0)


def test_speech_that_resumes_before_the_transcription_timeout_stays_in_the_turn(on_call):
    async def scenario(call):
        await call.sound(1)
        await call.quiet(1)
        await call.sound(3, "um, I need to change my flight")

    assert on_call(scenario).clips[-1] == (5.5, 4.0)


def test_a_transcript_after_the_timeout_never_gets_the_reading_of_an_earlier_sound(on_call):
    readings = []

    async def scenario(call):
        await call.sound(1)
        await call.quiet(3)
        call.transcription_times_out()
        await call.quiet(5)
        call.transcribed("yes")  # speech too quiet for voice activity detection
        readings.append(await call.decisions.reading())

    on_call(scenario)
    assert readings == [{}]


@pytest.mark.parametrize(
    ("then", "expected"),
    [
        ("", {}),  # the message holds only the earlier words, and the clip only the cough
        ("and book a new one", {"clip": 2}),  # the clip holds the message's last words
    ],
)
def test_a_late_transcript_never_gets_the_reading_of_a_later_cough(on_call, then, expected):
    readings = []

    async def scenario(call):
        await call.sound(2, "Cancel my", is_final=False)
        words_ended_at = call.clock.now
        await call.quiet(3)
        call.transcription_times_out()
        await call.quiet(1)
        await call.sound(1)
        spoken_at = call.clock.now
        call.transcribed("Cancel my flight", words_ended_at=words_ended_at)
        if then:
            call.transcribed(then, words_ended_at=spoken_at)
        readings.append(await call.decisions.reading())

    on_call(scenario)
    assert readings == [expected]


def test_words_before_a_clip_of_only_the_end_of_the_turn_never_get_its_reading(on_call):
    readings = []

    async def scenario(call):
        await call.sound(1)
        await call.quiet(3)
        call.transcription_times_out()
        await call.quiet(1)
        await call.sound(2)
        words_ended_at = call.clock.now
        await call.quiet(1)
        await call.sound(1.4)
        call.transcribed("Cancel my flight", words_ended_at=words_ended_at)
        readings.append(await call.decisions.reading())

    assert on_call(scenario, clip_seconds=2).clips[-1] == (2.0, 1.4)  # the last cough, and none of the words
    assert readings == [{}]


def test_the_turn_after_a_cough_gets_its_own_reading(on_call):
    readings = []

    async def scenario(call):
        for _ in range(2):
            await call.sound(1)
            await call.quiet(3)
            call.transcription_times_out()
            await call.quiet(10)
        await call.sound(3, "I need to change my flight")
        readings.append(await call.decisions.reading())

    on_call(scenario)
    assert readings == [{"clip": 3}]


def test_an_untranscribed_sound_never_answers_for_a_later_turn_too_short_to_ask_about(on_call):
    readings = []

    async def scenario(call):
        await call.sound(1)
        await call.quiet(3)
        call.transcription_times_out()
        await call.quiet(10)
        await call.sound(0.3, "yes")  # under Hume's 1 second minimum, even with the lead-in
        readings.append(await call.decisions.reading())

    on_call(scenario)
    assert readings == [{}]


def test_a_transcript_before_the_timeout_gets_the_reading_of_its_own_clip(on_call):
    readings = []

    async def scenario(call):
        await call.sound(2, "I need to change my flight")
        readings.append(await call.decisions.reading())
        await call.quiet(5)
        await call.sound(2)
        await call.quiet(2)
        call.transcribed("the one on Friday")
        readings.append(await call.decisions.reading())

    on_call(scenario)
    assert readings == [{"clip": 1}, {"clip": 2}]
