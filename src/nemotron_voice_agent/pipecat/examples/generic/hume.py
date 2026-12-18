# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Hume Audio Decisions API in the Generic Assistant: whether there is noise behind the user on each turn.

With ``HUME_API_KEY`` set, Pipecat's ``PerceptionReader`` sends Hume each user turn's speech, and the user aggregator
writes Hume's answer at the head of the user's message, such as ``([noise value=0.85]) my account number is 4417``.
The question and the guidance are the Noise preset of the LiveKit Generic Assistant.
"""

import os
from collections.abc import Mapping

from pipecat.classifiers.base_classifier import YesNoQuestion
from pipecat.classifiers.hume.audio_decisions.classifier import HumeAudioClassifier
from pipecat.expressive.policy import ExpressionPolicy
from pipecat.expressive.processors.perception_reader import PerceptionQuestion, PerceptionReader, PerceptionSource

# A noise answer at or above this share of listeners hearing noise changes the reply.
NOISE_THRESHOLD = 0.6

QUESTIONS = {
    "noise": PerceptionQuestion(
        question=YesNoQuestion(instructions="Is there noise behind the speaker?"),
        description="The share of listeners who would hear noise behind the user, from 0 to 1.",
    ),
}

GUIDANCE = (
    f"When the reading's noise is {NOISE_THRESHOLD:g} or above, the user is somewhere noisy and their words may "
    "have been transcribed wrongly, so treat them with care: keep your reply especially short and clear, and confirm "
    "any name, number, or date you heard before acting on it. The first time, also say that it sounds noisy and that "
    "a quieter place would help, and do not repeat that suggestion. Below that, answer normally. If the user asks "
    "whether you can hear noise around them, tell them plainly."
)

# The history summarizer's own system instruction. With Hume on, the prompt is the LLM's system instruction, which a
# summary request would otherwise inherit, along with its reply-length limits.
SUMMARY_SYSTEM_INSTRUCTION = "You summarize conversations. Follow the instructions in the user's message."


def hume_api_key(env: Mapping[str, str] = os.environ) -> str:
    """Return ``HUME_API_KEY``, or an empty string when it is unset or blank."""
    return env.get("HUME_API_KEY", "").strip()


def create_hume_reader(api_key: str) -> PerceptionReader:
    """Return the reader that asks Hume the questions about each user turn, for between the STT and the aggregator."""
    return PerceptionReader(
        sources=[PerceptionSource(classifier=HumeAudioClassifier(api_key=api_key), questions=QUESTIONS)]
    )


def hume_expression_policy() -> ExpressionPolicy:
    """Return the policy whose guidance tells the LLM how to act on Hume's answers."""
    return ExpressionPolicy(guidance=[GUIDANCE])
