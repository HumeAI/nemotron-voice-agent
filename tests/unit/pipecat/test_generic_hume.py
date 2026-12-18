# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D100, D101, D102, D103

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from pipecat.classifiers.hume.audio_decisions.client import HumeAudioDecisionsClient, HumeAudioDecisionsUsage
from pipecat.expressive.instructions import expression_instructions
from pipecat.expressive.perception import PerceptionCapabilities, PerceptionTerm, format_perception
from pipecat.expressive.processors.perception_reader import PerceptionReader
from pipecat.frames.frames import (
    InputAudioRawFrame,
    PerceptionMetadataFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.services.nvidia.llm import NvidiaLLMService, NvidiaLLMSettings
from pipecat.services.nvidia.tts import NvidiaTTSService
from pipecat.tests.utils import run_test
from pipecat.utils.types import NotGiven

from nemotron_voice_agent.pipecat.examples.generic import hume
from nemotron_voice_agent.pipecat.examples.generic import pipeline as generic_pipeline

SAMPLE_RATE = 16000


class HumeApiKeyTest(unittest.TestCase):
    def test_reads_the_key_and_treats_blank_as_unset(self):
        for env, expected in (({}, ""), ({"HUME_API_KEY": "  "}, ""), ({"HUME_API_KEY": " hume-key "}, "hume-key")):
            with self.subTest(env=env):
                self.assertEqual(hume.hume_api_key(env), expected)


class InstructionTest(unittest.TestCase):
    def test_magpie_is_taught_to_read_noise_and_given_no_expression_tags(self):
        perception = PerceptionCapabilities(
            signals=[PerceptionTerm(name, question.description) for name, question in hume.QUESTIONS.items()]
        )
        tts_expression = NvidiaTTSService.expression_adapter_class().capabilities()

        instruction = expression_instructions(tts_expression, hume.hume_expression_policy(), perception=perception)

        self.assertIn("- noise: The share of listeners who would hear noise behind the user, from 0 to 1.", instruction)
        self.assertTrue(instruction.endswith(hume.GUIDANCE))
        self.assertIn("0.6 or above", hume.GUIDANCE)
        for tag_markup in ("<<", "[[", "^^"):
            self.assertNotIn(tag_markup, instruction)


class SystemMessageTest(unittest.IsolatedAsyncioTestCase):
    async def test_the_llm_gets_one_system_message_with_the_prompt_first(self):
        llm = NvidiaLLMService(api_key="nvapi-test", settings=NvidiaLLMSettings(system_instruction="Persona prompt."))
        perception = PerceptionCapabilities(signals=[PerceptionTerm("noise", hume.QUESTIONS["noise"].description)])
        await run_test(
            llm,
            frames_to_send=[PerceptionMetadataFrame(service_name="hume", perception=perception)],
            pipeline_params=PipelineParams(
                enable_expressive_conversation=True, expression_policy=hume.hume_expression_policy()
            ),
        )
        context = LLMContext([{"role": "user", "content": "([noise value=0.85]) my account number is 4417"}])

        params = await llm.get_llm_adapter().get_llm_invocation_params(
            context,
            system_instruction=llm._settings.system_instruction,
            convert_developer_to_user=not llm.supports_developer_role,
        )

        system = [message for message in params["messages"] if message["role"] == "system"]
        self.assertEqual(len(system), 1)
        self.assertTrue(system[0]["content"].startswith("Persona prompt.\n\n"))
        self.assertTrue(system[0]["content"].endswith(hume.GUIDANCE))


class ReaderTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_user_turn_carries_hume_noise_answer(self):
        ask = AsyncMock(return_value=({"noise": {"noul": 0.85}}, HumeAudioDecisionsUsage(input_tokens=1)))
        speech = [InputAudioRawFrame(audio=b"\x00\x00" * (SAMPLE_RATE // 10), sample_rate=SAMPLE_RATE, num_channels=1)]
        with (
            patch.object(HumeAudioDecisionsClient, "connect", AsyncMock()),
            patch.object(HumeAudioDecisionsClient, "close", AsyncMock()),
            patch.object(HumeAudioDecisionsClient, "ask", ask),
        ):
            down, _ = await run_test(
                hume.create_hume_reader("hume-key"),
                frames_to_send=[
                    VADUserStartedSpeakingFrame(),
                    *speech * 15,
                    VADUserStoppedSpeakingFrame(),
                    TranscriptionFrame("my account number is 4417", "user", "now"),
                ],
            )

        transcription = next(frame for frame in down if isinstance(frame, TranscriptionFrame))
        self.assertEqual(format_perception(transcription.perception), "([noise value=0.85])")
        wav, questions, _ = ask.await_args.args
        self.assertEqual(questions, {"noise": {"type": "noul", "instructions": "Is there noise behind the speaker?"}})
        self.assertTrue(wav.startswith(b"RIFF"))


class _Built(Exception):
    pass


class GenericPipelineHumeTest(unittest.IsolatedAsyncioTestCase):
    async def _build(self, hume_key: str) -> SimpleNamespace:
        """Run the generic bot up to its PipelineWorker and return what it was built with."""
        built = SimpleNamespace()

        def capture_pipeline(processors):
            built.processors = processors
            return MagicMock()

        def capture_worker(_pipeline, **kwargs):
            built.worker_kwargs = kwargs
            raise _Built

        with (
            patch.object(generic_pipeline, "create_transport", new_callable=AsyncMock),
            patch.object(generic_pipeline, "resolve_prompt", return_value=("test", "Persona prompt.")),
            patch.object(generic_pipeline, "load_prompt_catalog", return_value={}),
            patch.object(generic_pipeline, "load_service_entry", return_value={}),
            patch.object(generic_pipeline, "nvidia_api_key", return_value=""),
            patch.object(generic_pipeline, "hume_api_key", return_value=hume_key),
            patch.object(generic_pipeline, "NvidiaSTTService"),
            patch.object(generic_pipeline, "NvidiaLLMService") as llm,
            patch.object(generic_pipeline, "NvidiaTTSService"),
            patch.object(generic_pipeline, "build_tools_schema", return_value=(None, [])),
            patch.object(generic_pipeline, "Pipeline", side_effect=capture_pipeline),
            patch.object(generic_pipeline, "PipelineWorker", side_effect=capture_worker),
            self.assertRaises(_Built),
        ):
            await generic_pipeline.bot(SimpleNamespace(body={}, pipeline_idle_timeout_secs=None))
        built.llm_settings = llm.call_args.kwargs["settings"]
        built.user_aggregator = next(p for p in built.processors if isinstance(p, LLMUserAggregator))
        built.context = built.user_aggregator.context
        return built

    async def test_with_a_hume_key_the_prompt_moves_to_the_system_instruction(self):
        built = await self._build("hume-key")

        self.assertEqual(built.llm_settings.system_instruction, "Persona prompt.")
        self.assertNotIn("system", [message["role"] for message in built.context.get_messages()])
        readers = [p for p in built.processors if isinstance(p, PerceptionReader)]
        self.assertEqual(len(readers), 1)
        self.assertEqual(built.processors.index(readers[0]) + 1, built.processors.index(built.user_aggregator))
        params = built.worker_kwargs["params"]
        self.assertTrue(params.enable_expressive_conversation)
        self.assertEqual(params.expression_policy.guidance, [hume.GUIDANCE])

    async def test_without_a_hume_key_the_pipeline_is_unchanged(self):
        built = await self._build("")

        self.assertIsInstance(built.llm_settings.system_instruction, NotGiven)
        self.assertEqual(built.context.get_messages()[0], {"role": "system", "content": "Persona prompt."})
        self.assertFalse(any(isinstance(p, PerceptionReader) for p in built.processors))
        params = built.worker_kwargs["params"]
        self.assertFalse(params.enable_expressive_conversation)
        self.assertIsNone(params.expression_policy)


if __name__ == "__main__":
    unittest.main()
