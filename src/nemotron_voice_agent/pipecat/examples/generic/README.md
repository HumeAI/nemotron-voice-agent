# Generic Assistant Cascaded Pipeline Example

Generic cascaded voice pipeline using Pipecat's built-in NVIDIA services (`NvidiaSTTService` -> `NvidiaLLMService` with function calling -> `NvidiaTTSService`). It keeps ASR, LLM, tools, and TTS as separate services. Word-level input streaming and timestamp-based LLM context commits require `NvidiaWordTTSService` with Magpie TTS Multilingual NIM 1.10.0 or newer. Refer to [Configure TTS](../../../../../docs/how-to/configure-tts.md#word-level-input-streaming-and-timestamps).

![Architecture Diagram](../../../../../docs/images/arch.png)

## Default Models

The `services` lists under `pipecat.examples` in [`examples_registry.yaml`](../../../../../examples_registry.yaml) resolve to the following default models for each profile. Service entries live in the root [`services.yaml`](../../../../../services.yaml):

| Profile | ASR | LLM | TTS |
| --- | --- | --- | --- |
| Cloud | Nemotron ASR Streaming English | Nemotron 3.5 Lightning 30B A3B | Magpie TTS Multilingual |
| Server | Nemotron ASR Streaming English NIM | Nemotron 3.5 Lightning 30B A3B NIM | Magpie TTS Multilingual NIM |
| Server Performance | Nemotron ASR Streaming English NIM | Nemotron 3.5 Lightning 30B A3B NIM with a pinned NVFP4 TP2 profile | Magpie TTS Multilingual NIM with `batch_size=64` |
| Single GPU | Nemotron Speech Streaming English 0.6B through NeMo-Speech.cpp | Nemotron 3.5 Lightning 30B A3B through vLLM, with chat completions or streaming input | Magpie TTS Multilingual through NeMo-Speech.cpp |
| Dynamo | Nemotron ASR Streaming English NIM | Nemotron 3.5 Lightning 30B A3B through NVIDIA Dynamo, with chat completions or streaming input | Magpie TTS Multilingual NIM |

## Running the Example

This example runs with **Cloud**, **Server** (NIM), benchmark-only **Server Performance** (NIM), universal **Single GPU**, and **Dynamo** profiles. Server and Dynamo are workstation-only (not DGX Spark or Jetson Thor). The performance profile uses the dedicated four-GPU Blackwell layout and pinned NVFP4 TP2 LLM profile documented in the [scaling benchmark](../../../../../benchmarking_tools/scaling-perf/README.md#reproducing-the-recommended-scaling-setup). Older hardware requires a compatible TP2 profile. It runs 200 Uvicorn workers for load testing and is not intended for normal browser UI sessions. The single-gpu profile covers workstations, DGX Spark, and Jetson Thor. Refer to the [Getting Started guide](../../../../../docs/01-getting-started.md) for prerequisites and hardware detail. Run commands from the repository root.

1. Create `.env` only if it does not exist:

   ```bash
   test -f .env || cp .env.example .env
   ```

2. Set the credentials for your browser recipe. Cloud and Server use `NVIDIA_API_KEY`.

   > **Single-GPU profile:** set `HF_TOKEN` in `.env` only. Do not set `NVIDIA_API_KEY` or log in to `nvcr.io`. This profile serves the LLM with vLLM, which downloads model weights from Hugging Face. The Server and Performance Server profiles use NIMs from NGC (`NVIDIA_API_KEY`) and do not use `HF_TOKEN`.

   > **Dynamo profile:** set both `NVIDIA_API_KEY` and `HF_TOKEN` in `.env`. The ASR and TTS NIMs come from NGC, and the Dynamo worker downloads the Lightning weights from Hugging Face. Refer to [Run Nemotron 3.5 Lightning on NVIDIA Dynamo](../../../../../docs/how-to/configure-llm.md#run-nemotron-35-lightning-on-nvidia-dynamo).

3. [Log in to the NGC registry](../../../../../docs/01-getting-started.md#log-in-to-the-ngc-registry) for Server or Dynamo only.

4. Download the speech assets for Single-GPU only. Run the script as your user, not with `sudo`. Resolve any VAD build warnings before starting.

   ```bash
   bash scripts/download-nemo-speech-models.sh
   ```

5. Start one browser recipe. Substitute a profile from the table for `<recipe>`. For `server-perf`, use the benchmark procedure linked above instead.

   ```bash
   docker compose --profile <recipe> up -d
   ```

   Each recipe starts the following services:

   | Recipe profile | App service | Sidecars |
   | --- | --- | --- |
   | `generic-assistant` | `generic-assistant` | none (cloud NVCF) |
   | `generic-assistant/server` | `generic-assistant-server` | `nvidia-llm`, `nemotron-asr-streaming-english`, `magpie-multilingual-tts-service` |
   | `generic-assistant/server-perf` | `generic-assistant-server-perf` | `nvidia-llm-perf`, `nemotron-asr-streaming-english-perf`, `magpie-multilingual-tts-service-perf` |
   | `generic-assistant/single-gpu` | `generic-assistant-single-gpu` | `nvidia-llm-vllm-lightning`, `nemo-speech-asr`, `nemo-speech-tts` |
   | `generic-assistant/dynamo` | `generic-assistant-dynamo` | `dynamo-frontend`, `dynamo-lightning-worker`, `nemotron-asr-streaming-english`, `magpie-multilingual-tts-service` |
   > The standard Lightning `server` deployment uses NIM's automatic compatible-profile selection. The `single-gpu` deployment uses its hardware-aware vLLM configuration. The four-GPU `server-perf` benchmark pins NVFP4 TP2 for Blackwell. On older hardware, change it to a compatible TP2 profile as described in [Configure LLM](../../../../../docs/how-to/configure-llm.md).

6. Open the UI at `https://localhost:7860/`. Keep TLS enabled for the browser and the scaling benchmark. For plain-HTTP browser testing, refer to [Browser Access](../../../../../docs/06-troubleshooting.md#browser-access).

7. For Dynamo, [verify the self-hosted Dynamo model](../../../../../docs/01-getting-started.md#deployment-steps) first. Select **Connect**.
8. Allow microphone access if prompted.
9. Ask an English question after the greeting. The assistant should answer aloud.
10. Select **Disconnect** to end the session.
11. Stop the deployment with the profile you started:

   ```bash
   docker compose --profile <recipe> down
   ```

For a host-native run, follow [Local Development Without Docker](../../../../../docs/01-getting-started.md#optional-local-development-without-docker).

## Hume Audio Decisions API

Optional, any recipe. With `HUME_API_KEY` set, every session asks the [Hume Audio Decisions API](https://dev.hume.ai/audio-decisions/docs/overview) questions about the audio of each user turn, and the LLM reads the answers before it replies.

To turn it on:

1. Create a key in your [Hume API key settings](https://cloud.hume.ai/settings/organization/api-keys). Your Hume organization needs Audio Decisions access, which you can request through the [Hume contact form](https://www.hume.ai/contact-form).
2. Set `HUME_API_KEY` in `.env`, and run the `up` command of your recipe again with `--build`. Every recipe passes `.env` to the app container, and the browser client is built into its image.

To turn it off, remove `HUME_API_KEY` from `.env` and run the `up` command again. Without the key, the pipeline does not change.

### Presets and your own questions

[`hume_audio_decision_presets.yaml`](hume_audio_decision_presets.yaml) holds the presets. A session without a choice asks the first one, Emotion.

| Preset | Questions | Hume hears |
|---|---|---|
| Emotion | 7 yes/no questions: joy, anger, sadness, disgust, surprise, fear, neutral | the whole turn |
| Noise | `noise`: yes/no (`noul`) "Is there noise behind the speaker?" | the last 5 seconds of the turn |
| Language | `language`: `choice` of English or Spanish | the whole turn |
| Speaking rate | `speaking_rate`: `score` from very slow to very fast | the whole turn |
| Create your own | none, for questions of your own | the whole turn |

In the browser, the **Services** tab has an **Audio Decision Model** section: choose Hume or None, pick a preset, and edit its parameters, questions, and guidance. A `noul` question also takes what counts as yes and as no. **Save** keeps the edits in this browser for the next sessions, and **Reset to preset** brings back the preset's own. The controls lock while a session runs. With Hume, the transcript shows each turn's answers below your words, whether or not they reached the LLM: the two highest `noul` answers, then every `choice` and `score` answer, for example `Hume: anger 71% · tone warm 54% · pace 2.9 of 4`.

Another client picks a preset, and can replace its questions, threshold, clip, and guidance, with the `hume_audio_decisions` field of `POST /api/session-config` or `POST /api/start`. Questions use Hume's own format, so one from the [Hume documentation](https://dev.hume.ai/audio-decisions/docs/primitives) can be pasted as is:

```json
{
  "hume_audio_decisions": {
    "model": "hume",
    "preset": "blank",
    "threshold": 0.7,
    "questions": {
      "frustrated": {
        "type": "noul",
        "instructions": "Does the speaker sound frustrated?",
        "criteria": {"true": "Frustration is audible in the voice", "false": "The speaker sounds calm"}
      },
      "pace": {"type": "score", "instructions": "How fast does the speaker talk?", "criteria": ["Slow", "Moderate", "Fast"]}
    },
    "guidance": "When the reading has frustrated, apologize once and get to the point."
  }
}
```

- `model`: `hume`, or `none` for a session without Hume.
- `questions`: 1 to 20 `noul`, `choice`, or `score` questions, keyed by an ID of lowercase letters, digits, and `_`. A `noul` question's `criteria` is optional.
- `threshold`: a `noul` answer reaches the LLM at or above this share of listeners saying yes, 0 to 1. Without it, the preset's, or 0.6.
- `clip_seconds`: Hume hears at most the last this many seconds of the turn, 1 to 300. Without it, the preset's.
- `guidance`: how the reply acts on the answers, up to 2000 characters. It goes into the LLM's instructions.

The server rejects a choice outside Hume's limits with a 400 that says why, and a Hume choice without `HUME_API_KEY`. `GET /api/hume-audio-decisions` returns the presets and whether Hume is available.

### What the LLM reads

When you stop speaking, Pipecat's `HumeAudioClassifier` sends Hume your latest speech, topped up toward 5 seconds with earlier speech of the same turn, and the bot's previous reply as context. The answers go at the head of your message in Pipecat's format and stay in the chat history:

```text
([noise value=0.85]) my account number is 4417
```

- A `noul` answer is the share of listeners who would say yes, from 0 to 1. Below the threshold, it is left out.
- A `choice` answer names the likeliest options, each with its share of listeners.
- A `score` answer is the mean level listeners would pick, from 0 for the first level.
- `choice` and `score` answers always reach the LLM. Pipecat does not pass on Hume's rater agreement (`confidence`), so there is no agreement cut-off as on LiveKit.

Pipecat's own instructions tell the LLM how to read the answers, that readings below 0.5 are guesses, and that it must never write readings itself. With Hume on, the example's system prompt moves from the chat context to the LLM service's `system_instruction`, so the LLM gets one system message: the prompt, Pipecat's reading instructions, and the session's guidance.

Each turn has the following costs:

- One Hume API request, which sends the turn's audio to Hume.
- Up to 1.5 seconds of added latency: the transcript waits for the answer, then goes on without it.
- With a Streaming Input (`ws://`) LLM, a turn that carries a reading is sent again at commit, so it loses the prefill head start.

The `generic-assistant/server-perf` recipe reads the same `.env`, so remove `HUME_API_KEY` before you benchmark it.

The app log records the session's preset and questions, and every answer of each turn, including those left out below the threshold, for example `Hume: ([noise value=0.48]), left out below 0.6: noise`. When a request fails, for example with a wrong key or a Hume outage, the log records the error, that turn has no reading, and the session continues.

## Transcribe ASR

For whole-turn transcription instead of streaming ASR, follow [Run Transcribe With a Server Recipe](../../../../../docs/how-to/configure-asr.md#run-transcribe-with-a-server-recipe) or [Run Transcribe With a Single-GPU Recipe](../../../../../docs/how-to/configure-asr.md#run-transcribe-with-a-single-gpu-recipe). Transcribe does not supply speaker labels.

## Customization

| Path | Role |
| --- | --- |
| `pipeline.py` | Pipecat entry point for the generic example |
| `prompts.yaml` | example-local prompt catalog. Each entry may list `tools_available` to gate function calling per prompt |
| `tools.yaml` | OpenAI function-calling schemas, keyed by tool name |
| `tool_handlers.py` | async handlers for each schema in `tools.yaml`, exposed through the `TOOL_HANDLERS` registry |
| `tools.py` | builds a filtered `ToolsSchema` from `tools.yaml` for the tool names a prompt requests, skipping entries without a matching handler |

To change models, voices, prompts, or tool wiring, see [Configure Services](../../../../../docs/how-to/configure-services.md), [Configure LLM](../../../../../docs/how-to/configure-llm.md), [Configure ASR](../../../../../docs/how-to/configure-asr.md), [Configure TTS](../../../../../docs/how-to/configure-tts.md), and [Configure Prompts](../../../../../docs/how-to/configure-prompts.md).

## Speaker Labels

Optional. Select **Generic Assistant** with an ASR entry that sets `speaker_diarization_supported: true`, then turn on **Diarization** in **Speaker Labels** before you connect. Default prompts follow the first speaker. `multi_speaker_assistant` labels every speaker and answers only when called by name. Refer to [Enable Speaker Labels](../../../../../docs/how-to/enable-speaker-labels.md).

## Tips and Best Practices

- **Start from this baseline.** The generic example is intentionally minimal. Add domain logic, custom tools, and deployment-specific service choices on top of it rather than starting from scratch.
- **Pick the model for the deployment.** Nemotron 3.5 Lightning is the default across profiles. Nemotron 3.5 Super VL is a higher-capability alternative that runs on NVIDIA Cloud, or self-hosted with the `nemotron-35-super-vl` (server) or `nemotron-35-super-vl-single-gpu` profile. Refer to [Run Nemotron 3.5 Super VL](../../../../../docs/how-to/configure-llm.md#run-nemotron-35-super-vl) for commands, sizing, and precision. After you start Super VL, select it in the Services tab, then disconnect and connect again if a session is already running. Nemotron 3.5 Bolt 74B is another self-hosted alternative for Blackwell workstation GPUs and DGX Spark that you start with the `nemotron-35-bolt-single-gpu` profile. Nemotron 3.5 Bolt E4B is a compact option that runs on NVIDIA Cloud, or self-hosted with the `nemotron-35-bolt-e4b` (server) or `nemotron-35-bolt-e4b-single-gpu` profile. Select `nemotron-bolt-74b` or `nemotron-bolt-4b` in the Services tab. Refer to [Run Nemotron 3.5 Bolt 74B](../../../../../docs/how-to/configure-llm.md#run-nemotron-35-bolt-74b) and [Run Nemotron 3.5 Bolt E4B](../../../../../docs/how-to/configure-llm.md#run-nemotron-35-bolt-e4b).
- **Tune turn-taking and latency** with the shared pipeline knobs in [Tune Pipeline Performance](../../../../../docs/how-to/tune-pipeline-performance.md).
- For deployment, ASR/LLM/TTS, and general failure modes, see the [Troubleshooting guide](../../../../../docs/06-troubleshooting.md).
