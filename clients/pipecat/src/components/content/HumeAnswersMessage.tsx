// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { formatTime } from "../../lib/conversation";
import type { HumeAnswer } from "../../lib/humeAudioDecisions";

/** One turn's Hume answers below the user's words, whether or not they reached the LLM. */
export function HumeAnswersMessage({ answers, timestamp }: Readonly<{ answers: HumeAnswer[]; timestamp: string }>) {
  return (
    <li className="transcript-message message-event">
      <span className="message-timestamp">{formatTime(timestamp)}</span>
      <div className="message-content">
        <span aria-hidden="true">🎧</span> <span>Hume: {answers.map(({ name, value }) => `${name} ${value}`).join(" · ")}</span>
      </div>
    </li>
  );
}
