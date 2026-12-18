// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { formatTime } from "../../lib/conversation";

export interface TranscriptMessageProps {
  role: "user" | "bot";
  text: string;
  timestamp: string;
  streaming?: boolean;
  displayName?: string;
}

export function TranscriptMessage({
  role,
  text,
  timestamp,
  streaming,
  displayName,
}: Readonly<TranscriptMessageProps>) {
  const roleClass = role === "user" ? "message-user" : "message-bot";
  const label = role === "user" ? (displayName ?? "You") : "Bot";

  return (
    <li className={`transcript-message ${roleClass} ${streaming ? "message-streaming" : ""}`}>
      <span className="message-timestamp">{formatTime(timestamp)}</span>
      <div className="message-content">
        <span className="message-role">{label}:</span>{" "}
        <span>{text}</span>
      </div>
    </li>
  );
}
