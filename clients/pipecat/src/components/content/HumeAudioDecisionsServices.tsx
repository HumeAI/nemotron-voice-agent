// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { KeyboardEvent, ReactNode } from "react";
import { useApp } from "../../context/useApp";
import { useConnectionState } from "../../hooks/useConnectionState";
import {
  MAX_AUDIO_QUESTIONS, MAX_CHOICE_OPTIONS, MAX_GUIDANCE_CHARS, MAX_SCORE_LEVELS, PRIMITIVES,
  audioSettingChange, audioSettings, audioSettingValues, blankQuestion, questionId,
  type AudioQuestion, type HumeModel, type Primitive,
} from "../../lib/humeAudioDecisions";
import { ServiceSettingsControls } from "../ServiceSettingsControls";
import { ServiceSection } from "./ServicesPanel";

const PRIMITIVE_PLACEHOLDERS: Record<Primitive, string> = {
  noul: "Such as: Does the speaker sound angry?",
  choice: "Such as: Which best describes the speaker's tone?",
  score: "Such as: How natural does the voice sound?",
};
/** Hume's definitions of the primitives: what each asks, and what its answer gives. */
const PRIMITIVE_DEFINITIONS: Record<Primitive, { asks: string; gives: string }> = {
  noul: { asks: "Whether something is true of the audio.", gives: "The share of raters who would answer yes." },
  choice: {
    asks: "Which of several options applies.",
    gives: "Each option’s share of raters, and the option with the largest share.",
  },
  score: {
    asks: "Where the audio falls on an ordered scale.",
    gives: "Each level’s share of raters, and the probability-weighted mean level.",
  },
};

function onActivate(action: () => void) {
  return (event: KeyboardEvent<HTMLElement>) => {
    if (event.target !== event.currentTarget || (event.key !== "Enter" && event.key !== " ")) return;
    event.preventDefault();
    action();
  };
}

function ListRows<T>({
  items, render, onChange, blank, max, addLabel,
}: Readonly<{
  items: T[];
  render: (item: T, update: (item: T) => void, index: number) => ReactNode;
  onChange: (items: T[]) => void;
  blank: T;
  max: number;
  addLabel: string;
}>) {
  return (
    <>
      {items.map((item, index) => (
        <div key={index} className="svc-question__item">
          {render(item, (next) => onChange(items.map((old, i) => (i === index ? next : old))), index)}
          <button type="button" className="svc-icon-btn svc-icon-btn--remove" onClick={() => onChange(items.filter((_, i) => i !== index))} title="Remove">−</button>
        </div>
      ))}
      {items.length < max && (
        <button type="button" className="svc-source__option svc-question__add" onClick={() => onChange([...items, blank])}>+ {addLabel}</button>
      )}
    </>
  );
}

function AudioQuestionCard({
  question, onChange, onRemove,
}: Readonly<{ question: AudioQuestion; onChange: (question: AudioQuestion) => void; onRemove: () => void }>) {
  const { id, type, instructions, yes, no, options, levels } = question;
  return (
    <div className="svc-question">
      <div className="svc-question__head">
        <input className="svc-input" placeholder="question_id" aria-label="Question ID" value={id} onChange={(e) => onChange({ ...question, id: questionId(e.target.value) })} />
        <select className="svc-input" aria-label={`Type of ${id || "question"}`} value={type} onChange={(e) => onChange({ ...question, type: e.target.value as Primitive })}>
          {PRIMITIVES.map((primitive) => (
            <option key={primitive} value={primitive}>{primitive}</option>
          ))}
        </select>
        <button type="button" className="svc-icon-btn svc-icon-btn--remove" onClick={onRemove} title="Remove question">−</button>
      </div>
      <p className="svc-row__detail">
        Asks: {PRIMITIVE_DEFINITIONS[type].asks} The answer gives: {PRIMITIVE_DEFINITIONS[type].gives}
      </p>
      <input className="svc-input" placeholder={PRIMITIVE_PLACEHOLDERS[type]} aria-label={`Instructions of ${id || "question"}`} value={instructions} onChange={(e) => onChange({ ...question, instructions: e.target.value })} />
      {type === "noul" && (
        <>
          <input className="svc-input" placeholder="What counts as yes (optional)" aria-label={`What counts as yes for ${id || "question"}`} value={yes} onChange={(e) => onChange({ ...question, yes: e.target.value })} />
          <input className="svc-input" placeholder="What counts as no (optional)" aria-label={`What counts as no for ${id || "question"}`} value={no} onChange={(e) => onChange({ ...question, no: e.target.value })} />
        </>
      )}
      {type === "choice" && (
        <ListRows
          items={options}
          onChange={(next) => onChange({ ...question, options: next })}
          blank={{ name: "", description: "" }}
          max={MAX_CHOICE_OPTIONS}
          addLabel="option"
          render={(option, update) => (
            <>
              <input className="svc-input" placeholder="option" aria-label="Option name" value={option.name} onChange={(e) => update({ ...option, name: e.target.value })} />
              <input className="svc-input" placeholder="Description (optional)" aria-label="Option description" value={option.description} onChange={(e) => update({ ...option, description: e.target.value })} />
            </>
          )}
        />
      )}
      {type === "score" && (
        <ListRows
          items={levels}
          onChange={(next) => onChange({ ...question, levels: next })}
          blank=""
          max={MAX_SCORE_LEVELS}
          addLabel="level"
          render={(level, update, index) => (
            <>
              <span className="svc-row__detail svc-question__index">{index}</span>
              <input className="svc-input" placeholder={index === 0 ? "Lowest level" : "Level"} aria-label={`Level ${index}`} value={level} onChange={(e) => update(e.target.value)} />
            </>
          )}
        />
      )}
    </div>
  );
}

function AudioQuestions({ disabled }: Readonly<{ disabled: boolean }>) {
  const { humeAudioDecisions } = useApp();
  const {
    draft, draft: { questions, guidance }, editDraft,
    unsaved, changedFromPreset, error, save, discard, resetToPreset,
  } = humeAudioDecisions;
  const setQuestions = (next: AudioQuestion[]) => editDraft({ questions: next });

  return (
    <fieldset className="svc-edit-fields" disabled={disabled}>
      <p className="prompts-section-label">Parameters</p>
      <ServiceSettingsControls
        schema={audioSettings(questions)}
        values={audioSettingValues(draft)}
        disabled={disabled}
        onChange={(name, value) => editDraft(audioSettingChange(name, value))}
      />
      <p className="prompts-section-label">Questions</p>
      {questions.map((question, index) => (
        <AudioQuestionCard
          key={index}
          question={question}
          onChange={(next) => setQuestions(questions.map((old, i) => (i === index ? next : old)))}
          onRemove={() => setQuestions(questions.filter((_, i) => i !== index))}
        />
      ))}
      {questions.length < MAX_AUDIO_QUESTIONS && (
        <button type="button" className="svc-source__option svc-audio__add" onClick={() => setQuestions([...questions, blankQuestion()])}>
          + question
        </button>
      )}
      <p className="prompts-section-label">Guidance</p>
      <textarea
        className="svc-input svc-audio__text"
        rows={4}
        maxLength={MAX_GUIDANCE_CHARS}
        placeholder="Optional: how the assistant's reply acts on the answers"
        aria-label="Guidance"
        value={guidance}
        onChange={(e) => editDraft({ guidance: e.target.value })}
      />
      {error && <p className="prompts-status prompts-status--error">{error}</p>}
      {unsaved && !error && <p className="prompts-status">Unsaved changes. Sessions use the saved version.</p>}
      <div className="svc-edit-actions">
        {changedFromPreset && <button type="button" className="svc-source__option" onClick={resetToPreset}>Reset to preset</button>}
        {unsaved && <button type="button" className="svc-source__option" onClick={discard}>Discard</button>}
        <button type="button" className="btn-primary svc-add-btn" onClick={save} disabled={!unsaved || Boolean(error)}>Save</button>
      </div>
    </fieldset>
  );
}

function AudioModelCard({
  model, name, detail, unavailable, children,
}: Readonly<{ model: HumeModel; name: string; detail: string; unavailable?: string; children?: ReactNode }>) {
  const { humeAudioDecisions } = useApp();
  const { isLocked } = useConnectionState();
  const isActive = humeAudioDecisions.model === model;
  const canSelect = !isActive && !isLocked && !unavailable;
  const select = () => { if (canSelect) humeAudioDecisions.selectModel(model); };

  return (
    <div className={`svc-row svc-row--card${unavailable ? "" : " svc-row--clickable"}${isActive ? " svc-row--active" : ""}`}>
      <div className="svc-row__header" onClick={select} onKeyDown={onActivate(select)} role="button" tabIndex={0} aria-pressed={isActive}>
        <div className="svc-row__info">
          <span className="svc-row__name">{name}</span>
          <span className="svc-row__detail">{detail}</span>
        </div>
        {unavailable && (
          <div className="svc-row__controls">
            <span className="svc-row__detail">{unavailable}</span>
            <span className="agent-task-indicator agent-task-indicator-failed" aria-hidden="true" />
          </div>
        )}
      </div>
      {isActive && children}
    </div>
  );
}

/** The Services tab's Hume Audio Decisions section, for an example that offers it. */
export function HumeAudioDecisionsServices() {
  const { humeAudioDecisions } = useApp();
  const { isLocked } = useConnectionState();
  const { offered, presets, presetsFailed, preset, humeAvailable, selectPreset } = humeAudioDecisions;
  if (!offered || humeAvailable === undefined) return null;

  return (
    <ServiceSection title="Audio Decision Model">
      <AudioModelCard
        model="hume"
        name="Hume"
        detail="Hume Audio Decisions answers noul, choice, and score questions about the user's audio on each turn"
        unavailable={humeAvailable ? undefined : "HUME_API_KEY not set"}
      >
        {presetsFailed && !preset && (
          <p className="prompts-status prompts-status--error">
            The presets did not load, so a session cannot start with Hume. Reload the page, or choose None.
          </p>
        )}
        {preset && (
          <div className="svc-row__section">
            <p className="prompts-section-label">Preset</p>
            <div className="svc-source svc-audio__presets" role="group" aria-label="Preset">
              {presets.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`svc-source__option${item.id === preset.id ? " svc-source__option--selected" : ""}`}
                  aria-pressed={item.id === preset.id}
                  disabled={isLocked}
                  onClick={() => selectPreset(item.id)}
                >
                  {item.name}
                </button>
              ))}
            </div>
            <AudioQuestions disabled={isLocked} />
          </div>
        )}
      </AudioModelCard>
      <AudioModelCard model="none" name="None" detail="No audio decisions" />
    </ServiceSection>
  );
}
