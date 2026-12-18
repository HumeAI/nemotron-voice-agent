// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import type { ServiceSettingsSchema, ServiceSettingValues } from "../api";

/** The question types of Hume Audio Decisions that Pipecat's Hume classifier sends. */
export const PRIMITIVES = ["noul", "choice", "score"] as const;
export type Primitive = (typeof PRIMITIVES)[number];

/** A question in Hume's own format. */
export type HumeQuestion =
  | { type: "noul"; instructions: string; criteria?: { true?: string; false?: string } }
  | { type: "choice"; instructions: string; criteria: { name: string; description?: string }[] }
  | { type: "score"; instructions: string; criteria: string[] };

/** A preset from `/api/hume-audio-decisions`: questions that Hume answers on each turn. */
export interface HumePreset {
  id: string;
  name: string;
  /** Hume hears only the last this many seconds of each turn. Null for the whole turn. */
  clip_seconds: number | null;
  /** A noul answer reaches the LLM at or above this share of listeners saying yes, 0 to 1. */
  threshold: number;
  questions: Record<string, HumeQuestion>;
  /** How the reply acts on the answers, added to the LLM's instructions. */
  guidance: string;
  default: boolean;
}

export interface HumeAudioDecisionsCatalog {
  /** Whether the server has `HUME_API_KEY`. */
  hume_available: boolean;
  presets: HumePreset[];
}

/** A question as the Services tab edits it. It keeps the criteria of every type while its type changes. */
export interface AudioQuestion {
  id: string;
  type: Primitive;
  instructions: string;
  /** What counts as yes and as no for a noul question, each optional. */
  yes: string;
  no: string;
  options: { name: string; description: string }[];
  levels: string[];
}

/** What the server receives as `hume_audio_decisions`. */
export type HumeAudioDecisionsChoice =
  | { model: "none" }
  | {
    model: "hume";
    preset: string;
    clip_seconds: number | null;
    threshold: number;
    questions: Record<string, HumeQuestion>;
    guidance: string;
  };

export type HumeModel = HumeAudioDecisionsChoice["model"];

// Hume's limits, from its API reference. The server checks the same ones.
export const MAX_AUDIO_QUESTIONS = 20;
/** The server's limit, not Hume's: the guidance goes into the LLM's instructions. */
export const MAX_GUIDANCE_CHARS = 2000;
const MAX_INSTRUCTIONS_CHARS = 500;
const MAX_NOUL_CRITERION_CHARS = 300;
const MAX_QUESTION_TEXT_CHARS = 2000;
const CHOICE_OPTIONS = [2, 20] as const;
const SCORE_LEVELS = [2, 10] as const;
export const MAX_CHOICE_OPTIONS = CHOICE_OPTIONS[1];
export const MAX_SCORE_LEVELS = SCORE_LEVELS[1];
const MAX_OPTION_NAME_CHARS = 50;
const MAX_OPTION_DESCRIPTION_CHARS = 100;
const MAX_LEVEL_CHARS = 150;
// The server's limits: Hume takes 1 second to 5 minutes of audio per request.
const CLIP_SECONDS = [1, 300] as const;
/** What the clip length starts at when the user switches a whole-turn preset to the end of each turn. */
const DEFAULT_CLIP_SECONDS = 5;
/** Stricter than Hume, which takes any ID: the ID names the answer the LLM reads. */
const QUESTION_ID = /^[a-z][a-z0-9_]{0,39}$/;

/** A question ID as typed, in the form the IDs take: lowercase, with `_` for spaces and hyphens. */
export function questionId(typed: string): string {
  return typed.toLowerCase().replace(/[\s-]/g, "_");
}

/** A new question of a type, with two empty options and levels ready for a choice or a score. */
export function blankQuestion(type: Primitive = "noul"): AudioQuestion {
  return {
    id: "", type, instructions: "", yes: "", no: "",
    options: [{ name: "", description: "" }, { name: "", description: "" }],
    levels: ["", ""],
  };
}

/** The preset's questions as editable rows. */
export function presetQuestions(preset: HumePreset): AudioQuestion[] {
  return Object.entries(preset.questions).map(([id, question]) => {
    const row = { ...blankQuestion(question.type), id, instructions: question.instructions };
    if (question.type === "noul") {
      row.yes = question.criteria?.true ?? "";
      row.no = question.criteria?.false ?? "";
    }
    if (question.type === "choice") {
      row.options = question.criteria.map(({ name, description }) => ({ name, description: description ?? "" }));
    }
    if (question.type === "score") row.levels = [...question.criteria];
    return row;
  });
}

function textError(value: string, limit: number, what: string): string {
  if (!value.trim()) return `${what} is empty.`;
  return value.trim().length <= limit ? "" : `${what} is over ${limit} characters.`;
}

function optionalTextError(value: string, limit: number, what: string): string {
  return value.trim() ? textError(value, limit, what) : "";
}

function countError(count: number, [low, high]: readonly [number, number], what: string): string {
  return count >= low && count <= high ? "" : `${what} must number ${low} to ${high}.`;
}

function distinctError(values: string[], what: string): string {
  return new Set(values.map((value) => value.trim())).size === values.length ? "" : `${what} must be distinct.`;
}

function questionTextLength({ type, instructions, yes, no, options, levels }: AudioQuestion): number {
  const criteria = {
    noul: [yes, no],
    choice: options.flatMap(({ name, description }) => [name, description]),
    score: levels,
  }[type];
  return [instructions, ...criteria].reduce((total, text) => total + text.trim().length, 0);
}

function questionError(question: AudioQuestion): string {
  const { id, type, instructions, yes, no, options, levels } = question;
  const error = textError(instructions, MAX_INSTRUCTIONS_CHARS, `In "${id}", the question`);
  if (error) return error;
  let criteriaError: string;
  if (type === "noul") {
    criteriaError = optionalTextError(yes, MAX_NOUL_CRITERION_CHARS, `In "${id}", what counts as yes`)
      || optionalTextError(no, MAX_NOUL_CRITERION_CHARS, `In "${id}", what counts as no`);
  } else if (type === "choice") {
    criteriaError = countError(options.length, CHOICE_OPTIONS, `In "${id}", the options`)
      || options.map(({ name, description }) =>
        textError(name, MAX_OPTION_NAME_CHARS, `In "${id}", an option name`)
        || optionalTextError(description, MAX_OPTION_DESCRIPTION_CHARS, `In "${id}", an option description`),
      ).find(Boolean)
      || distinctError(options.map(({ name }) => name), `In "${id}", the option names`);
  } else {
    criteriaError = countError(levels.length, SCORE_LEVELS, `In "${id}", the levels`)
      || levels.map((level) => textError(level, MAX_LEVEL_CHARS, `In "${id}", a level`)).find(Boolean)
      || distinctError(levels, `In "${id}", the levels`);
  }
  if (criteriaError) return criteriaError;
  return questionTextLength(question) <= MAX_QUESTION_TEXT_CHARS
    ? ""
    : `In "${id}", the question and its criteria are over ${MAX_QUESTION_TEXT_CHARS} characters together.`;
}

/** The part of a preset that the Services tab edits. Numbers stay as typed until they are sent. */
export interface PresetEdit {
  /** Whether Hume hears the whole turn, or only its last `clipSeconds`, which is kept while the whole turn is chosen. */
  wholeTurn: boolean;
  clipSeconds: string;
  /** The percentage of listeners saying yes at which a noul answer reaches the LLM. */
  thresholdPercent: string;
  questions: AudioQuestion[];
  guidance: string;
}

/** The preset as the Services tab first shows it. */
export function presetEdit(preset: HumePreset): PresetEdit {
  return {
    wholeTurn: preset.clip_seconds === null,
    clipSeconds: String(preset.clip_seconds ?? DEFAULT_CLIP_SECONDS),
    thresholdPercent: String(Math.round(preset.threshold * 100)),
    questions: presetQuestions(preset),
    guidance: preset.guidance,
  };
}

/** The edit's numbers, in the controls that the service parameters use. */
const AUDIO_SETTINGS: ServiceSettingsSchema = {
  end_of_turn: { label: "Only the end of each turn", type: "bool" },
  clip_seconds: {
    label: "Seconds heard", type: "int", min: CLIP_SECONDS[0], max: CLIP_SECONDS[1], requires: "end_of_turn",
  },
  threshold: { label: "Yes/no threshold, %", type: "int", min: 0, max: 100 },
};

/** Whether a question uses the yes/no threshold, which applies only to noul answers. */
const usesThreshold = (questions: AudioQuestion[]) => questions.some(({ type }) => type === "noul");

/** The controls for the edit's questions: the threshold shows only while a noul question uses it. */
export function audioSettings(questions: AudioQuestion[]): ServiceSettingsSchema {
  const { threshold, ...rest } = AUDIO_SETTINGS;
  return usesThreshold(questions) ? { ...rest, threshold } : rest;
}

const typed = (value: string): number | undefined => (value.trim() ? Number(value) : undefined);

/** The edit's values for `audioSettings`. An empty number shows as unset. */
export function audioSettingValues({ wholeTurn, clipSeconds, thresholdPercent }: PresetEdit): ServiceSettingValues {
  return { end_of_turn: !wholeTurn, clip_seconds: typed(clipSeconds), threshold: typed(thresholdPercent) };
}

const FIELDS: Record<string, "clipSeconds" | "thresholdPercent"> = {
  clip_seconds: "clipSeconds", threshold: "thresholdPercent",
};

/** The fields of the edit that a change to one of `audioSettings` sets. */
export function audioSettingChange(name: string, value: unknown): Partial<PresetEdit> {
  if (name === "end_of_turn") return { wholeTurn: !value };
  return { [FIELDS[name]]: typeof value === "number" ? String(value) : "" };
}

function numberError(value: string, [low, high]: readonly [number, number], what: string): string {
  const number = Number(value);
  return value.trim() && number >= low && number <= high ? "" : `${what} must be ${low} to ${high}.`;
}

/** Return why the edit cannot be sent, or an empty string when it can. */
export function questionsError({ wholeTurn, clipSeconds, thresholdPercent, questions, guidance }: PresetEdit): string {
  const numbers = (wholeTurn ? "" : numberError(clipSeconds, CLIP_SECONDS, "The seconds Hume hears"))
    || (usesThreshold(questions) ? numberError(thresholdPercent, [0, 100], "The yes/no threshold") : "");
  if (numbers) return numbers;
  if (guidance.trim().length > MAX_GUIDANCE_CHARS) return `The guidance must be at most ${MAX_GUIDANCE_CHARS} characters.`;
  if (questions.length === 0) return "Add at least one question.";
  if (questions.length > MAX_AUDIO_QUESTIONS) return `Hume answers at most ${MAX_AUDIO_QUESTIONS} questions.`;
  const ids = new Set<string>();
  for (const question of questions) {
    if (!QUESTION_ID.test(question.id)) {
      return `"${question.id}" must start with a lowercase letter and use only a-z, 0-9 and _, up to 40 characters.`;
    }
    if (ids.has(question.id)) return `"${question.id}" is used twice.`;
    ids.add(question.id);
    const error = questionError(question);
    if (error) return error;
  }
  return "";
}

/** Return the question in Hume's format, trimmed. */
export function toHumeQuestion({ type, instructions, yes, no, options, levels }: AudioQuestion): HumeQuestion {
  const base = { instructions: instructions.trim() };
  if (type === "choice") {
    return {
      ...base, type,
      criteria: options.map(({ name, description }) =>
        (description.trim() ? { name: name.trim(), description: description.trim() } : { name: name.trim() })),
    };
  }
  if (type === "score") return { ...base, type, criteria: levels.map((level) => level.trim()) };
  const criteria = { ...(yes.trim() && { true: yes.trim() }), ...(no.trim() && { false: no.trim() }) };
  return Object.keys(criteria).length ? { ...base, type, criteria } : { ...base, type };
}

/** Build what the server receives as `hume_audio_decisions`. */
export function humeAudioDecisionsChoice(
  model: HumeModel,
  preset: HumePreset | undefined,
  { wholeTurn, clipSeconds, thresholdPercent, questions, guidance }: PresetEdit,
): HumeAudioDecisionsChoice {
  if (model === "none" || !preset) return { model: "none" };
  return {
    model: "hume",
    preset: preset.id,
    clip_seconds: wholeTurn ? null : Number(clipSeconds),
    // A threshold that no question uses is hidden and may hold anything, so the preset's own is sent.
    threshold: usesThreshold(questions) ? Number(thresholdPercent) / 100 : preset.threshold,
    questions: Object.fromEntries(questions.map((question) => [question.id, toHumeQuestion(question)])),
    guidance: guidance.trim(),
  };
}

/** Whether two edits hold the same values. */
export function sameEdit(a: PresetEdit, b: PresetEdit): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

const isString = (value: unknown): value is string => typeof value === "string";
const isRecord = (value: unknown): value is Record<string, unknown> => typeof value === "object" && value !== null;

function isQuestion(value: unknown): value is AudioQuestion {
  return isRecord(value) && isString(value.id) && isString(value.instructions)
    && PRIMITIVES.includes(value.type as Primitive)
    && isString(value.yes) && isString(value.no)
    && Array.isArray(value.options)
    && value.options.every((option) => isRecord(option) && isString(option.name) && isString(option.description))
    && Array.isArray(value.levels) && value.levels.every(isString);
}

/** The saved edits from browser storage, keyed by preset. An entry that is malformed or not sendable is dropped. */
export function parseSavedEdits(raw: unknown): Record<string, PresetEdit> {
  if (!isRecord(raw)) return {};
  return Object.fromEntries(Object.entries(raw).flatMap(([presetId, value]) => {
    if (!isRecord(value) || !isString(value.guidance)) return [];
    if (typeof value.wholeTurn !== "boolean" || !isString(value.clipSeconds) || !isString(value.thresholdPercent)) return [];
    if (!Array.isArray(value.questions) || !value.questions.every(isQuestion)) return [];
    const edit: PresetEdit = {
      wholeTurn: value.wholeTurn,
      clipSeconds: value.clipSeconds,
      thresholdPercent: value.thresholdPercent,
      questions: value.questions,
      guidance: value.guidance,
    };
    return questionsError(edit) ? [] : [[presetId, edit]];
  }));
}

/** One answer as the transcript shows it, such as `anger 71%`, `tone warm 54%`, or `pace 2.9 of 4`. */
export interface HumeAnswer {
  name: string;
  value: string;
}

/** The RTVI server message type that carries each turn's answers. */
export const HUME_ANSWERS_MESSAGE = "hume-audio-decisions";

/** The answers of a `hume-audio-decisions` server message. Empty for any other message or a malformed one. */
export function humeAnswers(message: Record<string, unknown>): HumeAnswer[] {
  if (message.type !== HUME_ANSWERS_MESSAGE || !Array.isArray(message.answers)) return [];
  return message.answers.filter((answer): answer is HumeAnswer =>
    isRecord(answer) && isString(answer.name) && isString(answer.value));
}
