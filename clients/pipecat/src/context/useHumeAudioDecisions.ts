// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { useCallback, useMemo, useState } from "react";
import { useHumeAudioDecisions as useHumeAudioDecisionsCatalog, type DeploymentOption } from "../api";
import {
  humeAudioDecisionsChoice, parseSavedEdits, presetEdit, questionsError, sameEdit,
  type HumeAudioDecisionsChoice, type HumeModel, type HumePreset, type PresetEdit,
} from "../lib/humeAudioDecisions";
import { readLSString, writeLSJson } from "../utils";

/** The example capability that offers Hume Audio Decisions. */
export const HUME_CAPABILITY = "hume_audio_decisions";
const STORAGE_KEY = "nvidia-voice-agent-hume-audio-decisions";
const NO_PRESETS: HumePreset[] = [];
const NO_EDIT: PresetEdit = { wholeTurn: true, clipSeconds: "", thresholdPercent: "", questions: [], guidance: "" };

function readSavedEdits(): Record<string, PresetEdit> {
  try {
    return parseSavedEdits(JSON.parse(readLSString(STORAGE_KEY) || "null"));
  } catch {
    return {};
  }
}

export interface HumeAudioDecisionsState {
  /** Whether the example offers Hume Audio Decisions. Without it, the Services tab hides the section. */
  offered: boolean;
  presets: HumePreset[];
  /** Whether the preset list failed to load: Hume cannot start a session until it does, and None still can. */
  presetsFailed: boolean;
  /** Undefined until the server says whether it has `HUME_API_KEY`. False when it cannot say. */
  humeAvailable: boolean | undefined;
  model: HumeModel;
  preset: HumePreset | undefined;
  /** The fields as the Services tab shows them, saved or not. */
  draft: PresetEdit;
  /** Whether the draft differs from what the next session uses. */
  unsaved: boolean;
  /** Whether the draft differs from the preset's own values. */
  changedFromPreset: boolean;
  /** Why the draft cannot be saved. Empty when it can. */
  error: string;
  /**
   * What the next session is started with: the saved values. Undefined until the server says whether Hume is
   * available, and while Hume is chosen without a preset list, as before it loads or when it fails.
   */
  choice: HumeAudioDecisionsChoice | undefined;
  selectModel: (model: HumeModel) => void;
  selectPreset: (id: string) => void;
  /** Change some fields of the draft. */
  editDraft: (fields: Partial<PresetEdit>) => void;
  save: () => void;
  discard: () => void;
  resetToPreset: () => void;
}

/**
 * Hume or none, the preset, and its audio, threshold, questions, and guidance.
 *
 * Field changes stay in a draft per preset until `save`, which stores them in this browser. Sessions use the saved
 * values, or the preset's own. Hume is the default when the server has `HUME_API_KEY`, and none otherwise.
 */
export function useHumeAudioDecisions(example: DeploymentOption | undefined): HumeAudioDecisionsState {
  const offered = example?.capabilities?.includes(HUME_CAPABILITY) ?? false;
  const { data: catalog, isError: catalogFailed } = useHumeAudioDecisionsCatalog(example?.key ?? "", offered);
  const presets = catalog?.presets ?? NO_PRESETS;
  // A catalog that failed to load does not offer Hume, so None keeps Connect usable.
  const humeAvailable = catalog?.hume_available ?? (catalogFailed ? false : undefined);
  const [chosenModel, setChosenModel] = useState<HumeModel>();
  const [chosenPreset, setChosenPreset] = useState("");
  const [saved, setSaved] = useState<Record<string, PresetEdit>>(readSavedEdits);
  const [drafts, setDrafts] = useState<Record<string, PresetEdit>>({});

  const model: HumeModel = humeAvailable ? (chosenModel ?? "hume") : "none";
  const preset = presets.find((item) => item.id === chosenPreset) ?? presets.find((item) => item.default) ?? presets[0];
  const original = useMemo(() => (preset ? presetEdit(preset) : NO_EDIT), [preset]);
  const current = (preset && saved[preset.id]) || original;
  const draft = (preset && drafts[preset.id]) || current;
  const unsaved = !sameEdit(draft, current);
  const error = questionsError(draft);
  const choice = useMemo(
    // A missing preset list is not a choice of None.
    () => (humeAvailable === undefined || (model === "hume" && !preset)
      ? undefined
      : humeAudioDecisionsChoice(model, preset, current)),
    [humeAvailable, model, preset, current],
  );

  const selectModel = useCallback((next: HumeModel) => setChosenModel(next), []);
  const selectPreset = useCallback((id: string) => setChosenPreset(id), []);
  const setDraft = useCallback((next: PresetEdit) => {
    if (preset) setDrafts((previous) => ({ ...previous, [preset.id]: next }));
  }, [preset]);
  const editDraft = useCallback((fields: Partial<PresetEdit>) => setDraft({ ...draft, ...fields }), [setDraft, draft]);
  const discard = useCallback(() => {
    if (!preset) return;
    setDrafts((previous) => Object.fromEntries(Object.entries(previous).filter(([id]) => id !== preset.id)));
  }, [preset]);
  const save = useCallback(() => {
    if (!preset || questionsError(draft)) return;
    // The preset's own values are not stored, so a later change to the preset reaches this browser.
    const rest = Object.fromEntries(Object.entries(saved).filter(([id]) => id !== preset.id));
    const next = sameEdit(draft, original) ? rest : { ...rest, [preset.id]: draft };
    setSaved(next);
    writeLSJson(STORAGE_KEY, next);
    discard();
  }, [preset, draft, original, saved, discard]);
  const resetToPreset = useCallback(() => setDraft(original), [setDraft, original]);

  return useMemo(() => ({
    offered, presets, presetsFailed: catalogFailed, humeAvailable, model, preset, draft, unsaved,
    changedFromPreset: !sameEdit(draft, original), error, choice,
    selectModel, selectPreset, editDraft, save, discard, resetToPreset,
  }), [offered, presets, catalogFailed, humeAvailable, model, preset, draft, unsaved, original, error, choice,
       selectModel, selectPreset, editDraft, save, discard, resetToPreset]);
}
