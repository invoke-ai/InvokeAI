import type { LayoutPresetId } from '@workbench/layoutContracts';
import type { AccountState, Project } from '@workbench/projectContracts';
import type { WorkbenchSnapshot } from '@workbench/workbenchStore';

import { shallowEqual } from '@platform/state/selectors';
import {
  areLayoutPresetSnapshotsEqual,
  createLayoutPresetSnapshot,
  getUnsavedInactiveLayoutPresetIds,
  resolveSavedLayoutPreset,
} from '@workbench/layoutPresetSnapshots';
import { useDebouncedWorkbenchSelector, useWorkbenchSelector } from '@workbench/WorkbenchContext';
import { useMemo } from 'react';

/** How long the live layout must hold still before the drift dot reacts. */
const DRIFT_SETTLE_MS = 250;

/** Whose drift it is travels with it, so a value is never read as another preset's or project's. */
interface DriftSelection {
  hasDrifted: boolean;
  presetId: LayoutPresetId;
  projectId: string;
}

const isSameDrift = (left: DriftSelection, right: DriftSelection): boolean =>
  left.hasDrifted === right.hasDrifted && left.presetId === right.presetId && left.projectId === right.projectId;

// Debouncing smooths a gesture within one layout; arriving on another preset or project shows its state at once.
const isNewSubject = (previous: DriftSelection, next: DriftSelection): boolean =>
  previous.presetId !== next.presetId || previous.projectId !== next.projectId;

// Keep selector identities stable because drift comparison serializes the entire arrangement.
const selectActiveLayoutPresetId = (snapshot: WorkbenchSnapshot): LayoutPresetId =>
  snapshot.activeProject.layout.presetId;
const selectPresetWorkingLayouts = (snapshot: WorkbenchSnapshot) => snapshot.activeProject.presetWorkingLayouts;
const selectAccount = (snapshot: WorkbenchSnapshot) => snapshot.account;

type DriftInputs = readonly [
  account: WorkbenchSnapshot['account'],
  projectId: string,
  layout: Project['layout'],
  widgetRegions: Project['widgetRegions'],
  floatingWidgets: Project['floatingWidgets'],
  widgetInstances: Project['widgetInstances'],
];

const getDriftInputs = ({ account, activeProject }: WorkbenchSnapshot): DriftInputs => [
  account,
  activeProject.id,
  activeProject.layout,
  activeProject.widgetRegions,
  activeProject.floatingWidgets,
  activeProject.widgetInstances,
];

// The selector runs on every store change, but drift reads only the arrangement and the saved presets, so unrelated
// edits (prompts, queue, canvas) reuse the last comparison instead of rebuilding and normalizing both snapshots.
const createDriftSelector = (): ((snapshot: WorkbenchSnapshot) => DriftSelection) => {
  let last: { inputs: DriftInputs; selection: DriftSelection } | undefined;

  return (snapshot) => {
    const inputs = getDriftInputs(snapshot);

    if (last && inputs.every((input, index) => input === last?.inputs[index])) {
      return last.selection;
    }

    const { account, activeProject } = snapshot;
    const activePreset = resolveSavedLayoutPreset(account, activeProject.layout.presetId);
    const selection = {
      hasDrifted: !areLayoutPresetSnapshotsEqual(createLayoutPresetSnapshot(activeProject), activePreset.snapshot),
      presetId: activeProject.layout.presetId,
      projectId: activeProject.id,
    };

    last = { inputs, selection };

    return selection;
  };
};

/** Read active preset immediately so the pressed tab acknowledges before debounced drift settles. */
export const useActiveLayoutPresetId = (): LayoutPresetId =>
  useWorkbenchSelector(selectActiveLayoutPresetId, Object.is);

/** Debounce drift across multi-dispatch gestures so only the settled arrangement changes the indicator. */
const useHasLayoutDrifted = (): boolean => {
  const selectDrift = useMemo(() => createDriftSelector(), []);

  return useDebouncedWorkbenchSelector(selectDrift, DRIFT_SETTLE_MS, isSameDrift, isNewSubject).hasDrifted;
};

const areAccountPresetsEqual = (left: AccountState, right: AccountState): boolean =>
  shallowEqual({ ...left, activeLayoutPresetId: null }, { ...right, activeLayoutPresetId: null });

export const usePresetAccount = (): AccountState => useWorkbenchSelector(selectAccount, areAccountPresetsEqual);

/** Presets the active project arranges differently from how they are saved: the active one by drift, others by copy. */
export const useUnsavedLayoutPresetIds = (): ReadonlySet<LayoutPresetId> => {
  const presetWorkingLayouts = useWorkbenchSelector(selectPresetWorkingLayouts, Object.is);
  const account = usePresetAccount();
  const presetId = useActiveLayoutPresetId();
  const hasDrifted = useHasLayoutDrifted();
  // Joined, so a switch that leaves the same presets unsaved keeps the set's identity.
  const key = useMemo(
    () =>
      [...getUnsavedInactiveLayoutPresetIds(presetWorkingLayouts, presetId, account), ...(hasDrifted ? [presetId] : [])]
        .sort()
        .join(),
    [account, hasDrifted, presetId, presetWorkingLayouts]
  );

  return useMemo(() => new Set(key.split(',')), [key]);
};
