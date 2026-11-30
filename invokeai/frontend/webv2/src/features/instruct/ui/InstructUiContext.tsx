import type { ImageWithDims } from '@features/generation/contracts';
import type { InstructTreeView, InstructWidgetValues } from '@features/instruct/core/types';
import type { ComponentType, ReactNode } from 'react';

import { createContext, use, useMemo } from 'react';

/** How far a running variant has come, as the backend reports it. */
export interface InstructNodeProgress {
  /** The latest denoise preview; null or absent until the first one arrives. */
  image?: { dataUrl: string; height: number; width: number } | null;
  /** 0..1, or null while indeterminate. */
  percentage: number | null;
}

/** What the workbench fills in; the callbacks are stable for a project, so tiles and steps can be memoized on them. */
export interface InstructUiActions {
  /** Stops waiting for a step whose run this browser does not hold; the run itself is not stopped. */
  abandonStep(stepId: string): void;
  /** Stops the run of a step still waiting or running. */
  cancelStep(stepId: string): void;
  /**
   * Deletes a mask the composer no longer holds, if this tab uploaded it for the project, never sent it, and no usage
   * check finds it anywhere; anything else, and a failed check or delete, leaves it where it is.
   */
  discardMask(imageName: string): void;
  /** Reveals an edit result in the viewer. */
  openImage(imageName: string): void;
  patchValues(
    values: Partial<InstructWidgetValues> | ((current: InstructWidgetValues) => Partial<InstructWidgetValues>)
  ): void;
  /** The widget's values as they are now, without subscribing, for writes that complete later. */
  readValues(): InstructWidgetValues;
  reportError(message: string): void;
  /** Clears the edit history and the widget's values (the caller has confirmed); a history this version cannot read stays. */
  reset(): void;
  /** Runs a step's own instruction and references again under its parent, as a new step; the composer is left alone. */
  runAgain(nodeId: string): Promise<void>;
  selectChild(branchId: string, childId: string): void;
  /** Starts the history from an image, replacing the one there (the caller has confirmed). */
  startFromImage(image: ImageWithDims): void;
  /** Queues the instruction in the composer as the next step. */
  submit(): Promise<void>;
  /** Uploads a pasted or dropped file to the gallery's current board; null when it was refused. */
  uploadFile(file: File): Promise<ImageWithDims | null>;
  /** Stores a painted mask where no gallery view lists it; null when the upload failed (reported already). */
  uploadMask(mask: Blob): Promise<ImageWithDims | null>;
}

/** Workbench supplies this port: the edit tree, the queue and the project belong to it, and features cannot import it. */
export interface InstructUiAdapter extends InstructUiActions {
  /** There is a history or a changed value that a reset would clear (an unreadable history counts: reset reports it). */
  /** The user's choice to smooth denoise previews rather than show them pixelated. */
  antialiasProgressImages: boolean;
  canReset: boolean;
  /** The project holds an edit history this version cannot read; none can be started over it. */
  hasUnreadableHistory: boolean;
  /** Images the history names that the gallery no longer has, as far as they have been looked up. */
  missingImages: ReadonlySet<string>;
  /** The backend item now making each pending variant of a running step, by node id; a queued one has none yet. */
  nodeItemIds: Readonly<Record<string, number>>;
  /**
   * Renders its children with the live progress of one backend item (null while it only waits or has no item). A
   * component, so each tile subscribes to its own item and the chat does not render on every progress event.
   */
  ItemProgress: ComponentType<{ children: (progress: InstructNodeProgress | null) => ReactNode; itemId?: number }>;
  /** How the paste shortcut reads on this platform. */
  pasteShortcut: string;
  projectId: string;
  /** Where each unfinished step's run stands. */
  stepRuns: Readonly<Record<string, 'queued' | 'running'>>;
  /** The readable edit tree; null while there is none or the stored one is kept unread. */
  tree: InstructTreeView | null;
  /** The widget's values following the installed models (an uninstalled model gives way to an installed one). */
  values: InstructWidgetValues;
}

const InstructUiContext = createContext<InstructUiAdapter | null>(null);
/** Separate from the values so components that only act do not render on every edit. */
const InstructActionsContext = createContext<InstructUiActions | null>(null);

export const InstructUiProvider = ({ adapter, children }: { adapter: InstructUiAdapter; children: ReactNode }) => {
  const {
    abandonStep,
    cancelStep,
    discardMask,
    openImage,
    patchValues,
    readValues,
    reportError,
    reset,
    runAgain,
    selectChild,
    startFromImage,
    submit,
    uploadFile,
    uploadMask,
  } = adapter;
  const actions = useMemo<InstructUiActions>(
    () => ({
      abandonStep,
      cancelStep,
      discardMask,
      openImage,
      patchValues,
      readValues,
      reportError,
      reset,
      runAgain,
      selectChild,
      startFromImage,
      submit,
      uploadFile,
      uploadMask,
    }),
    [
      abandonStep,
      cancelStep,
      discardMask,
      openImage,
      patchValues,
      readValues,
      reportError,
      reset,
      runAgain,
      selectChild,
      startFromImage,
      submit,
      uploadFile,
      uploadMask,
    ]
  );

  return (
    <InstructActionsContext value={actions}>
      <InstructUiContext value={adapter}>{children}</InstructUiContext>
    </InstructActionsContext>
  );
};

export const useInstructUi = (): InstructUiAdapter => {
  const adapter = use(InstructUiContext);

  if (!adapter) {
    throw new Error('Edit UI requires an App-composed InstructUiProvider.');
  }

  return adapter;
};

export const useInstructActions = (): InstructUiActions => {
  const actions = use(InstructActionsContext);

  if (!actions) {
    throw new Error('Edit UI requires an App-composed InstructUiProvider.');
  }

  return actions;
};
