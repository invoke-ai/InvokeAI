import type { GalleryItemRef } from '@features/gallery/contracts';
import type { QueueItem } from '@features/queue/contracts';
import type { ProjectGraphState, ProjectWorkflowEntry, ProjectWorkflowSource } from '@features/workflow/core/types';
import type { WorkflowLibrarySort, WorkflowLibrarySortDirection } from '@features/workflow/data/libraryBrowseStore';
import type { WorkflowLibraryCardSize } from '@features/workflow/ui/library/workflowThumbnail';
import type { ResolvedValues } from '@platform/core/resolvedValues';
import type { WorkbenchThemeId } from '@theme/themes';
import type { ComponentType, ReactNode } from 'react';

import { useExternalStoreSelector, type EqualityFn } from '@platform/state/selectors';
import { createContext, use, useCallback, useSyncExternalStore } from 'react';

import type {
  WorkflowCommands,
  WorkflowInvocationSourceId,
  WorkflowNodeExecutionState,
  WorkflowPerfSource,
  WorkflowWidgetCommands,
} from './contracts';

/** How workflow thumbnails sit in their 3:2 box: cropped to fill it, or letterboxed whole. */
export type WorkflowThumbnailFit = 'cover' | 'contain';

export type WorkflowLibraryLayout = 'grid' | 'list';

export interface WorkflowPreferences {
  reduceMotion: boolean;
  themeId: WorkbenchThemeId;
  workflowEdgeStyle: 'curved' | 'square';
  workflowEdgesBehindNodes: boolean;
  workflowGroupNodesByCategory: boolean;
  workflowLibraryCardSize: WorkflowLibraryCardSize;
  workflowLibraryLayout: WorkflowLibraryLayout;
  workflowLibrarySort: WorkflowLibrarySort;
  workflowLibrarySortDirection: WorkflowLibrarySortDirection;
  workflowLibraryThumbnailFit: WorkflowThumbnailFit;
  workflowShowMinimap: boolean;
  workflowSnapToGrid: boolean;
  workflowValidateConnections: boolean;
}

/** How the project's own persistence stands; the editor shows it beside the library actions. */
export interface WorkflowProjectPersistence {
  status: 'pending' | 'saving' | 'saved' | 'error' | 'conflict';
  /** False when browser recovery storage is unavailable, so a pending save has no local safety net. */
  hasLocalRecovery: boolean;
  lastSavedAt: string | null;
  error: string | null;
}

export interface WorkflowProjectSnapshot {
  /** The board Auto board fields take now; null or `none` is Uncategorized. Invoke's readiness reads the same one. */
  autoBoardId: string | null;
  galleryValues: ResolvedValues;
  id: string;
  /** Whether the node editor is on screen; absent where the host has no layout to answer from. */
  isEditorShown?: boolean;
  isWorkflowRunning: boolean;
  /** Queue items owned by this project, used by live queue session selectors. */
  queueItems: readonly QueueItem[];
  /** The active workflow's editable document. */
  projectGraph: ProjectGraphState;
  /** The active workflow's entry: its document plus source and run metadata. */
  activeWorkflow: ProjectWorkflowEntry;
  activeWorkflowId: string;
  /** Whether the active workflow's session history has an edit to undo or redo. */
  canRedo: boolean;
  canUndo: boolean;
  /** Every workflow the project owns, in collection order; entries keep identity until edited. */
  workflows: readonly ProjectWorkflowEntry[];
  workflowValues: Record<string, unknown>;
}

export interface WorkflowCapabilities {
  /** Whether this account may install node packs, so a missing node type can lead to the Nodes Manager. */
  canManageNodes: boolean;
  canUseCache: boolean;
}

export interface WorkflowReadPort<Snapshot> {
  getSnapshot(): Snapshot;
  subscribe(listener: () => void): () => void;
}

export interface WorkflowGraphPreviewPort {
  focusSource(sourceId?: WorkflowInvocationSourceId): void; // reveal the source's widget (provenance links)
  openWorkflowEditor(): void; // reveal the workflow editor widget
  /** Forks a document into a fresh project; a library source travels with it so the copy can update its template. */
  openDocumentInNewProject(document: ProjectGraphState, label: string, source?: ProjectWorkflowSource): void;
}

/** This UI port preserves dependency direction: Workflow cannot import Workbench. */
export interface WorkflowUiAdapter {
  /** Keycaps for a hotkey command's first effective binding, as the command palette shows them; nothing when unbound. */
  CommandShortcut: ComponentType<{ commandId: string }>;
  capabilities: WorkflowReadPort<WorkflowCapabilities>;
  preferences: WorkflowReadPort<WorkflowPreferences>;
  project: WorkflowReadPort<WorkflowProjectSnapshot>;
  persistence: WorkflowReadPort<WorkflowProjectPersistence>;
  commands: WorkflowCommands;
  widgets: WorkflowWidgetCommands;
  getProjectGraph(): ProjectGraphState;
  /** Saves the library's and the editor's account-bound display choices. */
  setPreferences(
    patch: Partial<
      Pick<
        WorkflowPreferences,
        | 'workflowLibraryCardSize'
        | 'workflowLibraryLayout'
        | 'workflowLibrarySort'
        | 'workflowLibrarySortDirection'
        | 'workflowLibraryThumbnailFit'
        | 'workflowShowMinimap'
      >
    >
  ): void;
  notifications: {
    error(title: string, message?: string): void;
    info(title: string, message?: string): void;
    success(title: string, message?: string): void;
  };
  performance: {
    mark(name: string, source: WorkflowPerfSource): void;
    measure(name: string, start: string, source: WorkflowPerfSource, end?: string): void;
    time<T>(name: string, source: WorkflowPerfSource, callback: () => T): T;
  };
  /** Raises the gallery and selects the item, as the other media fields' find buttons do. */
  findInGallery(ref: GalleryItemRef): void;
  /** Leaves the editor for the model manager's Add Models section, searching for `query`. */
  openAddModels(query: string): void;
  /** Leaves the editor for the Nodes Manager, where node packs are installed. */
  openNodesManager(): void;
  nodeExecution: {
    get(nodeId: string): WorkflowNodeExecutionState | null;
    subscribe(nodeId: string, listener: () => void): () => void;
    /** Which project workflow the tracked run came from; progress for another copy stays out of this editor. */
    getOrigin(): { projectId: string; workflowId: string } | null;
    subscribeOrigin(listener: () => void): () => void;
  };
}

const WorkflowUiContext = createContext<WorkflowUiAdapter | null>(null);
const WorkflowGraphPreviewContext = createContext<WorkflowGraphPreviewPort | null>(null);

export const WorkflowUiProvider = ({ adapter, children }: { adapter: WorkflowUiAdapter; children: ReactNode }) => (
  <WorkflowUiContext value={adapter}>{children}</WorkflowUiContext>
);

export const WorkflowGraphPreviewProvider = ({
  adapter,
  children,
}: {
  adapter: WorkflowGraphPreviewPort;
  children: ReactNode;
}) => <WorkflowGraphPreviewContext value={adapter}>{children}</WorkflowGraphPreviewContext>;

export const useWorkflowUi = (): WorkflowUiAdapter => {
  const adapter = use(WorkflowUiContext);

  if (!adapter) {
    throw new Error('Workflow UI requires an App-composed WorkflowUiProvider.');
  }

  return adapter;
};

export const useWorkflowProjectSelector = <Selected,>(
  selector: (project: WorkflowProjectSnapshot) => Selected,
  isEqual?: EqualityFn<Selected>
): Selected => {
  const { project } = useWorkflowUi();
  return useExternalStoreSelector(project.subscribe, project.getSnapshot, selector, isEqual);
};

export const useWorkflowHostCommands = () => {
  const ui = useWorkflowUi();
  return { widgets: ui.widgets, workflows: ui.commands };
};

export const useWorkflowPreferencesSelector = <Selected,>(
  selector: (preferences: WorkflowPreferences) => Selected,
  isEqual?: EqualityFn<Selected>
): Selected => {
  const { preferences } = useWorkflowUi();
  return useExternalStoreSelector(preferences.subscribe, preferences.getSnapshot, selector, isEqual);
};

export const useWorkflowCapabilitiesSelector = <Selected,>(
  selector: (capabilities: WorkflowCapabilities) => Selected,
  isEqual?: EqualityFn<Selected>
): Selected => {
  const { capabilities } = useWorkflowUi();
  return useExternalStoreSelector(capabilities.subscribe, capabilities.getSnapshot, selector, isEqual);
};

export const useWorkflowGraphPreview = (): WorkflowGraphPreviewPort => {
  const graphPreview = use(WorkflowGraphPreviewContext);
  if (!graphPreview) {
    throw new Error('Workflow graph preview requires an App-composed WorkflowGraphPreviewProvider.');
  }
  return graphPreview;
};

export const useWorkflowNotifications = () => useWorkflowUi().notifications;

export const useOpenAddModels = (): ((query: string) => void) => useWorkflowUi().openAddModels;

export const useOpenNodesManager = (): (() => void) => useWorkflowUi().openNodesManager;

export const useWorkflowPersistenceSelector = <Selected,>(
  selector: (persistence: WorkflowProjectPersistence) => Selected,
  isEqual?: EqualityFn<Selected>
): Selected => {
  const { persistence } = useWorkflowUi();
  return useExternalStoreSelector(persistence.subscribe, persistence.getSnapshot, selector, isEqual);
};

const useNodeExecutionSource = (nodeId: string) => {
  const { nodeExecution, project } = useWorkflowUi();
  const subscribe = useCallback(
    (listener: () => void) => {
      const unsubscribers = [
        nodeExecution.subscribe(nodeId, listener),
        nodeExecution.subscribeOrigin(listener),
        project.subscribe(listener),
      ];
      return () => unsubscribers.forEach((unsubscribe) => unsubscribe());
    },
    [nodeExecution, nodeId, project]
  );
  const getSnapshot = useCallback((): WorkflowNodeExecutionState | null => {
    const origin = nodeExecution.getOrigin();
    const snapshot = project.getSnapshot();
    return origin && origin.projectId === snapshot.id && origin.workflowId === snapshot.activeWorkflowId
      ? nodeExecution.get(nodeId)
      : null;
  }, [nodeExecution, nodeId, project]);
  return { getSnapshot, subscribe };
};

/** A node's execution state, only while the tracked run originated from the workflow this editor shows. */
export const useWorkflowNodeExecutionState = (nodeId: string): WorkflowNodeExecutionState | null => {
  const { getSnapshot, subscribe } = useNodeExecutionSource(nodeId);
  return useSyncExternalStore(subscribe, getSnapshot, getSnapshot);
};

/** One part of a node's execution state, so progress ticks render only the components that show progress. */
export const useWorkflowNodeExecutionSelector = <Selected,>(
  nodeId: string,
  selector: (execution: WorkflowNodeExecutionState | null) => Selected,
  isEqual?: EqualityFn<Selected>
): Selected => {
  const { getSnapshot, subscribe } = useNodeExecutionSource(nodeId);
  return useExternalStoreSelector(subscribe, getSnapshot, selector, isEqual);
};
