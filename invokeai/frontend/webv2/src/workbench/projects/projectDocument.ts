import type { ResultDestination } from '@workbench/invocationContracts';
import type { Project } from '@workbench/projectContracts';
import type { ProjectWorkflowCollection } from '@workbench/projectWorkflows';
import type { LayeredSettingKey } from '@workbench/settings/projectSettings';

import { stripInfiniteWindowAnchor, stripSessionScopedGallerySearch } from '@features/gallery/contracts';
import { migrateProjectGraphToCollection, normalizeProjectWorkflowCollection } from '@workbench/projectWorkflows';
import { getLayeredSettings } from '@workbench/settings/projectSettings';

import { PROJECT_DOCUMENT_SCHEMA_VERSION } from './documentSchemaVersion';

/** Keep document codecs reducer-free; load rehydration lazily. */

export const PROJECT_DOCUMENT_MAX_BYTES = 32 * 1024 * 1024;

export type ProjectDocumentV3 = Omit<
  Pick<
    Project,
    | 'canvas'
    | 'floatingWidgets'
    | 'id'
    | 'invocation'
    | 'lastFloatingGeometry'
    | 'layout'
    | 'name'
    | 'presetWorkingLayouts'
    | 'promptHistory'
    | 'sequence'
    | 'settings'
    | 'widgetGraphs'
    | 'widgetInstances'
    | 'widgetRegions'
  >,
  'floatingWidgets' | 'lastFloatingGeometry' | 'presetWorkingLayouts'
> & {
  documentSchemaVersion: typeof PROJECT_DOCUMENT_SCHEMA_VERSION;
  floatingWidgets?: Project['floatingWidgets'];
  lastFloatingGeometry?: Project['lastFloatingGeometry'];
  /** Optional and additive, so schema 3 holds: a build that predates it ignores it and leaves it out of its next save. */
  presetWorkingLayouts?: Project['presetWorkingLayouts'];
  /** Additive; an older build drops it, and the next load coerces again (accepted: pins equal to the built-in). */
  settingsLayering?: number;
  workflows: ProjectWorkflowCollection;
};

/** Newer builds re-run steps above this on documents they already migrated: every step must be idempotent. */
export const SETTINGS_LAYERING_VERSION = 1;

export const stripSessionScopedGalleryState = (project: Project): Project => {
  let didChange = false;
  const widgetInstances = Object.fromEntries(
    Object.entries(project.widgetInstances).map(([instanceId, instance]) => {
      if (instance.typeId !== 'gallery') {
        return [instanceId, instance];
      }
      const values = instance.state.values;
      const strippedValues = stripSessionScopedGallerySearch(values);
      const strippedAnchorValues = stripInfiniteWindowAnchor(strippedValues ?? values);
      if (strippedValues === null && strippedAnchorValues === null) {
        return [instanceId, instance];
      }
      didChange = true;
      return [
        instanceId,
        { ...instance, state: { ...instance.state, values: strippedAnchorValues ?? strippedValues ?? values } },
      ];
    })
  );

  return didChange ? { ...project, widgetInstances } : project;
};

/** An allowlist of editable fields; queue runs, events, undo and workflow histories never appear. */
export const serializeProjectDocumentV3 = (project: Project): ProjectDocumentV3 => {
  const persistent = stripSessionScopedGalleryState(project);
  const document: ProjectDocumentV3 = {
    canvas: persistent.canvas,
    documentSchemaVersion: PROJECT_DOCUMENT_SCHEMA_VERSION,
    ...(persistent.floatingWidgets ? { floatingWidgets: persistent.floatingWidgets } : {}),
    id: persistent.id,
    invocation: persistent.invocation,
    ...(persistent.lastFloatingGeometry ? { lastFloatingGeometry: persistent.lastFloatingGeometry } : {}),
    layout: persistent.layout,
    name: persistent.name,
    ...(persistent.presetWorkingLayouts ? { presetWorkingLayouts: persistent.presetWorkingLayouts } : {}),
    promptHistory: persistent.promptHistory,
    ...(persistent.sequence !== undefined ? { sequence: persistent.sequence } : {}),
    settings: persistent.settings,
    settingsLayering: SETTINGS_LAYERING_VERSION,
    widgetGraphs: persistent.widgetGraphs,
    widgetInstances: persistent.widgetInstances,
    widgetRegions: persistent.widgetRegions,
    workflows: persistent.workflows,
  };

  return document;
};

type SerializedProjectDocumentV3 = Readonly<{ byteSize: number; document: ProjectDocumentV3; documentJson: string }>;

const utf8 = new TextEncoder();
/**
 * Projects are immutable per identity, so each serializes once however many saves and unload checkpoints read it, and
 * comparisons against an earlier result of the same project compare one string with itself. Callers never mutate it.
 */
const serializedProjects = new WeakMap<Project, SerializedProjectDocumentV3>();

export const serializeProjectDocumentV3Json = (project: Project): SerializedProjectDocumentV3 => {
  let serialized = serializedProjects.get(project);

  if (!serialized) {
    const document = serializeProjectDocumentV3(project);
    const documentJson = JSON.stringify(document);

    serialized = { byteSize: utf8.encode(documentJson).byteLength, document, documentJson };
    serializedProjects.set(project, serialized);
  }

  return serialized;
};

/** Keeps fields this client does not know, minus session state, stamped with the current schema. */
export const serializeProjectDocument = (project: Project): Record<string, unknown> => {
  const {
    events: _events,
    graphHistory: _graphHistory,
    queue: _queue,
    undoRedo: _undoRedo,
    workflowHistories: _workflowHistories,
    ...document
  } = stripSessionScopedGalleryState(project) as Project & { graphHistory?: unknown };

  return {
    ...document,
    documentSchemaVersion: PROJECT_DOCUMENT_SCHEMA_VERSION,
    settingsLayering: SETTINGS_LAYERING_VERSION,
  };
};

const KNOWN_DESTINATIONS: Record<ResultDestination, true> = { canvas: true, gallery: true, timeline: true };

/** A destination this build does not know (a newer build's) loads as Gallery, which takes every source's results. */
const normalizeInvocationDestination = (destination: unknown): ResultDestination =>
  typeof destination === 'string' && Object.hasOwn(KNOWN_DESTINATIONS, destination)
    ? (destination as ResultDestination)
    : 'gallery';

const normalizeInvocationSourceId = (sourceId: unknown): unknown => {
  if (sourceId === 'project-graph') {
    return 'workflow';
  }

  if (sourceId === 'canvas-fill') {
    return 'canvas';
  }

  return sourceId;
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const withoutBuiltInValues = (
  values: Record<string, unknown>,
  layered: Readonly<Record<string, LayeredSettingKey>>
): Record<string, unknown> | null => {
  const redundant = Object.keys(layered).filter(
    (key) => Object.hasOwn(values, key) && layered[key]!.read(values[key]) === layered[key]!.builtIn
  );
  if (redundant.length === 0) {
    return null;
  }
  const next = { ...values };
  for (const key of redundant) {
    delete next[key];
  }
  return next;
};

const coerceWidgetInstances = (instances: Record<string, unknown>): Record<string, unknown> | null => {
  const builtIns = getLayeredSettings().widgetValues;
  let didChange = false;
  const next: Record<string, unknown> = {};
  for (const [instanceId, instance] of Object.entries(instances)) {
    const owner = isRecord(instance) && typeof instance.typeId === 'string' ? builtIns[instance.typeId] : undefined;
    const state = isRecord(instance) ? instance.state : undefined;
    const values =
      owner && isRecord(state) && isRecord(state.values) ? withoutBuiltInValues(state.values, owner) : null;
    if (values && isRecord(state)) {
      didChange = true;
      next[instanceId] = { ...(instance as Record<string, unknown>), state: { ...state, values } };
    } else {
      next[instanceId] = instance;
    }
  }
  return didChange ? next : null;
};

const coerceProjectSettings = (settings: Record<string, unknown>): Record<string, unknown> => {
  const { antialiasProgressImages: _antialias, ...rest } = settings;
  return withoutBuiltInValues(rest, getLayeredSettings().projectSettings) ?? rest;
};

/** Without the marker, stored values equal to the built-in read as absent before layering, so they are dropped. */
const coerceSettingsLayering = (document: Record<string, unknown>): Record<string, unknown> => {
  if (typeof document.settingsLayering === 'number' && document.settingsLayering >= SETTINGS_LAYERING_VERSION) {
    return document;
  }
  const widgetInstances = isRecord(document.widgetInstances) ? coerceWidgetInstances(document.widgetInstances) : null;
  return {
    ...document,
    ...(isRecord(document.settings) ? { settings: coerceProjectSettings(document.settings) } : {}),
    settingsLayering: SETTINGS_LAYERING_VERSION,
    ...(widgetInstances ? { widgetInstances } : {}),
  };
};

export type ProjectDocumentMigration =
  | { status: 'migrated'; document: Record<string, unknown> }
  | { status: 'malformed'; reason: string };

/** Any supported older document comes out as schema 3; callers check for a future version first. */
export const migrateProjectDocument = (data: Record<string, unknown>): ProjectDocumentMigration => {
  const version = data.documentSchemaVersion;

  if (version !== undefined && version !== 2 && version !== PROJECT_DOCUMENT_SCHEMA_VERSION) {
    return { reason: `Unsupported project document schema ${String(version)}.`, status: 'malformed' };
  }

  if (typeof data.id !== 'string' || typeof data.name !== 'string' || !isRecord(data.layout)) {
    return { reason: 'The document is missing its project identity or layout.', status: 'malformed' };
  }

  const {
    events: _events,
    graphHistory: _graphHistory,
    invocation,
    projectGraph,
    queue: _queue,
    undoRedo: _undoRedo,
    workflowHistories: _workflowHistories,
    workflows,
    ...rest
  } = data;

  let collection: ProjectWorkflowCollection;

  if (version === PROJECT_DOCUMENT_SCHEMA_VERSION) {
    const normalized = normalizeProjectWorkflowCollection(workflows);

    if (!normalized) {
      return {
        reason: 'The workflow collection is malformed or names a missing active workflow.',
        status: 'malformed',
      };
    }

    collection = normalized;
  } else {
    const migrated = migrateProjectGraphToCollection(projectGraph);

    if (!migrated) {
      return { reason: 'The project graph is damaged.', status: 'malformed' };
    }

    collection = migrated;
  }

  return {
    document: {
      ...coerceSettingsLayering(rest),
      documentSchemaVersion: PROJECT_DOCUMENT_SCHEMA_VERSION,
      invocation: isRecord(invocation)
        ? {
            ...invocation,
            destination: normalizeInvocationDestination(invocation.destination),
            sourceId: normalizeInvocationSourceId(invocation.sourceId),
          }
        : invocation,
      workflows: collection,
    },
    status: 'migrated',
  };
};

const patchGalleryValues = (
  values: Record<string, unknown>,
  boardId: string,
  selectBoard: boolean
): Record<string, unknown> => ({
  ...values,
  projectBoardId: boardId,
  ...(selectBoard ? { selectedBoardId: boardId } : {}),
});

/** Cache the server-authoritative board ID; rehydration preserves the user's destination. */
export const applyAuthoritativeProjectBoard = (
  projectDocument: Record<string, unknown>,
  boardId: string,
  options: { selectBoard: boolean }
): Record<string, unknown> => {
  let hasChanged = false;
  const next: Record<string, unknown> = { ...projectDocument };

  const instances = projectDocument.widgetInstances;
  if (isRecord(instances)) {
    const nextInstances: Record<string, unknown> = {};

    for (const [instanceId, instance] of Object.entries(instances)) {
      const state = isRecord(instance) ? instance.state : null;

      if (!isRecord(instance) || instance.typeId !== 'gallery' || !isRecord(state)) {
        nextInstances[instanceId] = instance;
        continue;
      }

      const values = isRecord(state.values) ? state.values : {};

      nextInstances[instanceId] = {
        ...instance,
        state: { ...state, values: patchGalleryValues(values, boardId, options.selectBoard) },
      };
      hasChanged = true;
    }

    next.widgetInstances = nextInstances;
  }

  const states = projectDocument.widgetStates;
  if (isRecord(states) && isRecord(states.gallery)) {
    const gallery = states.gallery;
    const values = isRecord(gallery.values) ? gallery.values : {};

    next.widgetStates = {
      ...states,
      gallery: { ...gallery, values: patchGalleryValues(values, boardId, options.selectBoard) },
    };
    hasChanged = true;
  }

  return hasChanged ? next : projectDocument;
};
