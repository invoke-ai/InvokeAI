/** Legacy-compatible documents compile only at invocation time, so queued GraphContract snapshots stay immutable. */

import type { SeedMode } from '@platform/core/seed';

export type FieldCardinality = 'SINGLE' | 'COLLECTION' | 'SINGLE_OR_COLLECTION';

export interface FieldType {
  name: string;
  cardinality: FieldCardinality;
  batch: boolean;
  /** A default permits omission, but only a nullable field accepts a connected None. */
  nullable?: boolean;
  /** Set when a `ui_type` override replaced the parsed type; both sides count for connection equality. */
  originalType?: FieldType;
}

export interface FieldInputTemplate {
  name: string;
  title: string;
  description: string;
  type: FieldType;
  /** The schema declares an object, including when its UI type is AnyField. */
  objectOnly?: boolean;
  required: boolean;
  /** Internal inputs are backend-provided but connectable; skip them when guessing an authored primary input. */
  fieldKind: 'input' | 'internal';
  input: 'connection' | 'direct' | 'any';
  default?: unknown;
  uiHidden: boolean;
  uiOrder: number | null;
  uiComponent: 'slider' | 'textarea' | 'video-frame-index' | null;
  uiChoiceLabels: Record<string, string> | null;
  /** Enum choices when the field is an EnumField. Values retain backend types. */
  options: unknown[] | null;
  minimum: number | null;
  maximum: number | null;
  exclusiveMinimum: number | null;
  exclusiveMaximum: number | null;
  multipleOf: number | null;
  /** Item-count bounds of a collection; absent on templates built before lists were editable. */
  minItems?: number | null;
  maxItems?: number | null;
  /** String length bounds, applied per item for string collections. */
  minLength?: number | null;
  maxLength?: number | null;
  uiModelBase: string[] | null;
  uiModelFormat: string[] | null;
  uiModelType: string[] | null;
}

export interface FieldOutputTemplate {
  name: string;
  title: string;
  description: string;
  type: FieldType;
  outputScope?: 'iteration' | 'final';
  uiHidden?: boolean;
}

export interface InvocationTemplate {
  type: string;
  title: string;
  description: string;
  tags: string[];
  category: string;
  version: string;
  useCache: boolean;
  nodePack: string;
  classification: string;
  inputs: Record<string, FieldInputTemplate>;
  outputs: Record<string, FieldOutputTemplate>;
  outputType: string;
}

export type InvocationTemplates = Record<string, InvocationTemplate>;

export interface XYPosition {
  x: number;
  y: number;
}

/** A direct input value on a node. Connection-only fields keep `value` undefined. */
export interface WorkflowFieldInstance {
  name: string;
  label: string;
  labelOverride?: boolean;
  description?: string;
  /** True when the description was explicitly changed by the user, including clearing it. */
  descriptionOverride?: boolean;
  /** Absent seedMode means fixed, including older documents and legacy readers that strip it. */
  seedMode?: SeedMode;
  value?: unknown;
}

export interface WorkflowInvocationNodeData {
  type: string;
  version: string;
  label: string;
  notes: string;
  isOpen: boolean;
  isIntermediate: boolean;
  useCache: boolean;
  nodePack: string;
  inputs: Record<string, WorkflowFieldInstance>;
  dynamicInputTemplates?: Record<string, FieldInputTemplate>;
  callSavedWorkflowStatus?: 'loading' | 'ready' | 'error';
  /** The saved workflow the dynamic inputs came from while it differs from the selection; absent: the selection. */
  callSavedWorkflowFieldsFrom?: string;
}

export interface WorkflowRect extends XYPosition {
  width: number;
  height: number;
}

export interface WorkflowVisualGroup extends WorkflowRect {
  id: string;
  label: string;
}

interface WorkflowNodeLayout {
  position: XYPosition;
  /** Explicit editor membership, independent of execution edges and absolute node positions. */
  visualGroup?: { id: string; label: string };
}

export interface WorkflowInvocationNode extends WorkflowNodeLayout {
  id: string;
  type: 'invocation';
  data: WorkflowInvocationNodeData;
}

export interface WorkflowNotesNode extends WorkflowNodeLayout {
  id: string;
  type: 'notes';
  data: {
    label: string;
    notes: string;
  };
}

export const CURRENT_IMAGE_DEFAULT_WIDTH = 320;
export const CURRENT_IMAGE_DEFAULT_HEIGHT = 320;
export const CURRENT_IMAGE_MIN_WIDTH = 200;
export const CURRENT_IMAGE_MIN_HEIGHT = 160;
export const CURRENT_IMAGE_MAX_SIZE = 1600;

export const clampCurrentImageWidth = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value)
    ? Math.round(Math.min(CURRENT_IMAGE_MAX_SIZE, Math.max(CURRENT_IMAGE_MIN_WIDTH, value)))
    : CURRENT_IMAGE_DEFAULT_WIDTH;

export const clampCurrentImageHeight = (value: unknown): number =>
  typeof value === 'number' && Number.isFinite(value)
    ? Math.round(Math.min(CURRENT_IMAGE_MAX_SIZE, Math.max(CURRENT_IMAGE_MIN_HEIGHT, value)))
    : CURRENT_IMAGE_DEFAULT_HEIGHT;

/** Clamps `current_image` dimensions and omits default values so unchanged nodes stay compact in JSON/state. */
export const normalizeCurrentImageSize = (width: unknown, height: unknown): { height?: number; width?: number } => {
  const clampedW = clampCurrentImageWidth(width);
  const clampedH = clampCurrentImageHeight(height);
  return {
    ...(clampedH === CURRENT_IMAGE_DEFAULT_HEIGHT ? {} : { height: clampedH }),
    ...(clampedW === CURRENT_IMAGE_DEFAULT_WIDTH ? {} : { width: clampedW }),
  };
};

/** UI-only node mirroring the legacy `current_image` node: shows the latest run output / progress image. */
export interface WorkflowCurrentImageNode extends WorkflowNodeLayout {
  id: string;
  type: 'current_image';
  data: {
    label: string;
    width?: number;
    height?: number;
  };
}

export interface WorkflowConnectorNode extends WorkflowNodeLayout {
  id: string;
  type: 'connector';
  data: {
    label: string;
  };
}

export type WorkflowNode =
  | WorkflowInvocationNode
  | WorkflowNotesNode
  | WorkflowCurrentImageNode
  | WorkflowConnectorNode;

export interface WorkflowEdge {
  id: string;
  type: 'default' | 'loop_linkage';
  source: string;
  target: string;
  sourceHandle: string;
  targetHandle: string;
}

export interface FieldIdentifier {
  nodeId: string;
  fieldName: string;
}

export interface ContainerFormElement {
  id: string;
  type: 'container';
  parentId?: string;
  data: {
    layout: 'row' | 'column';
    children: string[];
  };
}

export interface NodeFieldFormElement {
  id: string;
  type: 'node-field';
  parentId?: string;
  data: {
    fieldIdentifier: FieldIdentifier;
    showDescription: boolean;
    showShuffle: boolean;
    /** The legacy editor's per-element settings, preserved verbatim; `showShuffle` is mirrored into it. */
    settings?: Record<string, unknown>;
  };
}

export interface HeadingFormElement {
  id: string;
  type: 'heading';
  parentId?: string;
  data: {
    content: string;
  };
}

export interface TextFormElement {
  id: string;
  type: 'text';
  parentId?: string;
  data: {
    content: string;
  };
}

export interface DividerFormElement {
  id: string;
  type: 'divider';
  parentId?: string;
}

export type WorkflowFormElement =
  | ContainerFormElement
  | NodeFieldFormElement
  | HeadingFormElement
  | TextFormElement
  | DividerFormElement;

export interface WorkflowForm {
  rootElementId: string;
  elements: Record<string, WorkflowFormElement>;
}

export interface WorkflowMetadata {
  name: string;
  description: string;
  author: string;
  contact: string;
  tags: string;
  notes: string;
  /** The workflow's own semver, distinct from the document schema version. */
  workflowVersion: string;
}

export type WorkflowBranches = Record<string, { return_id: string; true_members: string[]; false_members: string[] }>;

const isIdList = (value: unknown) =>
  Array.isArray(value) && value.every((id) => typeof id === 'string' && id.length > 0);

export const isWorkflowBranches = (value: unknown): value is WorkflowBranches =>
  typeof value === 'object' &&
  value !== null &&
  !Array.isArray(value) &&
  Object.entries(value).every(
    ([id, spec]) =>
      id.length > 0 &&
      typeof spec === 'object' &&
      spec !== null &&
      Object.keys(spec).length === 3 &&
      typeof spec.return_id === 'string' &&
      spec.return_id.length > 0 &&
      isIdList(spec.true_members) &&
      isIdList(spec.false_members)
  );

/** The project-owned workflow document. `version: 2` distinguishes it from the Phase-1 placeholder graph. */
export interface ProjectGraphState extends WorkflowMetadata {
  branches?: WorkflowBranches;
  /** Identifies this project copy; a library template id never becomes a document id. */
  id: string;
  version: 2;
  nodes: WorkflowNode[];
  /** Fixed editor frames in creation order, including frames with no members. */
  visualGroups?: WorkflowVisualGroup[];
  edges: WorkflowEdge[];
  form: WorkflowForm;
  updatedAt: string;
}

/** Kept outside the document's edit history, so undo never undoes a save or restores an obsolete write target. */
export interface ProjectWorkflowSource {
  libraryWorkflowId: string;
  /** The template content revision loaded or last written; null when unknown (documents migrated from older schemas). */
  revision: number | null;
  /** Stable owner metadata lets each account check write access against its current session. */
  ownerUserId?: string;
}

/** The newest successful run's final output, owned by the project workflow that submitted it. */
export interface ProjectWorkflowRunPreview {
  imageName: string;
  /** Submission instant; a newer submission wins over an older run that finishes later. */
  submittedAt: string;
  completedAt: string;
}

export interface ProjectWorkflowEntry {
  document: ProjectGraphState;
  source?: ProjectWorkflowSource;
  lastRun?: ProjectWorkflowRunPreview;
}

export interface InvocationTemplatesSnapshot {
  status: 'idle' | 'loading' | 'loaded' | 'error';
  /** The server's or network's own message for a failed load; null when there is none to show. */
  error: string | null;
  templates: InvocationTemplates;
}

export const isInvocationNode = (node: WorkflowNode): node is WorkflowInvocationNode => node.type === 'invocation';

export const isNotesNode = (node: WorkflowNode): node is WorkflowNotesNode => node.type === 'notes';

export const isCurrentImageNode = (node: WorkflowNode): node is WorkflowCurrentImageNode =>
  node.type === 'current_image';

export const isConnectorNode = (node: WorkflowNode): node is WorkflowConnectorNode => node.type === 'connector';
