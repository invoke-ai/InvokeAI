import type { QueueBatchVariation } from './lane';
import type { QueueNodeFieldValue } from './types';

import { SEED_NODE_PATH } from './generationMeta';

export interface QueueBatchSettings {
  cfgScale?: number;
  height?: number;
  loraCount?: number;
  model?: string;
  scheduler?: string;
  steps?: number;
  width?: number;
}

export interface QueueItemVariation {
  label: string | null;
  seed: number | null;
}

export interface QueueWorkflowInput {
  field: string;
  node: string;
  value: string;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const toNumber = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isFinite(value) ? value : undefined;

/** Reads the `core_metadata` node every webv2 graph builder writes; its id carries a random suffix, so match by type. */
export const extractBatchSettings = (graph: Record<string, unknown>): QueueBatchSettings | null => {
  const nodes = isRecord(graph.nodes) ? Object.values(graph.nodes) : [];
  const metadata = nodes.find((node) => isRecord(node) && node.type === 'core_metadata');

  if (!isRecord(metadata)) {
    return null;
  }

  const loraCount = Array.isArray(metadata.loras) ? metadata.loras.length : 0;
  const settings: QueueBatchSettings = {
    cfgScale: toNumber(metadata.cfg_scale) ?? toNumber(metadata.guidance),
    height: toNumber(metadata.height),
    loraCount: loraCount > 0 ? loraCount : undefined,
    model: isRecord(metadata.model) && typeof metadata.model.name === 'string' ? metadata.model.name : undefined,
    scheduler: typeof metadata.scheduler === 'string' ? metadata.scheduler : undefined,
    steps: toNumber(metadata.steps),
    width: toNumber(metadata.width),
  };

  return Object.fromEntries(Object.entries(settings).filter(([, value]) => value !== undefined));
};

const fieldKey = ({ fieldName, nodePath }: QueueNodeFieldValue) => `${nodePath}\u0000${fieldName}`;

const isSeedField = ({ fieldName, nodePath }: QueueNodeFieldValue) =>
  nodePath === SEED_NODE_PATH || fieldName === 'seed';

const WORD_BREAK = /[\s,.;:|()[\]{}]/;
const EDGE_PUNCTUATION = /^[\s,.;:|]+|[\s,.;:|]+$/g;

/** Backs off to a word boundary, so "a child" and "a chef" share "a ", not "a ch". */
const sharedPrefixLength = (values: readonly string[]): number => {
  const first = values[0] ?? '';
  let end = 0;

  while (end < first.length && values.every((value) => value[end] === first[end])) {
    end += 1;
  }

  while (end > 0 && !WORD_BREAK.test(first[end - 1]!)) {
    end -= 1;
  }

  return end;
};

const reverse = (value: string) => [...value].reverse().join('');

const getDifferingParts = (values: readonly string[]): Map<string, string> => {
  const distinct = [...new Set(values)];

  if (distinct.length < 2) {
    return new Map(distinct.map((value) => [value, value]));
  }

  const prefix = sharedPrefixLength(distinct);
  const suffix = sharedPrefixLength(distinct.map((value) => reverse(value.slice(prefix))));

  return new Map(
    distinct.map((value) => [value, value.slice(prefix, value.length - suffix).replace(EDGE_PUNCTUATION, '') || value])
  );
};

const formatValue = (value: unknown): string => {
  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
    return String(value);
  }

  if (isRecord(value) && typeof value.image_name === 'string') {
    return value.image_name;
  }

  return JSON.stringify(value) ?? '';
};

export const describeItemVariations = (
  items: readonly { fieldValues: QueueNodeFieldValue[] | null }[],
  variations: readonly QueueBatchVariation[] | null
): QueueItemVariation[] => {
  const valuesByKey = new Map<string, unknown[]>();

  for (const field of items.flatMap((item) => item.fieldValues ?? [])) {
    valuesByKey.set(fieldKey(field), [...(valuesByKey.get(fieldKey(field)) ?? []), field.value]);
  }

  const varying = variations
    ? new Set(
        variations
          .filter((variation) => variation.distinct > 1)
          .map((variation) => fieldKey({ ...variation, value: null }))
      )
    : new Set([...valuesByKey].filter(([, values]) => new Set(values.map(formatValue)).size > 1).map(([key]) => key));
  const partsByKey = new Map(
    [...varying].map((key) => [
      key,
      getDifferingParts((valuesByKey.get(key) ?? []).filter((value) => typeof value === 'string')),
    ])
  );

  return items.map(({ fieldValues }) => {
    const label = (fieldValues ?? [])
      .filter((field) => !isSeedField(field) && varying.has(fieldKey(field)))
      .map((field) =>
        typeof field.value === 'string'
          ? (partsByKey.get(fieldKey(field))?.get(field.value) ?? field.value)
          : formatValue(field.value)
      )
      .filter(Boolean)
      .join(' · ');
    const seed = (fieldValues ?? []).find((field) => isSeedField(field) && typeof field.value === 'number');

    return { label: label || null, seed: seed ? (seed.value as number) : null };
  });
};

const findWorkflowNode = (workflow: Record<string, unknown> | null, nodeId: string): Record<string, unknown> | null => {
  const nodes = workflow && Array.isArray(workflow.nodes) ? workflow.nodes : [];
  const node = nodes.find((candidate) => isRecord(candidate) && candidate.id === nodeId);

  return isRecord(node) && isRecord(node.data) ? node.data : null;
};

const readLabel = (value: unknown): string | null => (typeof value === 'string' && value.trim() ? value.trim() : null);

export const describeWorkflowInputs = (
  fieldValues: readonly QueueNodeFieldValue[] | null,
  workflow: Record<string, unknown> | null
): QueueWorkflowInput[] =>
  (fieldValues ?? []).map((field) => {
    const node = findWorkflowNode(workflow, field.nodePath);
    const input = node && isRecord(node.inputs) ? node.inputs[field.fieldName] : null;

    return {
      field: (isRecord(input) ? readLabel(input.label) : null) ?? field.fieldName,
      node: readLabel(node?.label) ?? readLabel(node?.type) ?? field.nodePath,
      value: formatValue(field.value),
    };
  });
