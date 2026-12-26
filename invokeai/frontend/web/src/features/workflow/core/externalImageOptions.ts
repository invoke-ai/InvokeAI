import type { ExternalModelOption } from '@features/models';

import type {
  FieldInputTemplate,
  InvocationTemplates,
  ProjectGraphState,
  WorkflowEdge,
  WorkflowInvocationNode,
} from './types';

import { isWorkflowFieldValueValid } from './fields';
import { removeFormElement } from './formElements';
import { EXTERNAL_OPTION_FIELD_PREFIX, isInvocationNode } from './types';
import { getDynamicInputEdgeIdsToRemove } from './validation';

export const EXTERNAL_IMAGE_GENERATION_NODE_TYPE = 'external_image_generation';

/** The choice of a nullable enum option that sends nothing: the provider decides. */
export const EXTERNAL_OPTION_PROVIDER_DEFAULT = '__provider_default__';

export interface ExternalOptionField {
  fieldName: string;
  fieldTemplate: FieldInputTemplate;
  label: string;
  description: string;
  initialValue: unknown;
}

const baseTemplate = (
  option: ExternalModelOption,
  fieldName: string,
  label: string,
  description: string
): FieldInputTemplate => ({
  default: undefined,
  description,
  exclusiveMaximum: null,
  exclusiveMinimum: null,
  fieldKind: 'input',
  input: 'any',
  maximum: null,
  minimum: null,
  multipleOf: null,
  name: fieldName,
  options: null,
  required: option.nullable !== true,
  title: label,
  type: { batch: false, cardinality: 'SINGLE', name: 'StringField' },
  uiChoiceLabels: null,
  uiComponent: null,
  uiHidden: false,
  uiModelBase: null,
  uiModelFormat: null,
  uiModelType: null,
  uiOrder: null,
});

/** An option's display texts in the UI language. */
export interface ExternalOptionFieldTexts {
  label: string;
  description: string | null;
  valueLabel: (value: string) => string;
}

/**
 * One input per declared option, set directly or connected. A nullable option starts unset (the provider decides); a nullable enum offers
 * that as an explicit choice so it can be returned to. The caller resolves the texts: importing Generation's settings
 * here would pull them into the workflow boot graph.
 */
export const getExternalOptionFields = (
  options: readonly ExternalModelOption[],
  {
    getTexts,
    providerDefaultLabel,
  }: { getTexts: (option: ExternalModelOption) => ExternalOptionFieldTexts; providerDefaultLabel: string }
): ExternalOptionField[] =>
  options.map((option) => {
    const texts = getTexts(option);
    const fieldName = `${EXTERNAL_OPTION_FIELD_PREFIX}${option.key}`;
    const template = baseTemplate(option, fieldName, texts.label, texts.description ?? '');
    const defaultValue = option.default ?? undefined;

    switch (option.type) {
      case 'enum': {
        const values = option.values ?? [];
        const choices = option.nullable === true ? [EXTERNAL_OPTION_PROVIDER_DEFAULT, ...values] : values;
        const initialValue = defaultValue ?? (option.nullable === true ? EXTERNAL_OPTION_PROVIDER_DEFAULT : values[0]);

        return {
          description: texts.description ?? '',
          fieldName,
          fieldTemplate: {
            ...template,
            default: initialValue,
            options: choices,
            // A String also connects: the server checks the value against the declared choices.
            type: {
              batch: false,
              cardinality: 'SINGLE',
              name: 'EnumField',
              originalType: { batch: false, cardinality: 'SINGLE', name: 'StringField' },
            },
            uiChoiceLabels: {
              ...Object.fromEntries(values.map((value) => [value, texts.valueLabel(value)])),
              ...(option.nullable === true ? { [EXTERNAL_OPTION_PROVIDER_DEFAULT]: providerDefaultLabel } : {}),
            },
          },
          initialValue,
          label: texts.label,
        };
      }
      case 'boolean':
        return {
          description: texts.description ?? '',
          fieldName,
          fieldTemplate: {
            ...template,
            default: defaultValue ?? false,
            type: { batch: false, cardinality: 'SINGLE', name: 'BooleanField' },
          },
          initialValue: defaultValue ?? false,
          label: texts.label,
        };
      case 'integer':
      case 'number':
        return {
          description: texts.description ?? '',
          fieldName,
          fieldTemplate: {
            ...template,
            default: defaultValue,
            maximum: option.max ?? null,
            minimum: option.min ?? null,
            type: {
              batch: false,
              cardinality: 'SINGLE',
              name: option.type === 'integer' ? 'IntegerField' : 'FloatField',
            },
          },
          initialValue: defaultValue ?? (option.nullable === true ? undefined : (option.min ?? 0)),
          label: texts.label,
        };
      case 'string':
        return {
          description: texts.description ?? '',
          fieldName,
          fieldTemplate: { ...template, default: defaultValue ?? '' },
          initialValue: defaultValue ?? '',
          label: texts.label,
        };
    }
  });

const PROVIDER_OPTIONS_INPUT = 'provider_options';

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

/** Display-only texts are written in the UI language of the moment; they never decide whether inputs are current. */
export const isExternalOptionTemplateCurrent = (current: FieldInputTemplate | undefined, next: FieldInputTemplate) => {
  const structure = ({
    description: _description,
    title: _title,
    uiChoiceLabels: _labels,
    ...rest
  }: FieldInputTemplate) => JSON.stringify(rest);

  return current !== undefined && structure(current) === structure(next);
};

/**
 * Whether the node's option inputs already match `fields`. A node never synced (recalled or loaded with only its
 * carried `provider_options`) is not current even when the model declares nothing: the sync drops what it carries.
 */
export const isExternalOptionNodeCurrent = (
  node: WorkflowInvocationNode,
  fields: readonly ExternalOptionField[]
): boolean => {
  const templates = node.data.dynamicInputTemplates;

  if (templates === undefined) {
    return false;
  }

  const currentNames = Object.keys(node.data.inputs).filter((name) => name.startsWith(EXTERNAL_OPTION_FIELD_PREFIX));

  return (
    currentNames.length === fields.length &&
    fields.every(
      (field) =>
        node.data.inputs[field.fieldName] !== undefined &&
        isExternalOptionTemplateCurrent(templates[field.fieldName], field.fieldTemplate)
    )
  );
};

const getModelKey = (value: unknown): unknown => (isRecord(value) ? value.key : undefined);

/**
 * The node as a pick of another model leaves it until the sync runs: its option inputs belong to the old model, which
 * empty templates record. The values stay for the sync to keep where the new model accepts them.
 */
export const markExternalOptionInputsStale = (
  node: WorkflowInvocationNode,
  nextModel: unknown
): WorkflowInvocationNode =>
  getModelKey(node.data.inputs.model?.value) === getModelKey(nextModel)
    ? node
    : { ...node, data: { ...node.data, dynamicInputTemplates: {} } };

/**
 * Whether the sync may replace the option inputs although the model's options are unknown (no catalog definition):
 * only when they are not the model's own. A node never synced, or synced to this model, keeps what it holds.
 */
export const areExternalOptionInputsStale = (node: WorkflowInvocationNode): boolean =>
  node.data.dynamicInputTemplates !== undefined && Object.keys(node.data.dynamicInputTemplates).length === 0;

/**
 * An option the node's `provider_options` input holds (a node recalled from a Generate image, or a saved document)
 * as the value of its option input, when it is valid for the declaration.
 */
const getSeededValue = (
  field: ExternalOptionField,
  providerOptions: Record<string, unknown>
): { value: unknown } | null => {
  const key = field.fieldName.slice(EXTERNAL_OPTION_FIELD_PREFIX.length);

  if (!Object.hasOwn(providerOptions, key)) {
    return null;
  }

  const stored = providerOptions[key];

  // A stored null is an unset nullable option: the provider-default choice of an enum, no value for a number.
  if (stored === null && field.fieldTemplate.required === false) {
    return {
      value: field.fieldTemplate.options?.includes(EXTERNAL_OPTION_PROVIDER_DEFAULT)
        ? EXTERNAL_OPTION_PROVIDER_DEFAULT
        : undefined,
    };
  }

  return isWorkflowFieldValueValid(field.fieldTemplate, stored) ? { value: stored } : null;
};

/**
 * Edges into the node's option handles that `fields` cannot take: an option the model no longer declares (all of them
 * when the model arrives over an edge, as `fields` is then empty) or a source whose type no longer fits.
 */
export const getExternalOptionEdgeIdsToRemove = (
  document: Pick<ProjectGraphState, 'edges' | 'nodes'>,
  nodeId: string,
  fields: readonly ExternalOptionField[],
  templates: InvocationTemplates
): string[] =>
  getDynamicInputEdgeIdsToRemove(
    document,
    nodeId,
    (handle) => handle.startsWith(EXTERNAL_OPTION_FIELD_PREFIX),
    new Map(fields.map((field) => [field.fieldName, field.fieldTemplate])),
    templates,
    { checkChoices: true }
  );

/**
 * Replaces the node's option inputs with `fields`. A value stays when it is still valid for the new declaration and a
 * label or description the user wrote stays. A missing input starts from the node's `provider_options` when that holds
 * a valid value for it; an existing input that became invalid starts from the declaration. Options the model no longer
 * declares leave the node and the form, with the edges in `edgeIdsToRemove`.
 */
export const syncExternalOptionFields = (
  document: ProjectGraphState,
  nodeId: string,
  fields: ExternalOptionField[],
  edgeIdsToRemove: readonly string[] = []
): ProjectGraphState => {
  const node = document.nodes.find((candidate) => candidate.id === nodeId);

  if (!node || !isInvocationNode(node) || node.data.type !== EXTERNAL_IMAGE_GENERATION_NODE_TYPE) {
    return document;
  }

  const nextFieldNames = new Set(fields.map((field) => field.fieldName));
  const inputs: typeof node.data.inputs = {};
  const dynamicInputTemplates: NonNullable<typeof node.data.dynamicInputTemplates> = {};
  const seededOptions = node.data.inputs[PROVIDER_OPTIONS_INPUT]?.value;
  const providerOptions = isRecord(seededOptions) ? seededOptions : {};

  for (const [name, instance] of Object.entries(node.data.inputs)) {
    if (!name.startsWith(EXTERNAL_OPTION_FIELD_PREFIX) && name !== PROVIDER_OPTIONS_INPUT) {
      inputs[name] = instance;
    }
  }

  for (const field of fields) {
    const previous = node.data.inputs[field.fieldName];
    const keepValue = previous !== undefined && isWorkflowFieldValueValid(field.fieldTemplate, previous.value);
    const seeded = previous === undefined ? getSeededValue(field, providerOptions) : null;
    const labelOverridden = previous?.labelOverride === true;
    const descriptionOverridden = previous?.descriptionOverride === true;

    dynamicInputTemplates[field.fieldName] = field.fieldTemplate;
    inputs[field.fieldName] = {
      ...(keepValue ? previous : {}),
      description: descriptionOverridden ? (previous?.description ?? '') : field.description,
      ...(descriptionOverridden ? { descriptionOverride: true } : {}),
      label: labelOverridden ? (previous?.label ?? field.label) : field.label,
      ...(labelOverridden ? { labelOverride: true } : {}),
      name: field.fieldName,
      value: keepValue ? previous.value : seeded ? seeded.value : field.initialValue,
    };
  }

  const nextNode: WorkflowInvocationNode = { ...node, data: { ...node.data, dynamicInputTemplates, inputs } };
  const form = Object.values(document.form.elements)
    .filter(
      (element) =>
        element.type === 'node-field' &&
        element.data.fieldIdentifier.nodeId === nodeId &&
        element.data.fieldIdentifier.fieldName.startsWith(EXTERNAL_OPTION_FIELD_PREFIX) &&
        !nextFieldNames.has(element.data.fieldIdentifier.fieldName)
    )
    .reduce((current, element) => removeFormElement(current, element.id), document.form);

  return {
    ...document,
    edges:
      edgeIdsToRemove.length === 0
        ? document.edges
        : document.edges.filter((edge) => !edgeIdsToRemove.includes(edge.id)),
    form,
    nodes: document.nodes.map((candidate) => (candidate.id === nodeId ? nextNode : candidate)),
  };
};

/**
 * The node's `provider_options`: each option under its catalog key. A nullable option left unset or on the provider
 * default sends null, as Generate does, so the server does not fill in the catalog default. A connected option keeps its
 * direct value here: the edge overrides it on the server, and a connection that carries nothing (a connector with no
 * source) leaves the direct value in force. Options of a model that arrives over an edge are unknown, so none are sent.
 * A node not yet synced to its model (a recalled graph or a freshly loaded document) has no option inputs: it keeps the
 * options it already carries, as a copy, since graph build removes connected keys from the result.
 */
export const getWorkflowNodeProviderOptions = (
  node: WorkflowInvocationNode,
  edges: readonly WorkflowEdge[]
): Record<string, unknown> => {
  if (edges.some((edge) => edge.target === node.id && edge.targetHandle === 'model')) {
    return {};
  }

  if (node.data.dynamicInputTemplates === undefined) {
    const carried = node.data.inputs[PROVIDER_OPTIONS_INPUT]?.value;

    return isRecord(carried) ? { ...carried } : {};
  }

  return Object.fromEntries(
    Object.entries(node.data.inputs).flatMap(([name, instance]) => {
      if (!name.startsWith(EXTERNAL_OPTION_FIELD_PREFIX)) {
        return [];
      }

      const key = name.slice(EXTERNAL_OPTION_FIELD_PREFIX.length);
      const isUnset =
        instance.value === undefined || instance.value === null || instance.value === EXTERNAL_OPTION_PROVIDER_DEFAULT;

      if (!isUnset) {
        return [[key, instance.value]];
      }

      return node.data.dynamicInputTemplates?.[name]?.required === false ? [[key, null]] : [];
    })
  );
};

/** The document with every generic external node's `provider_options` input holding its folded option values. */
export const foldExternalProviderOptions = (document: ProjectGraphState): ProjectGraphState => ({
  ...document,
  nodes: document.nodes.map((node) =>
    isInvocationNode(node) && node.data.type === EXTERNAL_IMAGE_GENERATION_NODE_TYPE
      ? {
          ...node,
          data: {
            ...node.data,
            inputs: {
              ...node.data.inputs,
              [PROVIDER_OPTIONS_INPUT]: {
                label: '',
                name: PROVIDER_OPTIONS_INPUT,
                value: getWorkflowNodeProviderOptions(node, document.edges),
              },
            },
          },
        }
      : node
  ),
});
