import type { FieldInputTemplate, InvocationTemplate, WorkflowInvocationNode } from './types';

import { isExecutableInvocationType } from './nodeTypes';

/**
 * The footer settings of a node. They live on the node (`useCache`, `isIntermediate`), never in `inputs` or a template,
 * but form entries, edges and connection state name them by their backend field, like any input.
 */
export const USE_CACHE_SETTING = 'use_cache';
export const IS_INTERMEDIATE_SETTING = 'is_intermediate';
export const NODE_SETTING_NAMES = [USE_CACHE_SETTING, IS_INTERMEDIATE_SETTING] as const;

export type NodeSettingName = (typeof NODE_SETTING_NAMES)[number];

export const isNodeSettingName = (name: string): name is NodeSettingName =>
  (NODE_SETTING_NAMES as readonly string[]).includes(name);

/** Save to Gallery is the inverse of `is_intermediate`: an edge or graph value of `true` keeps the image out. */
export const isInvertedNodeSetting = (name: NodeSettingName): boolean => name === IS_INTERMEDIATE_SETTING;

export const hasImageOutput = (template: InvocationTemplate): boolean =>
  template.type !== 'image' && Object.values(template.outputs).some((output) => output.type.name === 'ImageField');

/** Only executable nodes with an image output show the footer; a node without one has nothing to save or cache. */
export const nodeOffersSettings = (template: InvocationTemplate | undefined): template is InvocationTemplate =>
  template !== undefined && isExecutableInvocationType(template.type) && hasImageOutput(template);

export const getNodeSettingNames = (template: InvocationTemplate | undefined): readonly NodeSettingName[] =>
  nodeOffersSettings(template) ? NODE_SETTING_NAMES : [];

export const nodeOffersSetting = (template: InvocationTemplate | undefined, name: string): name is NodeSettingName =>
  isNodeSettingName(name) && nodeOffersSettings(template);

/** Use cache is the administrators' switch: without the right it shows only while an edge already feeds it. */
export const getShownNodeSettingNames = (
  template: InvocationTemplate | undefined,
  canUseCache: boolean,
  connectedNames: readonly string[]
): readonly NodeSettingName[] =>
  getNodeSettingNames(template).filter(
    (name) => name !== USE_CACHE_SETTING || canUseCache || connectedNames.includes(name)
  );

const booleanSetting = (name: NodeSettingName, title: string, description: string): FieldInputTemplate => ({
  default: name === USE_CACHE_SETTING,
  description,
  exclusiveMaximum: null,
  exclusiveMinimum: null,
  fieldKind: 'input',
  input: 'any',
  maximum: null,
  minimum: null,
  multipleOf: null,
  name,
  options: null,
  required: false,
  title,
  type: { batch: false, cardinality: 'SINGLE', name: 'BooleanField' },
  uiChoiceLabels: null,
  uiComponent: null,
  uiHidden: false,
  uiModelBase: null,
  uiModelFormat: null,
  uiModelType: null,
  uiOrder: null,
});

const nodeSettingTemplates: Partial<Record<NodeSettingName, FieldInputTemplate>> = {};

/**
 * The boolean input a setting presents to connections and the form, one stable object per setting. Built on first use:
 * a call at module scope would make this module side-effectful, and every barrel through it would stop tree-shaking.
 */
export const getNodeSettingTemplate = (name: NodeSettingName): FieldInputTemplate =>
  (nodeSettingTemplates[name] ??=
    name === USE_CACHE_SETTING
      ? booleanSetting(name, 'Use cache', 'Reuse the result of an identical earlier run of this node.')
      : booleanSetting(
          name,
          'Save to Gallery',
          'Stored as “intermediate”: true keeps the node’s images out of the Gallery.'
        ));

/** The value stored on the node, as the backend field carries it (not inverted). */
export const getNodeSettingValue = (node: WorkflowInvocationNode, name: NodeSettingName): boolean =>
  name === USE_CACHE_SETTING ? node.data.useCache : node.data.isIntermediate;

/** What the setting's switch shows: Save to Gallery is the inverse of the stored `is_intermediate`. */
export const getNodeSettingChecked = (node: WorkflowInvocationNode, name: NodeSettingName): boolean =>
  getNodeSettingValue(node, name) !== isInvertedNodeSetting(name);
