import type { FieldInputTemplate, InvocationTemplate, WorkflowInvocationNode } from './types';

import { getNodeSettingTemplate, nodeOffersSetting } from './nodeSettings';

/**
 * A Call Saved Workflow dynamic input overrides the template; own keys only, so `constructor` reads no prototype.
 * A footer setting the node offers resolves last, to its boolean template: it is connectable but never an instance.
 */
export const getNodeInputTemplate = (
  node: WorkflowInvocationNode,
  nodeTemplate: InvocationTemplate | undefined,
  name: string
): FieldInputTemplate | undefined => {
  const dynamic = node.data.dynamicInputTemplates;

  if (dynamic && Object.hasOwn(dynamic, name)) {
    return dynamic[name];
  }

  if (nodeTemplate && Object.hasOwn(nodeTemplate.inputs, name)) {
    return nodeTemplate.inputs[name];
  }

  return nodeOffersSetting(nodeTemplate, name) ? getNodeSettingTemplate(name) : undefined;
};

/** Template inputs in declaration order, then dynamic ones. */
export const getNodeInputTemplates = (
  node: WorkflowInvocationNode,
  nodeTemplate: InvocationTemplate | undefined
): FieldInputTemplate[] => Object.values({ ...nodeTemplate?.inputs, ...node.data.dynamicInputTemplates });
