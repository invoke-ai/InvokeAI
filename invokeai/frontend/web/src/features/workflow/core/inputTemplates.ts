import type { FieldInputTemplate, InvocationTemplate, WorkflowInvocationNode } from './types';

/** A Call Saved Workflow dynamic input overrides the template; own keys only, so `constructor` reads no prototype. */
export const getNodeInputTemplate = (
  node: WorkflowInvocationNode,
  nodeTemplate: InvocationTemplate | undefined,
  name: string
): FieldInputTemplate | undefined => {
  const dynamic = node.data.dynamicInputTemplates;

  if (dynamic && Object.hasOwn(dynamic, name)) {
    return dynamic[name];
  }

  return nodeTemplate && Object.hasOwn(nodeTemplate.inputs, name) ? nodeTemplate.inputs[name] : undefined;
};

/** Template inputs in declaration order, then dynamic ones. */
export const getNodeInputTemplates = (
  node: WorkflowInvocationNode,
  nodeTemplate: InvocationTemplate | undefined
): FieldInputTemplate[] => Object.values({ ...nodeTemplate?.inputs, ...node.data.dynamicInputTemplates });
