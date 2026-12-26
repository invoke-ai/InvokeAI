import type { ExternalModelOption } from '@features/models';
import type { WorkflowInvocationNode } from '@features/workflow/core/types';

import { getExternalOptionTexts } from '@features/generation/settings';
import { getModelsSnapshot, subscribeModels } from '@features/models';
import { getInvocationTemplatesSnapshot, subscribeInvocationTemplates } from '@features/workflow/data/templates';
import { useWorkflowUi } from '@features/workflow/ui/WorkflowUiContext';
import {
  areExternalOptionInputsStale,
  EXTERNAL_IMAGE_GENERATION_NODE_TYPE,
  getExternalOptionEdgeIdsToRemove,
  getExternalOptionFields,
  isExternalOptionNodeCurrent,
} from '@features/workflow/utility';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useTranslation } from 'react-i18next';

import { createDeferredReconciler } from './deferredReconciler';

const getSelectedModelKey = (node: WorkflowInvocationNode): string | null => {
  const value = node.data.inputs.model?.value;

  return typeof value === 'object' && value !== null && typeof (value as { key?: unknown }).key === 'string'
    ? (value as { key: string }).key
    : null;
};

/**
 * Keeps each generic external node's option inputs matching the selected model's catalog declarations: on a model
 * change and when the catalog refreshes. A node whose model arrives over an edge has none: its options are unknown.
 * Texts are written in the UI language of that moment; a language change alone never rewrites a document.
 */
export const ExternalOptionSyncRuntime = () => {
  const { i18n, t } = useTranslation();
  const { commands, notifications: notify, project: projectPort } = useWorkflowUi();

  const reconcile = () => {
    const models = getModelsSnapshot();
    const templatesSnapshot = getInvocationTemplatesSnapshot();

    // Whether an edge's source still fits an option is judged on the templates.
    if (templatesSnapshot.status !== 'loaded') {
      return;
    }

    const document = projectPort.getSnapshot().projectGraph;
    const { edges, nodes } = document;

    for (const node of nodes) {
      if (node.type !== 'invocation' || node.data.type !== EXTERNAL_IMAGE_GENERATION_NODE_TYPE) {
        continue;
      }

      const isModelConnected = edges.some((edge) => edge.target === node.id && edge.targetHandle === 'model');
      const modelKey = isModelConnected ? null : getSelectedModelKey(node);
      const model = modelKey === null ? undefined : models.modelsByKey.get(modelKey);

      // A selection the library does not know (yet) keeps what the workflow stored.
      if (modelKey !== null && model === undefined) {
        continue;
      }

      // So does an external model without a catalog definition, as its options are unknown, not none (`[]`). Inputs
      // left over from another model go: the server would refuse their options.
      if (model?.type === 'external_image_generator' && !model.options && !areExternalOptionInputsStale(node)) {
        continue;
      }

      const options: readonly ExternalModelOption[] =
        (model?.type === 'external_image_generator' && model.options) || [];
      const fields = getExternalOptionFields(options, {
        getTexts: (option) => getExternalOptionTexts(option, i18n.resolvedLanguage),
        providerDefaultLabel: i18n.t('widgets.generate.providerOptions.providerDefault'),
      });

      const edgeIdsToRemove = getExternalOptionEdgeIdsToRemove(document, node.id, fields, templatesSnapshot.templates);

      if (!isExternalOptionNodeCurrent(node, fields) || edgeIdsToRemove.length > 0) {
        commands.editGraph({ edgeIdsToRemove, fields, nodeId: node.id, type: 'syncExternalOptionFields' });

        // Connections the sync had to drop are named rather than lost silently.
        if (edgeIdsToRemove.length > 0) {
          notify.info(t('nodes.externalOptionDroppedEdges', { count: edgeIdsToRemove.length }));
        }
      }
    }
  };

  /* eslint-disable react-hooks/rules-of-hooks -- useMountEffect is the repository's explicit useEffect wrapper */
  useMountEffect(() => {
    const reconciler = createDeferredReconciler(reconcile);

    reconciler.schedule();

    const unsubscribeProject = projectPort.subscribe(reconciler.schedule);
    const unsubscribeModels = subscribeModels(reconciler.schedule);
    const unsubscribeTemplates = subscribeInvocationTemplates(reconciler.schedule);

    return () => {
      reconciler.dispose();
      unsubscribeProject();
      unsubscribeModels();
      unsubscribeTemplates();
    };
  });
  /* eslint-enable react-hooks/rules-of-hooks */

  return null;
};
