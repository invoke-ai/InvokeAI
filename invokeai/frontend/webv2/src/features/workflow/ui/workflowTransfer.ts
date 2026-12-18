import type { ProjectGraphState } from '@features/workflow/contracts';

import { stringifyWorkflowJson } from '@features/workflow/utility';
import { copyText } from '@platform/browser/clipboard';
import { downloadText } from '@platform/browser/downloadBlob';

export const downloadWorkflowJson = (document: ProjectGraphState): void => {
  downloadText(stringifyWorkflowJson(document), `${document.name.trim() || 'workflow'}.json`, 'application/json');
};

export const getWorkflowJsonText = (document: ProjectGraphState): string => stringifyWorkflowJson(document);

export const copyWorkflowJson = (document: ProjectGraphState): Promise<void> => copyText(getWorkflowJsonText(document));
