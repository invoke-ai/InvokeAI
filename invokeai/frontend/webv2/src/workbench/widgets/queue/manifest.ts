import type { WidgetManifest } from '@workbench/widgetContracts';

import { createQueueWidgetState, loadQueueWidgetHost, loadQueueWidgetImplementation } from '@features/queue/widget';
import { queueSettings } from '@workbench/settings/applicationContributions';
import { ListOrderedIcon } from 'lucide-react';

export const queueWidgetManifest: WidgetManifest = {
  allowMultiple: false,
  allowedRegions: ['right'],
  chrome: { body: 'fill' },
  failurePolicy: {
    isolateRenderFailure: true,
    onRegistrationFailure: 'disable',
  },
  icon: ListOrderedIcon,
  id: 'queue',
  label: (t) => t('widgets.labels.queue'),
  load: loadQueueWidgetImplementation,
  loadHost: loadQueueWidgetHost,
  settings: queueSettings,
  state: { createInitial: createQueueWidgetState, persistence: 'workspace', version: 1 },
  version: 1,
};
