import type { WidgetManifest } from '@workbench/widgetContracts';

import { FilmIcon } from 'lucide-react';

export const timelineWidgetManifest: WidgetManifest = {
  allowMultiple: false,
  allowedRegions: ['center'],
  chrome: { body: 'fill' },
  failurePolicy: { isolateRenderFailure: true, onRegistrationFailure: 'disable' },
  icon: FilmIcon,
  id: 'timeline',
  label: (t) => t('widgets.labels.timeline'),
  load: () => import('@features/sequence/widget').then((module) => module.widgetImplementation),
  version: 1,
};
