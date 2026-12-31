import type { WidgetImplementation } from '@workbench/widgetContracts';

import { PrepareCanvasEngine } from '@workbench/canvas-operations/react';

import { LayersWidgetView } from './LayersWidgetView';

export const widgetImplementation = {
  Prepare: PrepareCanvasEngine,
  view: LayersWidgetView,
} satisfies WidgetImplementation;
