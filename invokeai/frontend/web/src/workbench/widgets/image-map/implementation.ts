import type { WidgetImplementation } from '@workbench/widgetContracts';

import { ImageMapHeaderActions } from './ImageMapHeaderActions';
import { ImageMapWidgetFooter } from './ImageMapWidgetFooter';
import { ImageMapWidgetView, PrepareImageMap } from './ImageMapWidgetView';

export const widgetImplementation = {
  Prepare: PrepareImageMap,
  footer: ImageMapWidgetFooter,
  headerActions: ImageMapHeaderActions,
  view: ImageMapWidgetView,
} satisfies WidgetImplementation;
