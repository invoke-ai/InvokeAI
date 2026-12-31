import type { WidgetImplementation } from '@workbench/widgetContracts';

import { useMountEffect } from '@platform/react/useMountEffect';
import { preloadCanvasInvocation } from '@workbench/activeInvocationSubmission';
import { PrepareCanvasEngine } from '@workbench/canvas-operations/react';
import { createElement } from 'react';

import { CanvasHeaderActions, CanvasSettingsActions } from './CanvasHeaderActions';
import { CanvasWidgetView } from './CanvasWidgetView';

const PrepareCanvas = () => {
  useMountEffect(preloadCanvasInvocation);

  return createElement(PrepareCanvasEngine);
};

export const widgetImplementation = {
  Prepare: PrepareCanvas,
  headerActions: CanvasHeaderActions,
  settingsActions: CanvasSettingsActions,
  view: CanvasWidgetView,
} satisfies WidgetImplementation;
