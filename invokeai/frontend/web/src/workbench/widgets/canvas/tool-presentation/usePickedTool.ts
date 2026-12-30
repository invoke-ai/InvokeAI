import type { ToolId } from '@workbench/canvas-engine/api';

import { getCanvasOperations } from '@workbench/canvas-operations/api';
import { useCallback, useSyncExternalStore } from 'react';

/**
 * The tool the person chose, not a held one: Space, Alt or an eyedropper sample keep the Tool tab and its form. Tool
 * forms read it too, so a form shows and edits the options of the tool it was rendered for.
 */
export const usePickedTool = (engine: object): ToolId => {
  const subscribe = useCallback(
    (listener: () => void) => getCanvasOperations(engine).subscribePickedTool(listener),
    [engine]
  );
  const read = useCallback(() => getCanvasOperations(engine).getPickedTool(), [engine]);
  return useSyncExternalStore(subscribe, read, read);
};
