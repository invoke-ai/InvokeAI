import { PRESSURE_THINNING } from '@workbench/canvas-engine/tools/paintConstants';
import { createPaintTool } from '@workbench/canvas-engine/tools/paintTool';

import type { Tool } from './tool';

export const createBrushTool = (): Tool =>
  createPaintTool({
    color: (ctx) => ctx.stores.brushOptions.get().color,
    composite: 'source-over',
    hardness: (ctx) => ctx.stores.brushOptions.get().hardness,
    id: 'brush',
    opacity: (ctx) => ctx.stores.brushOptions.get().opacity,
    size: (ctx) => ctx.stores.brushOptions.get().size,
    setSizeAndHardness: (ctx, values) => ctx.stores.brushOptions.set({ ...ctx.stores.brushOptions.get(), ...values }),
    pressureOpacity: (ctx) => ctx.stores.brushOptions.get().pressureAffectsOpacity,
    streamline: (ctx) => ctx.stores.brushOptions.get().smoothing,
    thinning: (ctx) => (ctx.stores.brushOptions.get().pressureAffectsWidth ? PRESSURE_THINNING : 0),
  });
