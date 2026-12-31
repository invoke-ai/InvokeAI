/**
 * Eraser binds shared paint gestures to destination-out with eraser size/opacity and no color. Pen pressure may thin
 * the width like the brush; it never modulates erase strength. Gesture state is per engine.
 */

import { PRESSURE_THINNING } from '@workbench/canvas-engine/tools/paintConstants';
import { createPaintTool } from '@workbench/canvas-engine/tools/paintTool';

import type { Tool } from './tool';

export const createEraserTool = (): Tool =>
  createPaintTool({
    color: () => '#000000',
    composite: 'destination-out',
    id: 'eraser',
    hardness: (ctx) => ctx.stores.eraserOptions.get().hardness,
    opacity: (ctx) => ctx.stores.eraserOptions.get().opacity,
    pressureOpacity: () => false,
    size: (ctx) => ctx.stores.eraserOptions.get().size,
    setSizeAndHardness: (ctx, values) => ctx.stores.eraserOptions.set({ ...ctx.stores.eraserOptions.get(), ...values }),
    streamline: (ctx) => ctx.stores.eraserOptions.get().smoothing,
    thinning: (ctx) => (ctx.stores.eraserOptions.get().pressureAffectsWidth ? PRESSURE_THINNING : 0),
  });
