import type { OverlayState } from './render/overlayRenderer';
import type { RasterBackend, RasterSurface } from './render/raster';

import { VectorEditingController } from './controllers/vectorEditingController';
import { traceVectorLayer } from './controllers/vectorTraceController';
import { createVectorLayer, nextVectorLayerName } from './document/vectorLayerFactories';
import { drawVectorEditOverlay } from './render/vectorEditOverlay';
import { drawVectorGuides } from './render/vectorGuides';
import { createVectorStrokePreviewRenderer } from './render/vectorStrokePreview';
import { createVectorShapeTool } from './tools/vectorShapeTool';

/** Vector controllers, tools and rendering share the engine lifetime. */
export const createVectorRuntime = (
  options: ConstructorParameters<typeof VectorEditingController>[0],
  backend: RasterBackend
) => {
  const strokePreview = createVectorStrokePreviewRenderer(backend);
  return {
    editor: new VectorEditingController(options),
    shape: createVectorShapeTool(),
    createLayer: createVectorLayer,
    nextLayerName: nextVectorLayerName,
    trace: traceVectorLayer,
    clearStrokePreview: strokePreview.clear,
    render: (ctx: RasterSurface['ctx'], state: OverlayState): void => {
      strokePreview.draw(ctx, state);
      drawVectorGuides(ctx, state.view, state.vectorGuides ?? [], state.vectorShapePreview ?? null);
      drawVectorEditOverlay(ctx, state.view, state.vectorEdit ?? null);
    },
  };
};

export type VectorRuntime = ReturnType<typeof createVectorRuntime>;
