/**
 * Sole caller interface for the complete Canvas module.
 *
 * The rendering core depends only on `capabilities.ts`; this facade may compose core capabilities with Canvas-owned
 * application workflows without reversing the core dependency direction.
 */
export * from './capabilities';
export { CONTROL_TYPES } from './contracts';
export { DEFAULT_VECTOR_GUIDE_COLOR, DEFAULT_VECTOR_STROKE_COLOR, DEFAULT_VECTOR_STROKE_WIDTH } from './contracts';
export {
  controlDetectionInputKey,
  getControlDetectionInput,
  isControlMapCurrent,
  needsControlDetection,
  restoreControlOriginal,
} from './document/controlDerivation';
export {
  advanceMaskFillColors,
  createControlLayer,
  type CreateControlLayerInput,
  DEFAULT_INPAINT_MASK_FILL,
  DEFAULT_REGIONAL_GUIDANCE_FILL_COLOR,
  nextControlLayerName,
  nextMaskFillColor,
  resetMaskFillColors,
} from './document/layerFactories';
export {
  smoothedWarpFilter,
  warpBakeFilter,
  warpHonoursSmoothing,
  willTransformApplyRasterize,
} from './controllers/transformBakePlan';
export { createVectorLayer, nextVectorLayerName } from './document/vectorLayerFactories';
export { shapeDrawsOnLayer } from './tools/shapeTarget';
export { transformFrameRect } from './transform/transformFrame';
export type { LayerWarp, TransformMode, WarpPreset, WarpStyle } from './transform/warp/warpContracts';
export { type WarpSplitKind, warpGridOf, warpSelectionFacts } from './transform/warp/warpEdits';
export { isWarpIdentity } from './transform/warp/warpMap';
export { MAX_WARP_GRID } from './transform/warp/warpMesh';
export { DEFAULT_WARP_PRESET_VALUES, WARP_STYLES } from './transform/warp/warpPresets';
