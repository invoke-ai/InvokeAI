/** Keep ordinary graph compilation eager and canvasGraph lazy. */
export {
  addLoraCollectionLoader,
  addTransformerLoraCollectionLoader,
  addWanLoraLoaders,
  buildImageToImagePipeline,
  compileGenerateGraph,
  FLUX_REDUX_INFLUENCE,
  type ImageToImagePipelineBase,
  resolveGenerateSeed,
} from './core/graph';
export type { FamilyPipelineSettings } from './core/familyGraph';
export {
  addEdge,
  addNode,
  createId,
  getActiveCompatibleLoras,
  getLoadedLoras,
  getRecordedComponents,
  getRecordedVaePrecision,
  hasDistinctWanLowNoiseWeight,
  RECORDED_COMPONENT_KEYS,
  toGraphContract,
  toMetadataLora,
  toMetadataReferenceImage,
  toModelIdentifier,
} from './core/graphBuilder';
export { detectCanvasMode } from './core/canvas/canvasMode';
export { getCompelPromptNodeType, supportsPromptAttentionSyntax } from './core/prompt/compel';
export {
  areControlAdapterValuesValid,
  CONTROL_ADAPTER_KINDS,
  CONTROL_VALIDATION_REASONS,
  type ControlAdapterKind,
  type ControlValidationReason,
  createControlValidationSequence,
  getControlAdapterMinWeight,
  getControlModelUnusableReason,
  getControlValidationReason,
  isControlKindSupportedForBase,
  isControlModelUsableForKind,
} from './core/canvas/controlValidation';
export {
  areRegionalNegativesActive,
  getEffectiveLayoutKind,
  getLayoutDraftRejectionReason,
  getLayoutPromptRejectionReason,
  getLayoutRegionIssue,
  getRegionalGuidanceRejectionReason,
  getRegionalGuidanceSupport,
  getRegionalLoraLoader,
  DEFAULT_REGIONAL_LORA_BORDER,
  isRegionalGuidanceSupportedForBase,
  type RegionalGuidanceInput,
  type RegionalLayoutKind,
  type RegionalLoraInput,
  type RegionalReferenceImageInput,
} from './core/canvas/addRegionalGuidance';
export type { ControlLayerGraphInput } from './core/canvas/addControlLayers';
