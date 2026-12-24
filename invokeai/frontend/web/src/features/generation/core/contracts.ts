/** Public, storage-independent contracts owned by Generation. */
import type { ModelRole } from '@features/models';

export type ResultDestination = 'canvas' | 'gallery';

export interface GenerationProjectSettings {
  useCpuNoise: boolean;
  // The Generate and Canvas output filters are required so that a caller passing its settings structurally breaks the
  // build when it renames one, instead of silently turning a safety filter off.
  /** Blur images the NSFW checker flags before they are saved. */
  useNsfwChecker: boolean;
  /** Stamp an invisible watermark into every saved image. */
  useWatermark: boolean;
}

export interface PromptHistoryItem {
  positivePrompt: string;
  negativePrompt: string | null;
}

export interface BackendInvocationContract {
  id: string;
  type: string;
  [key: string]: unknown;
}

export interface BackendGraphEdgeContract {
  type?: 'default' | 'loop_linkage';
  source: { node_id: string; field: string };
  destination: { node_id: string; field: string };
}

export interface BackendGraphContract {
  id: string;
  nodes: Record<string, BackendInvocationContract>;
  edges: BackendGraphEdgeContract[];
}

export interface GraphNodeContract {
  id: string;
  type: string;
  inputs: Record<string, unknown>;
}

export interface GraphEdgeContract {
  id: string;
  sourceNodeId: string;
  sourceField: string;
  targetNodeId: string;
  targetField: string;
  type?: 'default' | 'loop_linkage';
}

export interface GraphContract {
  id: string;
  version: 1;
  label: string;
  nodes: GraphNodeContract[];
  edges: GraphEdgeContract[];
  updatedAt: string;
  backendGraph?: BackendGraphContract;
}

export type KnownGenerationModelBase =
  | 'sd-1'
  | 'sd-2'
  | 'sd-3'
  | 'sdxl'
  | 'sdxl-refiner'
  | 'flux'
  | 'flux2'
  | 'flux3'
  | 'cogview4'
  | 'ernie-image'
  | 'qwen-image'
  | 'qwen-image-2-1'
  | 'z-image'
  | 'ideogram-4'
  | 'ideogram-4-6'
  | 'krea-2'
  | 'anima'
  | 'moss-image'
  | 'minimax-h3-image'
  | 'wan'
  | 'external'
  | 'any'
  | 'unknown';

export type GenerationModelTaxonomyType = string;

export interface GenerationModelCatalogItem {
  key: string;
  name: string;
  base: string;
  type: string;
  format?: string;
  variant?: string | null;
  roles?: readonly ModelRole[];
  hash?: string;
  /** Registered, but its files are gone: listed in the library, never loadable. */
  is_missing?: boolean;
  submodel_type?: string;
  trigger_phrases?: string[] | null;
  default_settings?: {
    scheduler?: string | null;
    steps?: number | null;
    cfg_scale?: number | null;
    guidance?: number | null;
    cfg_rescale_multiplier?: number | null;
    width?: number | null;
    height?: number | null;
    vae?: string | null;
    vae_precision?: string | null;
    components?: Record<string, string> | null;
    weight?: number | null;
  } | null;
  [key: string]: unknown;
}
