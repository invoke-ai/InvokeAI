import type { Rect, Vec2 } from '@workbench/canvas-engine/api';
import type {
  BirefnetModelIdentifier,
  Sam3ModelIdentifier,
  SamInput,
  SamModel,
} from '@workbench/canvas-operations/api';
import type { BackendGraphContract } from '@workbench/graphContracts';
export type { SamInput, SamModel } from '@workbench/canvas-operations/api';

import { addEdge, addNode } from '@features/generation/graph';
import { documentToExportLocalSamPoint } from '@workbench/canvas-engine/api';

/** The model a session starts with, and the one visual mode falls back to when a SAM 3 model was chosen. */
export const DEFAULT_SAM_MODEL = 'segment-anything-2-large' satisfies SamModel;

export interface BuildSamGraphOptions {
  imageName: string;
  input: SamInput;
  model: SamModel;
  invert: boolean;
  applyPolygonRefinement: boolean;
}

export interface BuiltSamGraph {
  graph: BackendGraphContract;
  outputNodeId: string;
}

const clamp = (value: number, min: number, max: number): number => Math.min(max, Math.max(min, value));

const isFinitePoint = ({ x, y }: Vec2): boolean => Number.isFinite(x) && Number.isFinite(y);
const isIntegerPoint = (point: Vec2): boolean =>
  isFinitePoint(point) && Number.isInteger(point.x) && Number.isInteger(point.y);
const isFiniteBox = (bbox: Rect): boolean =>
  Number.isFinite(bbox.x) &&
  Number.isFinite(bbox.y) &&
  Number.isFinite(bbox.width) &&
  Number.isFinite(bbox.height) &&
  bbox.width > 0 &&
  bbox.height > 0 &&
  Number.isFinite(bbox.x + bbox.width) &&
  Number.isFinite(bbox.y + bbox.height) &&
  bbox.x + bbox.width > bbox.x &&
  bbox.y + bbox.height > bbox.y;
const isIntegerBox = (bbox: Rect): boolean =>
  isFiniteBox(bbox) &&
  Number.isInteger(bbox.x) &&
  Number.isInteger(bbox.y) &&
  Number.isInteger(bbox.width) &&
  Number.isInteger(bbox.height);

export const toBirefnetModelIdentifier = (model: Omit<BirefnetModelIdentifier, 'type'>): BirefnetModelIdentifier => ({
  base: model.base,
  hash: model.hash,
  key: model.key,
  name: model.name,
  type: 'birefnet',
});

/** The first BiRefNet model by name; a code-point comparison keeps the pick the same in every locale. */
export const pickDefaultBirefnetModel = (
  models: readonly (Omit<BirefnetModelIdentifier, 'type'> & { type: string })[]
): BirefnetModelIdentifier | null => {
  const [first] = models
    .filter((model) => model.type === 'birefnet')
    .sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
  return first ? toBirefnetModelIdentifier(first) : null;
};

export const toSam3ModelIdentifier = (model: Omit<Sam3ModelIdentifier, 'type'>): Sam3ModelIdentifier => ({
  base: model.base,
  hash: model.hash,
  key: model.key,
  name: model.name,
  type: 'sam3',
});

export const isSam3Model = (model: SamModel): model is Sam3ModelIdentifier => typeof model === 'object';

/** SAM 3 models are the same model by key; the built-in ones are literals. */
export const isSameSamModel = (a: SamModel, b: SamModel): boolean =>
  isSam3Model(a) ? isSam3Model(b) && a.key === b.key : a === b;

/**
 * The model prompt mode starts with or switches to: the remembered choice, unless it is a SAM 3 model that is no longer
 * installed, which falls back to the default SAM 2. Visual mode never calls this; it only ever uses the built-ins.
 */
export const resolvePromptSamModel = (
  remembered: SamModel,
  models: readonly (Omit<Sam3ModelIdentifier, 'type'> & { type: string })[]
): SamModel => {
  if (!isSam3Model(remembered)) {
    return remembered;
  }
  const installed = models.find((model) => model.type === 'sam3' && model.key === remembered.key);
  return installed ? toSam3ModelIdentifier(installed) : DEFAULT_SAM_MODEL;
};

/** Validates document-space inputs before scheduling or stable hashing. */
export const isSamDocumentInputValid = (input: SamInput): boolean => {
  if (input.type === 'automatic') {
    return input.model !== null;
  }
  if (input.type === 'prompt') {
    return input.prompt.trim().length > 0;
  }
  const points = [...input.includePoints, ...input.excludePoints];
  const hasBox = input.bbox !== null && input.bbox !== undefined;
  const boxIsValid = input.bbox === null || input.bbox === undefined || isFiniteBox(input.bbox);
  return points.every(isFinitePoint) && boxIsValid && (points.length > 0 || hasBox);
};

export const isSamInputValid = (input: SamInput): boolean => {
  if (input.type === 'automatic') {
    return input.model !== null;
  }
  if (input.type === 'prompt') {
    return input.prompt.trim().length > 0;
  }
  const points = [...input.includePoints, ...input.excludePoints];
  const hasBox = input.bbox !== null && input.bbox !== undefined;
  const boxIsValid = input.bbox === null || input.bbox === undefined || isIntegerBox(input.bbox);
  return points.every(isIntegerPoint) && boxIsValid && (points.length > 0 || hasBox);
};

/** Converts document-space visual prompts to the pixel coordinates of a bounded layer export. */
export const documentToExportLocalSamInput = (input: SamInput, exportRect: Rect): SamInput => {
  if (input.type !== 'visual') {
    return input;
  }

  if (
    !Number.isFinite(exportRect.x) ||
    !Number.isFinite(exportRect.y) ||
    !Number.isInteger(exportRect.width) ||
    !Number.isInteger(exportRect.height) ||
    exportRect.width <= 0 ||
    exportRect.height <= 0
  ) {
    return { bbox: null, excludePoints: [], includePoints: [], type: 'visual' };
  }

  const convertPoints = (points: readonly Vec2[]): Vec2[] =>
    points.flatMap((point) => {
      const converted = documentToExportLocalSamPoint(point, exportRect);
      return converted ? [converted] : [];
    });
  let bbox: Rect | null = null;
  if (input.bbox && isFiniteBox(input.bbox)) {
    const xMin = clamp(Math.round(input.bbox.x - exportRect.x), 0, exportRect.width);
    const yMin = clamp(Math.round(input.bbox.y - exportRect.y), 0, exportRect.height);
    const xMax = clamp(Math.round(input.bbox.x + input.bbox.width - exportRect.x), 0, exportRect.width);
    const yMax = clamp(Math.round(input.bbox.y + input.bbox.height - exportRect.y), 0, exportRect.height);
    if (xMax > xMin && yMax > yMin) {
      bbox = { height: yMax - yMin, width: xMax - xMin, x: xMin, y: yMin };
    }
  }

  return {
    bbox,
    excludePoints: convertPoints(input.excludePoints),
    includePoints: convertPoints(input.includePoints),
    type: 'visual',
  };
};

const buildBirefnetGraph = (imageName: string, model: BirefnetModelIdentifier): BuiltSamGraph => {
  const graph: BackendGraphContract = { edges: [], id: 'select-object-birefnet', nodes: {} };
  const source = addNode(graph, { id: 'birefnet-source', image: { image_name: imageName }, type: 'image' });
  // Resolution 0 runs the model at its own resolution; the node's `image` output is the cut-out with its soft alpha.
  const output = addNode(graph, { id: 'birefnet-output', model, resolution: 0, type: 'birefnet_remove_background' });
  addEdge(graph, source, 'image', output, 'image');
  return { graph, outputNodeId: output.id };
};

const buildSam3Graph = (options: BuildSamGraphOptions, model: Sam3ModelIdentifier, prompt: string): BuiltSamGraph => {
  const graph: BackendGraphContract = { edges: [], id: 'select-object-sam3', nodes: {} };
  const source = addNode(graph, { id: 'sam-source', image: { image_name: options.imageName }, type: 'image' });
  const segment = addNode(graph, {
    apply_polygon_refinement: options.applyPolygonRefinement,
    id: 'sam-segment',
    // The SAM 1/2 path keeps only the 'largest' mask because Grounding DINO's boxes are a loose guess. SAM 3 finds
    // every instance of the phrase itself, and "all the dogs" is what a person typing "dog" expects to select.
    mask_filter: 'all',
    model,
    prompt,
    type: 'sam3_segment',
  });
  const output = addNode(graph, {
    id: 'sam-output',
    image: { image_name: options.imageName },
    invert: options.invert,
    type: 'apply_tensor_mask_to_image',
  });
  addEdge(graph, source, 'image', segment, 'image');
  addEdge(graph, segment, 'mask', output, 'mask');
  return { graph, outputNodeId: output.id };
};

export const buildSamGraph = (options: BuildSamGraphOptions): BuiltSamGraph => {
  if (options.input.type === 'automatic') {
    if (!options.input.model) {
      throw new Error('A BiRefNet model is required.');
    }
    if (options.invert) {
      throw new Error('Background removal cannot invert its result.');
    }
    return buildBirefnetGraph(options.imageName, options.input.model);
  }
  if (!isSamInputValid(options.input)) {
    throw new Error(
      options.input.type === 'prompt'
        ? 'A Segment Anything object prompt is required.'
        : 'A Segment Anything visual input is required.'
    );
  }

  if (isSam3Model(options.model)) {
    if (options.input.type !== 'prompt') {
      throw new Error('SAM 3 only segments from a text prompt here.');
    }
    return buildSam3Graph(options, options.model, options.input.prompt.trim());
  }

  const graph: BackendGraphContract = { edges: [], id: 'select-object-sam', nodes: {} };
  const source = addNode(graph, {
    id: 'sam-source',
    image: { image_name: options.imageName },
    type: 'image',
  });
  const points =
    options.input.type === 'visual'
      ? [
          ...options.input.includePoints.map(({ x, y }) => ({ label: 1, x, y })),
          ...options.input.excludePoints.map(({ x, y }) => ({ label: -1, x, y })),
        ]
      : [];
  const bbox = options.input.type === 'visual' ? options.input.bbox : null;
  const segment = addNode(graph, {
    ...(points.length > 0 ? { point_lists: [{ points }] } : {}),
    ...(bbox
      ? {
          bounding_boxes: [
            {
              x_max: bbox.x + bbox.width,
              x_min: bbox.x,
              y_max: bbox.y + bbox.height,
              y_min: bbox.y,
            },
          ],
        }
      : {}),
    apply_polygon_refinement: options.applyPolygonRefinement,
    id: 'sam-segment',
    mask_filter: 'largest',
    model: options.model,
    type: 'segment_anything',
  });
  const output = addNode(graph, {
    id: 'sam-output',
    image: { image_name: options.imageName },
    invert: options.invert,
    type: 'apply_tensor_mask_to_image',
  });

  addEdge(graph, source, 'image', segment, 'image');
  if (options.input.type === 'prompt') {
    const detect = addNode(graph, {
      detection_threshold: 0.3,
      id: 'sam-detect',
      model: 'grounding-dino-base',
      prompt: options.input.prompt.trim(),
      type: 'grounding_dino',
    });
    addEdge(graph, source, 'image', detect, 'image');
    addEdge(graph, detect, 'collection', segment, 'bounding_boxes');
  }
  addEdge(graph, segment, 'mask', output, 'mask');

  return { graph, outputNodeId: output.id };
};
