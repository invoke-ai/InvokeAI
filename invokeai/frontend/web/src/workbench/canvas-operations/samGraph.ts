import type { ModelConfig } from '@features/models';
import type { Rect, Vec2 } from '@workbench/canvas-engine/api';
import type { ObjectDetectorRef, SamDetectInput, SamInput, SamModel } from '@workbench/canvas-operations/api';
import type { BackendGraphContract, BackendInvocationContract } from '@workbench/graphContracts';
export type { SamInput, SamModel } from '@workbench/canvas-operations/api';

import { addEdge, addNode } from '@features/generation/graph';
import { documentToExportLocalSamPoint } from '@workbench/canvas-engine/api';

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
  /** Nodes whose results the caller needs besides the output image. */
  resultNodeIds?: readonly string[];
}

/** The most objects one detection returns, best score first. */
export const DETECT_MAX_OBJECTS = 32;

export const toObjectDetectorRef = (model: ModelConfig): ObjectDetectorRef => {
  const known = Array.isArray(model.labels)
    ? model.labels.filter((label): label is string => typeof label === 'string')
    : [];
  // The node splits its labels at commas, so a class whose name holds one could never be asked for.
  const labels = known.filter((label) => !label.includes(','));
  return {
    base: model.base,
    hash: model.hash,
    key: model.key,
    labels: known.length > 0 ? labels : null,
    name: model.name,
    type: model.type === 'sam3' ? 'sam3' : 'object_detector',
  };
};

const installedDetectors = (models: readonly ModelConfig[]): ModelConfig[] =>
  models.filter((model) => (model.type === 'object_detector' || model.type === 'sam3') && !model.is_missing);

/** The first installed detector by name that has a class list, else a SAM 3 model, else the first installed one. */
export const pickDefaultObjectDetector = (models: readonly ModelConfig[]): ObjectDetectorRef | null => {
  const detectors = installedDetectors(models)
    .sort((left, right) => left.name.localeCompare(right.name))
    .map(toObjectDetectorRef);
  return (
    detectors.find((detector) => detector.labels !== null) ??
    detectors.find((detector) => detector.type === 'sam3') ??
    detectors[0] ??
    null
  );
};

/** SAM 3's masks are outlines already, so there is nothing for Segment Anything to trace. */
export const isSam3Detector = (detector: ObjectDetectorRef | null): boolean => detector?.type === 'sam3';

/** Whether Segment Anything takes part in a detection. The switch keeps its value while it has no say. */
export const usesExactOutline = ({ detector, outline }: SamDetectInput): boolean =>
  outline && !isSam3Detector(detector);

const isSameDetector = (left: ObjectDetectorRef, right: ObjectDetectorRef): boolean =>
  left.key === right.key && left.hash === right.hash && JSON.stringify(left.labels) === JSON.stringify(right.labels);

/** The detector as the library has it now (the same object while unchanged), or null once it is gone. */
export const resolveObjectDetector = (
  detector: ObjectDetectorRef,
  models: readonly ModelConfig[]
): ObjectDetectorRef | null => {
  const model = installedDetectors(models).find((candidate) => candidate.key === detector.key);
  if (!model) {
    return null;
  }
  const current = toObjectDetectorRef(model);
  return isSameDetector(current, detector) ? detector : current;
};

/** The picked classes the detector also has, in its spelling. A text detector has none. */
export const carryDetectLabels = (labels: readonly string[], detector: ObjectDetectorRef): string[] => {
  const known = new Map((detector.labels ?? []).map((label) => [label.toLowerCase(), label]));
  return labels.flatMap((label) => known.get(label.toLowerCase()) ?? []);
};

const hasDetectTarget = ({ detector, labels, scoreThreshold, text }: SamDetectInput): boolean =>
  detector !== null &&
  scoreThreshold >= 0 &&
  scoreThreshold <= 1 &&
  // An empty class list would ask for every class, so it is never valid.
  (detector.labels === null ? text.split(',').some((part) => part.replace(/\./g, '').trim()) : labels.length > 0);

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

/** Validates document-space inputs before scheduling or stable hashing. */
export const isSamDocumentInputValid = (input: SamInput): boolean => {
  if (input.type === 'prompt') {
    return input.prompt.trim().length > 0;
  }
  if (input.type === 'detect') {
    return hasDetectTarget(input);
  }
  const points = [...input.includePoints, ...input.excludePoints];
  const hasBox = input.bbox !== null && input.bbox !== undefined;
  const boxIsValid = input.bbox === null || input.bbox === undefined || isFiniteBox(input.bbox);
  return points.every(isFinitePoint) && boxIsValid && (points.length > 0 || hasBox);
};

export const isSamInputValid = (input: SamInput): boolean => {
  if (input.type === 'prompt') {
    return input.prompt.trim().length > 0;
  }
  if (input.type === 'detect') {
    return hasDetectTarget(input);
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

const buildDetectGraph = (options: BuildSamGraphOptions, input: SamDetectInput): BuiltSamGraph => {
  const { detector, scoreThreshold } = input;
  const outline = usesExactOutline(input);
  if (!detector) {
    throw new Error('An object detector is required.');
  }
  const graph: BackendGraphContract = { edges: [], id: 'select-object-detect', nodes: {} };
  const source = addNode(graph, { id: 'sam-source', image: { image_name: options.imageName }, type: 'image' });
  const detect = addNode(graph, {
    id: 'sam-detect',
    labels: detector.labels === null ? input.text.trim() : input.labels.join(', '),
    max_objects: DETECT_MAX_OBJECTS,
    model: {
      base: detector.base,
      hash: detector.hash,
      key: detector.key,
      name: detector.name,
      type: detector.type,
    },
    score_threshold: scoreThreshold,
    separate_masks: !outline,
    type: 'detect_objects',
  });
  // The cut-out is never inverted: every found object stays visible over the image.
  const output = addNode(graph, {
    id: 'sam-output',
    image: { image_name: options.imageName },
    invert: false,
    type: 'apply_tensor_mask_to_image',
  });
  const objects = addNode(graph, { id: 'sam-objects', type: 'crop_masks' });
  addEdge(graph, source, 'image', detect, 'image');
  let masks: BackendInvocationContract = detect;
  if (outline) {
    const segment = addNode(graph, {
      // Always refined here: stray specks far from an object would be inpainted and stretch its mask's bounds.
      apply_polygon_refinement: true,
      id: 'sam-segment',
      mask_filter: 'all',
      model: options.model,
      separate_masks: true,
      type: 'segment_anything',
    });
    addEdge(graph, source, 'image', segment, 'image');
    addEdge(graph, detect, 'bounding_boxes', segment, 'bounding_boxes');
    masks = segment;
  }
  addEdge(graph, masks, 'mask', output, 'mask');
  addEdge(graph, masks, 'masks', objects, 'masks');
  addEdge(graph, detect, 'bounding_boxes', objects, 'bounding_boxes');
  // Transparent source pixels are left out of each object, as the preview leaves them out.
  addEdge(graph, source, 'image', objects, 'image');

  return { graph, outputNodeId: output.id, resultNodeIds: [objects.id] };
};

export const buildSamGraph = (options: BuildSamGraphOptions): BuiltSamGraph => {
  if (options.input.type === 'detect' && isSamInputValid(options.input)) {
    return buildDetectGraph(options, options.input);
  }
  if (!isSamInputValid(options.input)) {
    throw new Error(
      options.input.type === 'prompt'
        ? 'A Segment Anything object prompt is required.'
        : options.input.type === 'detect'
          ? 'An object detector and something to find are required.'
          : 'A Segment Anything visual input is required.'
    );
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
