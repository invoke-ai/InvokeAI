import type { BackendGraphEdgeContract } from '@workbench/graphContracts';

import { describe, expect, it } from 'vitest';

import {
  buildSamGraph,
  carryDetectLabels,
  documentToExportLocalSamInput,
  isSamDocumentInputValid,
  isSamInputValid,
  pickDefaultObjectDetector,
  resolveObjectDetector,
} from './samGraph';

const edge = (
  sourceNodeId: string,
  sourceField: string,
  targetNodeId: string,
  targetField: string
): BackendGraphEdgeContract => ({
  destination: { field: targetField, node_id: targetNodeId },
  source: { field: sourceField, node_id: sourceNodeId },
});

const baseNodes = {
  'sam-output': {
    id: 'sam-output',
    image: { image_name: 'source.png' },
    invert: false,
    is_intermediate: true,
    type: 'apply_tensor_mask_to_image',
    use_cache: true,
  },
  'sam-source': {
    id: 'sam-source',
    image: { image_name: 'source.png' },
    is_intermediate: true,
    type: 'image',
    use_cache: true,
  },
};

describe('buildSamGraph', () => {
  it('builds the exact prompt graph through Grounding DINO', () => {
    const { graph, outputNodeId } = buildSamGraph({
      applyPolygonRefinement: false,
      imageName: 'source.png',
      input: { prompt: '  cat  ', type: 'prompt' },
      invert: false,
      model: 'segment-anything-2-large',
    });

    expect(outputNodeId).toBe('sam-output');
    expect(graph).toEqual({
      edges: [
        edge('sam-source', 'image', 'sam-segment', 'image'),
        edge('sam-source', 'image', 'sam-detect', 'image'),
        edge('sam-detect', 'collection', 'sam-segment', 'bounding_boxes'),
        edge('sam-segment', 'mask', 'sam-output', 'mask'),
      ],
      id: 'select-object-sam',
      nodes: {
        ...baseNodes,
        'sam-detect': {
          detection_threshold: 0.3,
          id: 'sam-detect',
          is_intermediate: true,
          model: 'grounding-dino-base',
          prompt: 'cat',
          type: 'grounding_dino',
          use_cache: true,
        },
        'sam-segment': {
          apply_polygon_refinement: false,
          id: 'sam-segment',
          is_intermediate: true,
          mask_filter: 'largest',
          model: 'segment-anything-2-large',
          type: 'segment_anything',
          use_cache: true,
        },
      },
    });
  });

  it('builds the exact point-only visual graph with include and exclude labels', () => {
    const { graph } = buildSamGraph({
      applyPolygonRefinement: false,
      imageName: 'source.png',
      input: {
        bbox: null,
        excludePoints: [{ x: 7, y: 8 }],
        includePoints: [
          { x: 1, y: 2 },
          { x: 3, y: 4 },
        ],
        type: 'visual',
      },
      invert: false,
      model: 'segment-anything-2-large',
    });

    expect(graph.edges).toEqual([
      edge('sam-source', 'image', 'sam-segment', 'image'),
      edge('sam-segment', 'mask', 'sam-output', 'mask'),
    ]);
    expect(graph.nodes['sam-segment']).toEqual({
      apply_polygon_refinement: false,
      id: 'sam-segment',
      is_intermediate: true,
      mask_filter: 'largest',
      model: 'segment-anything-2-large',
      point_lists: [
        {
          points: [
            { label: 1, x: 1, y: 2 },
            { label: 1, x: 3, y: 4 },
            { label: -1, x: 7, y: 8 },
          ],
        },
      ],
      type: 'segment_anything',
      use_cache: true,
    });
  });

  it('builds the exact bbox-only visual graph', () => {
    const { graph } = buildSamGraph({
      applyPolygonRefinement: false,
      imageName: 'source.png',
      input: {
        bbox: { height: 20, width: 10, x: 2, y: 3 },
        excludePoints: [],
        includePoints: [],
        type: 'visual',
      },
      invert: false,
      model: 'segment-anything-2-large',
    });

    expect(graph.nodes['sam-segment']).toMatchObject({
      bounding_boxes: [{ x_max: 12, x_min: 2, y_max: 23, y_min: 3 }],
    });
    expect(graph.nodes['sam-segment']).not.toHaveProperty('point_lists');
  });

  it('aligns point and bbox lists for a combined visual graph', () => {
    const { graph } = buildSamGraph({
      applyPolygonRefinement: true,
      imageName: 'source.png',
      input: {
        bbox: { height: 4, width: 3, x: 2, y: 1 },
        excludePoints: [],
        includePoints: [{ x: 3, y: 2 }],
        type: 'visual',
      },
      invert: true,
      model: 'segment-anything-huge',
    });

    expect(graph.nodes['sam-segment']).toMatchObject({
      apply_polygon_refinement: true,
      bounding_boxes: [{ x_max: 5, x_min: 2, y_max: 5, y_min: 1 }],
      model: 'segment-anything-huge',
      point_lists: [{ points: [{ label: 1, x: 3, y: 2 }] }],
    });
    expect(graph.nodes['sam-output']).toMatchObject({ invert: true });
  });

  it.each([
    { prompt: '   ', type: 'prompt' } as const,
    { bbox: null, excludePoints: [], includePoints: [], type: 'visual' } as const,
    {
      bbox: { height: 2, width: -1, x: 0, y: 0 },
      excludePoints: [],
      includePoints: [],
      type: 'visual',
    } as const,
  ])('rejects invalid input $type', (input) => {
    expect(() =>
      buildSamGraph({
        applyPolygonRefinement: false,
        imageName: 'source.png',
        input,
        invert: false,
        model: 'segment-anything-2-large',
      })
    ).toThrow(input.type === 'prompt' ? 'A Segment Anything object prompt is required.' : 'visual input is required');
  });

  it.each([
    {
      bbox: null,
      excludePoints: [],
      includePoints: [{ x: 1.5, y: 2 }],
      type: 'visual',
    },
    {
      bbox: null,
      excludePoints: [{ x: Number.NaN, y: 2 }],
      includePoints: [],
      type: 'visual',
    },
    {
      bbox: null,
      excludePoints: [],
      includePoints: [{ x: 1, y: Number.POSITIVE_INFINITY }],
      type: 'visual',
    },
    {
      bbox: { height: 2, width: 1.5, x: 0, y: 0 },
      excludePoints: [],
      includePoints: [],
      type: 'visual',
    },
    {
      bbox: { height: 2, width: 1, x: Number.NEGATIVE_INFINITY, y: 0 },
      excludePoints: [],
      includePoints: [],
      type: 'visual',
    },
    {
      bbox: { height: 2, width: 1.5, x: 0, y: 0 },
      excludePoints: [],
      includePoints: [{ x: 1, y: 2 }],
      type: 'visual',
    },
    {
      bbox: { height: 2, width: Number.MAX_VALUE, x: Number.MAX_VALUE, y: 0 },
      excludePoints: [],
      includePoints: [],
      type: 'visual',
    },
  ] as const)('rejects backend-invalid coordinates %#', (input) => {
    expect(isSamInputValid(input)).toBe(false);
    expect(() =>
      buildSamGraph({
        applyPolygonRefinement: false,
        imageName: 'source.png',
        input,
        invert: false,
        model: 'segment-anything-2-large',
      })
    ).toThrow('visual input is required');
  });

  it('rejects a non-finite document bbox even when a finite point is present', () => {
    expect(
      isSamDocumentInputValid({
        bbox: { height: 2, width: Number.POSITIVE_INFINITY, x: 0, y: 0 },
        excludePoints: [],
        includePoints: [{ x: 1.25, y: 2.75 }],
        type: 'visual',
      })
    ).toBe(false);
  });
});

describe('documentToExportLocalSamInput', () => {
  it('subtracts a nonzero export origin, rounds finite points, and discards points outside the export', () => {
    expect(
      documentToExportLocalSamInput(
        {
          bbox: null,
          excludePoints: [{ x: 111.6, y: 210.4 }],
          includePoints: [
            { x: 99, y: 199 },
            { x: 105.4, y: 205.6 },
          ],
          type: 'visual',
        },
        { height: 10, width: 12, x: 100, y: 200 }
      )
    ).toEqual({
      bbox: null,
      excludePoints: [],
      includePoints: [{ x: 5, y: 6 }],
      type: 'visual',
    });
  });

  it('keeps inside edge points while discarding non-finite and outside points', () => {
    expect(
      documentToExportLocalSamInput(
        {
          bbox: null,
          excludePoints: [
            { x: Number.NaN, y: 10 },
            { x: 20, y: Number.POSITIVE_INFINITY },
          ],
          includePoints: [
            { x: 10, y: 20 },
            { x: 21.9, y: 29.9 },
            { x: 22, y: 25 },
          ],
          type: 'visual',
        },
        { height: 10, width: 12, x: 10, y: 20 }
      )
    ).toEqual({
      bbox: null,
      excludePoints: [],
      includePoints: [
        { x: 0, y: 0 },
        { x: 11, y: 9 },
      ],
      type: 'visual',
    });
  });

  it('clips bbox edges in export-local coordinates', () => {
    expect(
      documentToExportLocalSamInput(
        {
          bbox: { height: 30, width: 40, x: 90, y: 190 },
          excludePoints: [],
          includePoints: [],
          type: 'visual',
        },
        { height: 20, width: 30, x: 100, y: 200 }
      )
    ).toEqual({
      bbox: { height: 20, width: 30, x: 0, y: 0 },
      excludePoints: [],
      includePoints: [],
      type: 'visual',
    });
  });

  it('drops a bbox fully outside the export and leaves prompt input unchanged', () => {
    const prompt = { prompt: 'cat', type: 'prompt' } as const;
    expect(documentToExportLocalSamInput(prompt, { height: 20, width: 30, x: 100, y: 200 })).toBe(prompt);
    const converted = documentToExportLocalSamInput(
      {
        bbox: { height: 5, width: 5, x: 10, y: 20 },
        excludePoints: [],
        includePoints: [],
        type: 'visual',
      },
      { height: 20, width: 30, x: 100, y: 200 }
    );
    expect(converted.type).toBe('visual');
    if (converted.type !== 'visual') {
      throw new Error('Expected visual SAM input.');
    }
    expect(converted.bbox).toBeNull();
    expect(isSamInputValid(converted)).toBe(false);
  });

  it.each([
    { height: 0, width: 30, x: 100, y: 200 },
    { height: 20, width: 0, x: 100, y: 200 },
  ])('produces an invalid empty visual input for a zero-size export %#', (exportRect) => {
    const converted = documentToExportLocalSamInput(
      {
        bbox: null,
        excludePoints: [{ x: 101, y: 201 }],
        includePoints: [],
        type: 'visual',
      },
      exportRect
    );

    expect(converted).toEqual({ bbox: null, excludePoints: [], includePoints: [], type: 'visual' });
    expect(isSamInputValid(converted)).toBe(false);
  });
});

const detector = {
  base: 'any',
  hash: 'h',
  key: 'k',
  labels: ['face', 'Hand'],
  name: 'Faces',
  type: 'object_detector',
} as const;
const detectInput = {
  detector,
  labels: ['face', 'Hand'],
  outline: false,
  scoreThreshold: 0.4,
  text: '',
  type: 'detect',
} as const;
const buildDetect = (input: Parameters<typeof buildSamGraph>[0]['input']) =>
  buildSamGraph({
    // Off, as the other modes leave it: detect refines its outlines anyway.
    applyPolygonRefinement: false,
    imageName: 'source.png',
    input,
    invert: true,
    model: 'segment-anything-huge',
  });

describe('buildSamGraph in detect mode', () => {
  const identifier = { base: 'any', hash: 'h', key: 'k', name: 'Faces', type: 'object_detector' };

  it('takes the detector masks without outlines and never inverts', () => {
    const { graph, outputNodeId, resultNodeIds } = buildDetect(detectInput);

    expect(outputNodeId).toBe('sam-output');
    expect(resultNodeIds).toEqual(['sam-objects']);
    expect(graph.nodes['sam-segment']).toBeUndefined();
    expect(graph.nodes['sam-detect']).toMatchObject({
      labels: 'face, Hand',
      max_objects: 32,
      score_threshold: 0.4,
      separate_masks: true,
      type: 'detect_objects',
    });
    expect(graph.nodes['sam-detect']!.model).toEqual(identifier);
    expect(graph.nodes['sam-output']!.invert).toBe(false);
    expect(graph.edges).toEqual([
      edge('sam-source', 'image', 'sam-detect', 'image'),
      edge('sam-detect', 'mask', 'sam-output', 'mask'),
      edge('sam-detect', 'masks', 'sam-objects', 'masks'),
      edge('sam-detect', 'bounding_boxes', 'sam-objects', 'bounding_boxes'),
      edge('sam-source', 'image', 'sam-objects', 'image'),
    ]);
  });

  it('traces outlines with Segment Anything from the detected boxes', () => {
    const { graph } = buildDetect({ ...detectInput, outline: true });

    expect(graph.nodes['sam-detect']!.separate_masks).toBe(false);
    expect(graph.nodes['sam-segment']).toMatchObject({
      apply_polygon_refinement: true,
      mask_filter: 'all',
      model: 'segment-anything-huge',
      separate_masks: true,
    });
    expect(graph.edges).toEqual([
      edge('sam-source', 'image', 'sam-detect', 'image'),
      edge('sam-source', 'image', 'sam-segment', 'image'),
      edge('sam-detect', 'bounding_boxes', 'sam-segment', 'bounding_boxes'),
      edge('sam-segment', 'mask', 'sam-output', 'mask'),
      edge('sam-segment', 'masks', 'sam-objects', 'masks'),
      edge('sam-detect', 'bounding_boxes', 'sam-objects', 'bounding_boxes'),
      edge('sam-source', 'image', 'sam-objects', 'image'),
    ]);
  });

  it('leaves Segment Anything out for SAM 3, even with exact outlines still switched on', () => {
    const sam3 = { ...detector, labels: null, type: 'sam3' } as const;
    const { graph } = buildDetect({ ...detectInput, detector: sam3, labels: [], outline: true, text: 'button' });

    expect(graph.nodes['sam-segment']).toBeUndefined();
    expect(graph.nodes['sam-detect']).toMatchObject({
      labels: 'button',
      model: { type: 'sam3' },
      separate_masks: true,
    });
    expect(graph.edges).toContainEqual(edge('sam-detect', 'masks', 'sam-objects', 'masks'));
  });

  it('sends the typed text to a text detector', () => {
    const input = { ...detectInput, detector: { ...detector, labels: null }, labels: [], text: ' face, hand ' };

    expect(buildDetect(input).graph.nodes['sam-detect']!.labels).toBe('face, hand');
  });

  it.each([
    ['no detector', { ...detectInput, detector: null }],
    ['no picked class, which would mean every class', { ...detectInput, labels: [] }],
    ['blank text', { ...detectInput, detector: { ...detector, labels: null }, text: ' , . ' }],
  ])('is invalid with %s', (_name, input) => {
    expect(isSamDocumentInputValid(input)).toBe(false);
    expect(() => buildDetect(input)).toThrow();
  });
});

describe('object detector choice', () => {
  const model = (key: string, name: string, labels: string[] | null, type = 'object_detector') =>
    ({ base: 'any', hash: 'h', key, labels, name, type }) as never;

  it('defaults to the first by name with a class list, else the first', () => {
    const text = model('t', 'Alpha', null);
    expect(pickDefaultObjectDetector([model('z', 'Zeta', ['a']), text, model('b', 'Beta', ['b'])])?.key).toBe('b');
    expect(pickDefaultObjectDetector([model('z', 'Zeta', null), text])?.key).toBe('t');
    expect(pickDefaultObjectDetector([])).toBeNull();
  });

  it('prefers SAM 3 over other text detectors, but not over a class list', () => {
    const text = model('t', 'Alpha', null);
    const sam3 = model('s', 'SAM 3', null, 'sam3');
    expect(pickDefaultObjectDetector([text, sam3])).toMatchObject({ key: 's', labels: null, type: 'sam3' });
    expect(pickDefaultObjectDetector([text, sam3, model('z', 'Zeta', ['a'])])?.key).toBe('z');
  });

  it('keeps the same detector object until its record changes, and drops an uninstalled one', () => {
    const record = model('k', 'Faces', ['face', 'Hand']);
    expect(resolveObjectDetector(detector, [record])).toBe(detector);
    expect(resolveObjectDetector(detector, [model('k', 'Faces', ['face'])])?.labels).toEqual(['face']);
    expect(resolveObjectDetector(detector, [])).toBeNull();
  });

  it('carries picked classes over by name, in the new spelling', () => {
    expect(carryDetectLabels(['Face', 'dog'], detector)).toEqual(['face']);
    expect(carryDetectLabels(['face'], { ...detector, labels: null })).toEqual([]);
  });
});
