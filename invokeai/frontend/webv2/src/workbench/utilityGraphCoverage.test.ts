/** Cover the utility graphs Canvas and the gallery run against the backend-validated node/field/literal fixture. */

import type { TransformOptions } from '@workbench/canvas-engine/api';
import type { SamModel } from '@workbench/canvas-operations/api';
import type { BackendGraphContract } from '@workbench/graphContracts';

import { createGraphContractRecorder } from '@platform/core/graphContractRecorder.testing';
import { createTestStubRasterBackend } from '@workbench/canvas-engine/render/raster.testStub';
import { buildFilterDefaults, buildFilterGraph, CONTROL_FILTERS } from '@workbench/canvas-operations/filterGraphs';
import { buildSamGraph } from '@workbench/canvas-operations/samGraph';
import { createTransformResampler } from '@workbench/canvas-operations/transformResampling';
import { buildPbrMapsGraph } from '@workbench/image-actions/pbrMapsGraph';
import { describe, expect, it } from 'vitest';

type Operations = Record<string, BackendGraphContract[]>;

// Typed as exhaustive records so a new option is a type error here instead of a silently uncovered graph.
const SAM_MODELS = Object.keys({
  'segment-anything-2-large': true,
  'segment-anything-huge': true,
} satisfies Record<Extract<SamModel, string>, true>) as Extract<SamModel, string>[];
const RESAMPLE_MODES = Object.keys({
  bicubic: true,
  bilinear: true,
  hamming: true,
  lanczos: true,
} satisfies Record<TransformOptions['resampleMode'], true>) as TransformOptions['resampleMode'][];

const SPANDREL_MODEL = {
  base: 'any',
  hash: 'spandrel-hash',
  key: 'spandrel',
  name: 'spandrel',
  type: 'spandrel_image_to_image',
};

const samGraphs = (): Operations => {
  const visual = {
    bbox: { height: 40, width: 30, x: 5, y: 6 },
    excludePoints: [{ x: 3, y: 4 }],
    includePoints: [{ x: 1, y: 2 }],
    type: 'visual',
  } as const;
  const inputs = { prompt: { prompt: 'a cat', type: 'prompt' }, visual } as const;

  const birefnet = {
    base: 'any',
    hash: 'birefnet-hash',
    key: 'birefnet',
    name: 'BiRefNet',
    type: 'birefnet',
  } as const;

  const sam3 = { base: 'any', hash: 'sam3-hash', key: 'sam3', name: 'SAM 3', type: 'sam3' } as const;

  return {
    // SAM 3 takes the text prompt directly: no Grounding DINO node, every instance kept.
    'select-object:prompt-sam3': [false, true].flatMap((invert) =>
      [false, true].map(
        (applyPolygonRefinement) =>
          buildSamGraph({
            applyPolygonRefinement,
            imageName: 'source.png',
            input: inputs.prompt,
            invert,
            model: sam3,
          }).graph
      )
    ),
    'select-object:birefnet': [
      buildSamGraph({
        applyPolygonRefinement: false,
        imageName: 'source.png',
        input: { model: birefnet, type: 'automatic' },
        invert: false,
        model: SAM_MODELS[0],
      }).graph,
    ],
    ...Object.fromEntries(
      (['visual', 'prompt'] as const).map((mode) => [
        `select-object:${mode}`,
        SAM_MODELS.flatMap((model) =>
          [false, true].flatMap((invert) =>
            [false, true].map(
              (applyPolygonRefinement) =>
                buildSamGraph({ applyPolygonRefinement, imageName: 'source.png', input: inputs[mode], invert, model })
                  .graph
            )
          )
        ),
      ])
    ),
  };
};

/**
 * Each filter at its defaults, then with every enum option, flipped boolean and number bound (min, max and the value a
 * param coerces below its min to), plain and over a transparent layer. Several frontend maxima sit exactly on a backend
 * limit, and the blur radius of 0 skips the padding nodes.
 */
const filterGraphs = (): Operations =>
  Object.fromEntries(
    CONTROL_FILTERS.map((definition) => {
      const defaults = { ...buildFilterDefaults(definition), model: SPANDREL_MODEL };
      const variants = [
        defaults,
        ...definition.params.flatMap((param) => {
          if (param.kind === 'enum') {
            return param.options.map(({ value }) => ({ ...defaults, [param.key]: value }));
          }
          if (param.kind === 'number') {
            return [
              ...new Set([param.min, param.max, ...(param.coerceMin === undefined ? [] : [param.coerceMin])]),
            ].map((value) => ({ ...defaults, [param.key]: value }));
          }
          return param.kind === 'boolean' ? [{ ...defaults, [param.key]: !param.default }] : [];
        }),
      ];

      return [
        `filter:${definition.type}`,
        variants.flatMap((settings) => [
          buildFilterGraph(definition.type, 'source.png', settings).graph,
          // Control detection and layer filters both pass the layer size and ask to keep its transparency.
          buildFilterGraph(definition.type, 'source.png', settings, {
            height: 64,
            preserveTransparency: true,
            width: 48,
          }).graph,
        ]),
      ];
    })
  );

const resampleGraphs = async (): Promise<BackendGraphContract[]> => {
  const graphs: BackendGraphContract[] = [];
  const target = { height: 32, width: 48 };
  const backend = createTestStubRasterBackend();
  backend.createImageBitmap = () => Promise.resolve({ ...target, close: () => undefined } as unknown as ImageBitmap);
  const resample = createTransformResampler({
    backend,
    lifetime: new AbortController().signal,
    resolveImage: () => Promise.resolve(new Blob()),
    runGraph: ({ graph }) => {
      graphs.push(graph);
      return Promise.resolve({ ...target, imageName: 'resized.png' });
    },
    upload: () => Promise.resolve({ imageName: 'source.png' }),
  });

  for (const mode of RESAMPLE_MODES) {
    await resample(backend.createSurface(96, 64), target, mode, new AbortController().signal);
  }

  return graphs;
};

/** Object values the builders construct themselves (SAM points and boxes, blank-image colors), as opposed to model identifiers and fixture images. */
const isBuilderMadeObject = (value: object): boolean => {
  const record = value as Record<string, unknown>;
  return !('image_name' in record) && !('key' in record && 'hash' in record);
};

describe('utility graph coverage', () => {
  it('emits the node types, fields and connections the backend has to provide', async () => {
    const operations: Operations = {
      ...samGraphs(),
      ...filterGraphs(),
      pbr: [
        buildPbrMapsGraph({ boardId: null, imageName: 'source.png' }),
        buildPbrMapsGraph({ boardId: 'none', imageName: 'source.png' }),
        buildPbrMapsGraph({ boardId: 'board-1', imageName: 'source.png' }),
      ] as BackendGraphContract[],
      resample: await resampleGraphs(),
    };
    const recorder = createGraphContractRecorder({ keepObject: isBuilderMadeObject });
    const byBase: Record<string, { nodeTypes: string[] }> = {};

    for (const [operation, graphs] of Object.entries(operations)) {
      byBase[operation] = {
        nodeTypes: [...new Set(graphs.flatMap((graph) => Object.values(graph.nodes).map((node) => node.type)))].sort(),
      };
      graphs.forEach((graph) => recorder.record(graph));
    }

    await expect(
      recorder.serialize(
        'Generated by src/workbench/utilityGraphCoverage.test.ts; regenerate with `vitest -u`. ' +
          'Excluded from oxfmt so the test alone owns its layout. byBase is keyed by operation ' +
          '(Select Object, each control filter, PBR maps, transform resampling), not by ' +
          'architecture. Consumed by tests/app/invocations/test_frontend_graph_node_types.py, ' +
          'which checks every node type, edge field and literal input value below against the ' +
          'backend invocation registry, and every connection for whether the backend considers ' +
          'the two field types compatible. An empty literalInputs value list means the field is ' +
          'set to a model identifier or an image, so only its name is checked.',
        byBase
      )
    ).toMatchFileSnapshot('./__snapshots__/utilityGraphNodeTypes.json');
  });
});
