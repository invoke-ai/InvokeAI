/** Cover the utility graphs Canvas and the gallery run against the backend-validated node/field/literal fixture. */

import type { TransformResamplingDeps } from '@workbench/canvas-operations/transformResampling';
import type { BackendGraphContract } from '@workbench/graphContracts';

import { createGraphContractRecorder } from '@platform/core/graphContractRecorder.testing';
import { buildFilterDefaults, buildFilterGraph, CONTROL_FILTERS } from '@workbench/canvas-operations/filterGraphs';
import { buildSamGraph } from '@workbench/canvas-operations/samGraph';
import { createTransformResampler } from '@workbench/canvas-operations/transformResampling';
import { buildPbrMapsGraph } from '@workbench/image-actions/pbrMapsGraph';
import { describe, expect, it } from 'vitest';

type Operations = Record<string, BackendGraphContract[]>;

const SAM_MODELS = ['segment-anything-2-large', 'segment-anything-huge'] as const;
const RESAMPLE_MODES = ['bilinear', 'bicubic', 'hamming', 'lanczos'] as const;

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

/** Each filter at its defaults, then with every enum option and flipped boolean, plain and over a transparent layer. */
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
  const resample = createTransformResampler({
    backend: { encodeSurface: () => Promise.resolve(new Blob()) },
    lifetime: new AbortController().signal,
    runGraph: ({ graph }: { graph: BackendGraphContract }) => {
      graphs.push(graph);
      return Promise.reject(new Error('captured'));
    },
    upload: () => Promise.resolve({ imageName: 'source.png' }),
  } as unknown as TransformResamplingDeps);

  for (const mode of RESAMPLE_MODES) {
    await expect(resample({} as never, { height: 32, width: 48 }, mode, new AbortController().signal)).rejects.toThrow(
      'captured'
    );
  }

  return graphs;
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
    const recorder = createGraphContractRecorder();
    const byBase: Record<string, { nodeTypes: string[] }> = {};

    for (const [operation, graphs] of Object.entries(operations)) {
      expect(graphs.length, `${operation} produced no graph`).toBeGreaterThan(0);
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
          'set to something other than a scalar, so only its name is checked.',
        byBase
      )
    ).toMatchFileSnapshot('./__snapshots__/utilityGraphNodeTypes.json');
  });
});
