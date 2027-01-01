import type { BackendGraphContract } from '@features/generation/core/contracts';
import type { GenerateReferenceImage, GenerateSettings } from '@features/generation/core/types';

import openapi from '@api/openapi.json';
import { satisfiedSettingsFor } from '@features/generation/core/graphCoverage.testing';
import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { describe, expect, it } from 'vitest';

import type { ControlLayerGraphInput } from './addControlLayers';
import type { RegionalGuidanceInput } from './addRegionalGuidance';

import { getRegionalLoraLoader } from './addRegionalGuidance';
import { compile } from './compileCanvasGraph.testing';

seedArchitectureCapabilities();

const lora = (key: string, base: string) => ({ model: { base, key, name: key, type: 'lora' }, weight: 0.5 });

const region = (id: string, overrides: Partial<RegionalGuidanceInput> = {}): RegionalGuidanceInput => ({
  autoNegative: false,
  id,
  maskBounds: { height: 64, width: 64, x: 0, y: 0 },
  maskImageName: `${id}.png`,
  negativePrompt: null,
  positivePrompt: `${id} prompt`,
  referenceImages: [],
  ...overrides,
});

type ShapeArg = Parameters<typeof satisfiedSettingsFor>;

const compileWith = (
  base: ShapeArg[0],
  regions: RegionalGuidanceInput[],
  extra: { settings?: Partial<GenerateSettings>; controlLayers?: ControlLayerGraphInput[] } = {}
) => {
  const { model, settings } = satisfiedSettingsFor(base, { label: 'test' } as ShapeArg[1]);
  return compile(model, 'txt2img', {
    controlLayers: extra.controlLayers,
    regionalGuidance: regions,
    settings: { ...settings, ...extra.settings },
  }).backendGraph;
};

const source = (graph: BackendGraphContract, nodeId: string, field: string) =>
  graph.edges.find((edge) => edge.destination.node_id === nodeId && edge.destination.field === field)?.source.node_id;

const nodesOfType = (graph: BackendGraphContract, type: string) =>
  Object.values(graph.nodes).filter((node) => node.type === type);

interface Schema {
  properties?: Record<string, { default?: unknown }>;
  output?: { $ref: string };
}
const schemas = Object.values(openapi.components.schemas as unknown as Record<string, Schema>);
const invocationSchema = (type: string) => schemas.find((schema) => schema.properties?.type?.default === type);
const outputFields = (schema: Schema) =>
  Object.keys(
    (openapi.components.schemas as unknown as Record<string, Schema>)[schema.output!.$ref.split('/').at(-1)!]!
      .properties!
  );

const SUPPORTED = ['sdxl', 'flux', 'flux2', 'krea-2', 'z-image', 'anima'] as const;

describe('regional LoRAs in the canvas graph', () => {
  it.each(SUPPORTED)('%s wires a loader whose node and fields the backend has', (base) => {
    const graph = compileWith(base, [region('a', { loras: [lora('one', base)], negativePrompt: 'no' })]);
    const loader = getRegionalLoraLoader(base, null)!;
    const schema = invocationSchema(loader.nodeType)!;
    const node = graph.nodes.rg_lora_a_0!;

    expect(node.type).toBe(loader.nodeType);
    for (const key of Object.keys(node).filter((key) => !['id', 'type'].includes(key))) {
      expect(Object.keys(schema.properties!)).toContain(key);
    }
    const into = graph.edges.filter((edge) => edge.destination.node_id === node.id);
    expect(into.map((edge) => edge.destination.field).sort()).toEqual(
      [...loader.encoderFields, loader.modelField, 'mask'].sort()
    );
    for (const edge of graph.edges.filter((edge) => edge.source.node_id === node.id)) {
      expect(outputFields(schema)).toContain(edge.source.field);
    }
    expect(source(graph, 'denoise_latents', loader.modelField)).toBe(node.id);
    for (const field of loader.encoderFields) {
      expect(source(graph, 'rg_pos_cond_a', field)).toBe(node.id);
      expect(source(graph, 'pos_cond', field)).not.toBe(node.id);
    }
  });

  it.each(['sdxl', 'z-image'] as const)(
    '%s chains every region in front of the denoise and keeps each encoder chain in its region',
    (base) => {
      const graph = compileWith(base, [
        region('a', { loras: [lora('one', base), lora('two', base)], negativePrompt: 'no' }),
        region('b', { autoNegative: true, loras: [lora('one', base)] }),
      ]);
      const { encoderFields, modelField } = getRegionalLoraLoader(base, null)!;

      expect(source(graph, 'denoise_latents', modelField)).toBe('rg_lora_b_0');
      expect(source(graph, 'rg_lora_b_0', modelField)).toBe('rg_lora_a_1');
      expect(source(graph, 'rg_lora_a_1', modelField)).toBe('rg_lora_a_0');
      expect(source(graph, 'rg_lora_a_0', modelField)).toBe('model_loader');
      for (const field of encoderFields) {
        expect(source(graph, 'rg_lora_a_1', field)).toBe('rg_lora_a_0');
        expect(source(graph, 'rg_pos_cond_a', field)).toBe('rg_lora_a_1');
        // Z-Image runs without CFG here, so only SDXL has a negative side.
        expect(source(graph, 'rg_neg_cond_a', field)).toBe(base === 'sdxl' ? 'rg_lora_a_1' : undefined);
        // The next region, the global prompt and the inverted Auto-Negative prompt start from the plain encoder.
        expect(source(graph, 'rg_lora_b_0', field)).toBe('model_loader');
        expect(source(graph, 'rg_pos_cond_b', field)).toBe('rg_lora_b_0');
        expect(source(graph, 'pos_cond', field)).toBe('model_loader');
      }
      if (base === 'sdxl') {
        expect(source(graph, 'rg_pos_cond_inverted_b', 'clip')).toBe('model_loader');
      }
    }
  );

  it('sends the border to Z-Image only, with the defaults where the region stores none', () => {
    const regions = [region('a', { loras: [lora('one', 'z-image')] })];
    expect(compileWith('z-image', regions).nodes.rg_lora_a_0).toMatchObject({ separation: 1, transition: 0.1 });
    expect(
      compileWith('z-image', [{ ...regions[0]!, loraBorder: { separation: 0.4, transition: 0 } }]).nodes.rg_lora_a_0
    ).toMatchObject({ separation: 0.4, transition: 0 });
    expect(compileWith('flux', [region('a', { loras: [lora('one', 'flux')] })]).nodes.rg_lora_a_0).not.toHaveProperty(
      'transition'
    );
  });

  it('keeps a globally applied LoRA off the region encoders', () => {
    const global = lora('one', 'sdxl');
    const graph = compileWith('sdxl', [region('a', { loras: [global, lora('two', 'sdxl')] })], {
      settings: { loras: [{ isEnabled: true, model: { ...global.model, base: 'sdxl', type: 'lora' }, weight: 1 }] },
    });
    const [globalLoader] = nodesOfType(graph, 'sdxl_lora_collection_loader');

    expect(source(graph, 'denoise_latents', 'unet')).toBe('rg_lora_a_1');
    expect(source(graph, 'rg_lora_a_0', 'unet')).toBe(globalLoader!.id);
    expect(source(graph, 'rg_lora_a_0', 'clip')).toBeUndefined();
    expect(source(graph, 'rg_lora_a_1', 'clip')).toBe(globalLoader!.id);
    expect(source(graph, 'rg_pos_cond_a', 'clip2')).toBe('rg_lora_a_1');
  });

  it('borrows the edge-fed main prompt for a region without one, but not for its Auto-Negative', () => {
    const graph = compileWith('sdxl', [
      region('a', { autoNegative: true, loras: [lora('one', 'sdxl')], positivePrompt: null }),
    ]);

    for (const field of ['prompt', 'style']) {
      expect(source(graph, 'pos_cond', field)).toBeDefined();
      expect(source(graph, 'rg_pos_cond_a', field)).toBe(source(graph, 'pos_cond', field));
    }
    expect(source(graph, 'rg_pos_cond_a', 'mask')).toBe('rg_mask_to_tensor_a');
    expect(graph.nodes.rg_pos_cond_inverted_a).toBeUndefined();
    expect(graph.nodes.rg_invert_mask_a).toBeUndefined();
  });

  it('ignores the LoRAs where the model has no regional loader', () => {
    expect(getRegionalLoraLoader('flux2', 'dev')).toBeNull();
    const graph = compileWith('sd-1', [region('a', { loras: [lora('one', 'sd-1')], positivePrompt: null })]);
    expect(graph.nodes.rg_lora_a_0).toBeUndefined();
    expect(graph.nodes.rg_pos_cond_a).toBeUndefined();
  });

  it('records the region LoRAs apart from the global ones', () => {
    const graph = compileWith('flux', [region('a', { loras: [lora('one', 'flux')] })]);
    const metadata = nodesOfType(graph, 'core_metadata')[0]!;
    expect(metadata.regions).toMatchObject([{ loras: [lora('one', 'flux')] }]);
    expect(metadata.loras ?? []).toEqual([]);
  });

  const reference = (config: Record<string, unknown>) =>
    [
      {
        config: { image: { original: { image: { height: 64, image_name: 'r.png', width: 64 } } }, ...config },
        id: 'r',
        isEnabled: true,
      },
    ] as unknown as GenerateReferenceImage[];

  const controlLora = {
    beginEndStepPct: [0, 1],
    controlMode: null,
    id: 'c',
    imageName: 'c.png',
    kind: 'control_lora',
    model: { base: 'krea-2', key: 'cl', name: 'cl', type: 'control_lora' },
    weight: 1,
  } as unknown as ControlLayerGraphInput;

  it.each([
    ['sdxl', { settings: { hiDiffusionEnabled: true } }, /HiDiffusion/],
    [
      'flux',
      { settings: { referenceImages: reference({ model: null, type: 'flux_kontext_reference_image' }) } },
      /Kontext/,
    ],
    ['flux2', { settings: { referenceImages: reference({ type: 'flux2_reference_image' }) } }, /FLUX\.2 reference/],
    [
      'krea-2',
      { settings: { referenceImages: reference({ styleStrength: 1, type: 'krea2_reference_image' }) } },
      /style reference/,
    ],
    ['krea-2', { controlLayers: [controlLora] }, /Control LoRA/],
  ] as [(typeof SUPPORTED)[number], Parameters<typeof compileWith>[2], RegExp][])(
    '%s names a combination the backend refuses, only when a region applies a LoRA',
    (base, extra, named) => {
      const withLora = [region('a', { loras: [lora('one', base)] })];
      expect(() => compileWith(base, withLora, extra)).toThrow(named);
    }
  );

  const offFrame = { maskBounds: { height: 0, width: 0, x: 0, y: 0 } };
  const inFrame = [region('a', { loras: [lora('one', 'sdxl')] })];

  it.each([
    ['sdxl beside HiDiffusion, no concept', 'sdxl', [region('a')], { settings: { hiDiffusionEnabled: true } }],
    [
      'sdxl beside HiDiffusion, concepts off the frame only',
      'sdxl',
      [region('a', { ...offFrame, loras: [lora('one', 'sdxl')] })],
      { settings: { hiDiffusionEnabled: true } },
    ],
    [
      'krea-2 beside a Control LoRA of weight 0',
      'krea-2',
      [region('a', { loras: [lora('one', 'krea-2')] })],
      { controlLayers: [{ ...controlLora, weight: 0 }] },
    ],
    [
      'krea-2 beside a style reference of strength 0',
      'krea-2',
      [region('a', { loras: [lora('one', 'krea-2')] })],
      { settings: { referenceImages: reference({ styleStrength: 0, type: 'krea2_reference_image' }) } },
    ],
  ] as [string, (typeof SUPPORTED)[number], RegionalGuidanceInput[], Parameters<typeof compileWith>[2]][])(
    'allows %s',
    (_, base, regions, extra) => {
      expect(() => compileWith(base, regions, extra)).not.toThrow();
    }
  );

  it('leaves out a region that only had concepts and misses the frame', () => {
    const offFrameRegion = region('b', {
      ...offFrame,
      loraBorder: { separation: 0.5, transition: 0.2 },
      loras: [lora('two', 'sdxl')],
      positivePrompt: null,
    });

    // The graph's and the metadata node's ids are random per compile.
    const comparable = (regions: RegionalGuidanceInput[]) =>
      JSON.stringify(compileWith('sdxl', regions)).replaceAll(/(core_metadata|sdxl_graph)_\w+/g, '$1');

    expect(comparable([...inFrame, offFrameRegion])).toBe(comparable(inFrame));
  });

  it('keeps the prompt of a region off the frame, without its concepts', () => {
    const graph = compileWith('sdxl', [region('a', { ...offFrame, loras: [lora('one', 'sdxl')] })]);

    expect(graph.nodes.rg_lora_a_0).toBeUndefined();
    expect(graph.nodes.rg_pos_cond_a).toMatchObject({ prompt: 'a prompt' });
  });
});
