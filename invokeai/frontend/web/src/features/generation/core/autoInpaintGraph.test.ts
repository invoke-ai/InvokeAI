import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { BackendGraphContract, GenerationProjectSettings } from './contracts';
import type { AutoInpaintRule, GenerateSettings } from './types';

import { supportsAutoInpaint } from './autoInpaint';
import { compileGenerateGraph } from './graph';
import { autoInpaintRules, generateGraphCases, satisfiedSettingsFor } from './graphCoverage.testing';

seedArchitectureCapabilities();

// Some node ids are drawn from the clock and the random source; two compiles compare only with both held still.
beforeEach(() => {
  vi.spyOn(Date, 'now').mockReturnValue(0);
  vi.spyOn(Math, 'random').mockReturnValue(0.5);
});
afterEach(() => {
  vi.restoreAllMocks();
});

const PROJECT: GenerationProjectSettings = { useCpuNoise: true, useNsfwChecker: false, useWatermark: false };
const [classRule, textRule] = autoInpaintRules() as [AutoInpaintRule, AutoInpaintRule];
const supportedCases = generateGraphCases.filter(({ base, shape }) =>
  supportsAutoInpaint(satisfiedSettingsFor(base, shape).model)
);

const compile = (
  overrides: Partial<GenerateSettings>,
  project: Partial<GenerationProjectSettings> = {},
  { base, shape } = supportedCases[0]!
): BackendGraphContract => {
  const { model, settings } = satisfiedSettingsFor(base, shape);

  return compileGenerateGraph({ ...settings, ...overrides }, model, 'gallery', { ...PROJECT, ...project }).backendGraph;
};

const enabled = (rules: AutoInpaintRule[], saveOriginal = false): Partial<GenerateSettings> => ({
  autoInpaintEnabled: true,
  autoInpaintRules: rules,
  autoInpaintSaveOriginal: saveOriginal,
});

const sourceOf = (graph: BackendGraphContract, nodeId: string, field: string) => {
  const edge = graph.edges.find((e) => e.destination.node_id === nodeId && e.destination.field === field);

  return edge && { field: edge.source.field, node: graph.nodes[edge.source.node_id]! };
};

const ancestorsOf = (graph: BackendGraphContract, nodeId: string, seen = new Set<string>()): Set<string> => {
  for (const edge of graph.edges) {
    if (edge.destination.node_id === nodeId && !seen.has(edge.source.node_id)) {
      seen.add(edge.source.node_id);
      ancestorsOf(graph, edge.source.node_id, seen);
    }
  }

  return seen;
};

const nodesOfType = (graph: BackendGraphContract, type: string) =>
  Object.values(graph.nodes).filter((node) => node.type === type);

describe('auto inpaint graph', () => {
  it.each(generateGraphCases)('leaves $label untouched while it is off', ({ base, shape }) => {
    const testCase = { base, label: '', shape };

    const off = compile({ autoInpaintEnabled: false, autoInpaintRules: [classRule] }, {}, testCase);
    const without = compile({}, {}, testCase);

    expect(JSON.stringify(off)).toBe(JSON.stringify(without));
  });

  it.each(supportedCases)('redraws $label with the main loaders and its own noise, seed and decode', (testCase) => {
    const main = compile({}, {}, testCase);
    const graph = compile(enabled([classRule]), {}, testCase);
    const added = Object.values(graph.nodes).filter((node) => !main.nodes[node.id]);
    const denoise = added.find((node) => sourceOf(graph, node.id, 'denoise_mask'))!;
    const painted = graph.nodes[sourceOf(graph, 'auto_inpaint_1_paste', 'painted')!.node.id]!;

    expect(added.filter((node) => /loader|vae_source/.test(node.type))).toEqual([]);
    expect(added.map((node) => node.id)).toEqual(expect.arrayContaining([denoise.id, painted.id]));
    expect([...ancestorsOf(graph, denoise.id)]).toContain('auto_inpaint_1_seed');
    // None of the redraw's inputs is the main generation's noise, seed or sampling.
    const sampling = Object.values(main.nodes)
      .filter((node) => /denoise|noise$|^integer$/.test(node.type))
      .map((node) => node.id);

    for (const edge of graph.edges.filter((e) => e.destination.node_id === denoise.id)) {
      expect(sampling).not.toContain(edge.source.node_id);
    }
  });

  it('encodes a fixed prompt once, outside the loop, and reuses the main prompt', () => {
    const own = compile(enabled([classRule]));
    const main = compile(enabled([textRule]));

    expect(nodesOfType(own, 'string').map((node) => node.value)).toContain('an old face');
    expect([...ancestorsOf(own, 'auto_inpaint_1_prompt')]).toEqual([]);
    expect(nodesOfType(main, 'string')).toHaveLength(nodesOfType(compile({}), 'string').length);
  });

  const caseOf = (base: string) => supportedCases.find((candidate) => candidate.base === base)!;

  it('encodes Qwen-Image redraws with the chosen quantization, sharing the main and negative prompts', () => {
    const settings = { cfgScale: 4, qwenImageEncoderQuantization: 'nf4' as const };
    const graph = compile({ ...settings, ...enabled([textRule, classRule]) }, {}, caseOf('qwen-image'));
    const encoders = nodesOfType(graph, 'qwen_image_text_encoder');

    // Main, negative and the second rule's own prompt; the first rule redraws with the main one.
    expect(encoders.map((node) => node.quantization)).toEqual(['nf4', 'nf4', 'nf4']);
  });

  it.each([
    ['qwen-image', { qwenImageShift: 3 }, 'shift', 3],
    ['z-image', { zImageShift: 2.5 }, 'shift', 2.5],
    ['moss-image', { mossImageUncondSkipLayers: [10, 22] }, 'uncond_skip_layers', [10, 22]],
  ])('redraws %s on the same schedule settings as the main image', (base, setting, field, expected) => {
    const graph = compile({ ...setting, ...enabled([classRule]) }, {}, caseOf(base));

    expect(graph.nodes.auto_inpaint_1_denoise_latents![field]).toEqual(expected);
  });

  it('redraws MOSS-Image with the main prompt through the main encoding of the compiled layout', () => {
    const graph = compile(enabled([textRule]), {}, caseOf('moss-image'));

    expect(nodesOfType(graph, 'moss_image_text_encoder')).toHaveLength(
      nodesOfType(compile({}, {}, caseOf('moss-image')), 'moss_image_text_encoder').length
    );
  });

  it('prompts each hit with its own class when a rule looks for several', () => {
    const graph = compile(enabled([{ ...classRule, prompt: '' }]));

    expect(
      graph.edges.filter((edge) => edge.source.node_id === 'auto_inpaint_1_crop' && edge.source.field === 'label')
    ).not.toHaveLength(0);
    expect(nodesOfType(graph, 'detect_objects')[0]).toMatchObject({ labels: 'face, hand' });
  });

  it('runs rules in order, each on the result of the one before, with seeds of their own', () => {
    const graph = compile(enabled([classRule, textRule]));

    expect(sourceOf(graph, 'auto_inpaint_2_detect', 'image')!.node.id).toBe('auto_inpaint_1_state_end');
    expect(sourceOf(graph, 'canvas_output', 'image')!.node.id).toBe('auto_inpaint_2_state_end');
    // Hits count on from 1, so none has the main image's seed and no two rules share one.
    expect([graph.nodes.auto_inpaint_1_rule_seed!.b, graph.nodes.auto_inpaint_2_rule_seed!.b]).toEqual([1, 33]);
    // Outlines come from the segmentation model only where the detector gives boxes.
    expect(graph.nodes.auto_inpaint_1_segment).toBeDefined();
    expect(graph.nodes.auto_inpaint_2_segment).toBeUndefined();
  });

  it('filters the original and the finished image, and detects on the unfiltered decode', () => {
    const graph = compile(enabled([classRule]), { useNsfwChecker: true, useWatermark: true });
    const image = sourceOf(graph, 'auto_inpaint_1_detect', 'image')!.node;

    expect(image.id).toBe('auto_inpaint_unfiltered');
    expect(image.is_intermediate).toBe(true);
    expect([...ancestorsOf(graph, 'auto_inpaint_original')]).toContain('auto_inpaint_original_img_nsfw');
    expect(graph.nodes.auto_inpaint_original!.type).toBe('img_watermark');
    expect(graph.nodes.canvas_output!.type).toBe('img_watermark');
    expect([...ancestorsOf(graph, 'canvas_output')]).toContain('auto_inpaint_1_state_end');
  });

  it.each([false, true])('records the finished image with the original it waits for (kept: %s)', (saveOriginal) => {
    const graph = compile(enabled([classRule, textRule], saveOriginal));
    const record = sourceOf(graph, 'canvas_output', 'metadata')!.node;

    expect(graph.nodes.auto_inpaint_original!.is_intermediate).toBe(!saveOriginal);
    expect(sourceOf(graph, record.id, 'auto_inpaint_original_image')!.node.id).toBe('auto_inpaint_original');
    expect(record.auto_inpaint).toEqual([
      {
        detector: expect.objectContaining({ key: 'faces', type: 'object_detector' }),
        labels: ['face', 'hand'],
        max_objects: 3,
        outline: true,
        prompt: 'an old face',
        score_threshold: 0.55,
        strength: 0.3,
        use_main_prompt: false,
      },
      expect.objectContaining({ prompt: '', text: 'button', use_main_prompt: true }),
    ]);
    expect(sourceOf(graph, 'auto_inpaint_original', 'metadata')!.node).not.toHaveProperty('auto_inpaint');
  });
});
