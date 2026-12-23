import type { BackendGraphContract } from '@features/generation/core/contracts';
import type { ModelShape } from '@features/generation/core/graphCoverage.testing';
import type { ImageWithDims } from '@features/generation/core/types';

import { getGenerationDimensions } from '@features/generation/core/baseGenerationPolicies';
import { satisfiedSettingsFor } from '@features/generation/core/graphCoverage.testing';
import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { describe, expect, it } from 'vitest';

import type { EditBox } from './editBoxes';

import { compileEditGraph, fitToOptimalArea } from './compileEditGraph';
import { getQwenEditReferenceSize } from './qwenImageEditReferences';

seedArchitectureCapabilities();

const DEV: ModelShape = { label: 'dev', overrides: { format: 'diffusers', variant: 'dev' } };
const KLEIN: ModelShape = { label: 'klein', overrides: { format: 'gguf_quantized', variant: 'klein_9b' } };
const PROJECT = { useCpuNoise: true, useNsfwChecker: false, useWatermark: false };

const reference = (name: string): ImageWithDims => ({ height: 640, image_name: name, width: 480 });

const compile = (
  shape: ModelShape,
  referenceImages: ImageWithDims[] = [],
  projectSettings = PROJECT
): BackendGraphContract => {
  const { model, settings } = satisfiedSettingsFor('flux2', shape);

  return compileEditGraph({
    model,
    projectSettings,
    referenceImages,
    settings,
    size: { height: 768, width: 1024 },
    source: { height: 512, image_name: 'source.png', width: 512 },
  }).backendGraph;
};

/** The image names the denoise receives, first conditioning first, read back along the collector chain. */
const conditionedImages = (graph: BackendGraphContract): string[] => {
  const nodeFor = (id: string) => graph.nodes[id]!;
  const edgeInto = (nodeId: string, field: string) =>
    graph.edges.find((edge) => edge.destination.node_id === nodeId && edge.destination.field === field);
  const names: string[] = [];
  let collect = edgeInto('denoise_latents', 'kontext_conditioning')?.source.node_id;

  while (collect) {
    const item = edgeInto(collect, 'item')!;
    names.unshift((nodeFor(item.source.node_id).image as { image_name: string }).image_name);
    collect = edgeInto(collect, 'collection')?.source.node_id;
  }

  return names;
};

const coreMetadata = (graph: BackendGraphContract) =>
  Object.values(graph.nodes).find((node) => node.type === 'core_metadata')!;

describe('compileEditGraph', () => {
  it('gives the model the source first, then the references in order', () => {
    const graph = compile(DEV, [reference('b.png'), reference('a.png')]);

    expect(conditionedImages(graph)).toEqual(['source.png', 'b.png', 'a.png']);
  });

  it('edits with the source alone', () => {
    expect(conditionedImages(compile(DEV))).toEqual(['source.png']);
  });

  it('takes the source and four references and refuses a sixth image', () => {
    const four = ['1', '2', '3', '4'].map((name) => reference(`${name}.png`));

    expect(conditionedImages(compile(DEV, four))).toHaveLength(5);
    expect(() => compile(DEV, [...four, reference('5.png')])).toThrow(/at most 5 reference images/);
  });

  it('starts from noise: no source latent is encoded', () => {
    const types = Object.values(compile(DEV, [reference('a.png')]).nodes).map((node) => node.type);

    expect(types).not.toContain('flux2_vae_encode');
    expect(types).toContain('flux2_vae_decode');
  });

  it('records the edit mode, the source and the references the way Generate records references', () => {
    const metadata = coreMetadata(compile(DEV, [reference('a.png')]));

    expect(metadata.generation_mode).toBe('flux2_edit');
    expect(metadata.edit_source_image_name).toBe('source.png');
    expect(metadata.width).toBe(1024);
    expect(metadata.height).toBe(768);
    expect(metadata.ref_images).toMatchObject([
      {
        config: { image: { original: { image: { height: 512, image_name: 'source.png', width: 512 } } } },
        isEnabled: true,
      },
      {
        config: {
          image: { original: { image: { height: 640, image_name: 'a.png', width: 480 } } },
          type: 'flux2_reference_image',
        },
        isEnabled: true,
      },
    ]);
  });

  it('saves the result as a gallery image, also behind the output filters', () => {
    const plain = compile(DEV);
    const filtered = compile(DEV, [], { ...PROJECT, useNsfwChecker: true, useWatermark: true });

    expect(plain.nodes.canvas_output).toMatchObject({ is_intermediate: false, type: 'flux2_vae_decode' });
    expect(filtered.nodes.canvas_output).toMatchObject({ is_intermediate: false, type: 'img_watermark' });
    expect(Object.values(filtered.nodes).filter((node) => node.type === 'flux2_vae_decode')).toMatchObject([
      { is_intermediate: true },
    ]);
  });

  it('runs a Klein model by the Generate rules: no negative conditioning, guidance 1 on the denoise', () => {
    const graph = compile(KLEIN, [reference('a.png')]);

    expect(conditionedImages(graph)).toEqual(['source.png', 'a.png']);
    expect(graph.nodes.denoise_latents).toMatchObject({ cfg_scale: 1, type: 'flux2_denoise' });
    expect(Object.values(graph.nodes).some((node) => node.type === 'flux2_klein_text_encoder')).toBe(true);
    expect(coreMetadata(graph).generation_mode).toBe('flux2_edit');
  });

  it('refuses what Generate would refuse: a size off the grid, a missing component', () => {
    const { model, settings } = satisfiedSettingsFor('flux2', DEV);
    const run = (change: object) =>
      compileEditGraph({
        model,
        projectSettings: PROJECT,
        referenceImages: [],
        settings: { ...settings, ...change },
        size: { height: 1024, width: 1000 },
        source: { height: 512, image_name: 'source.png', width: 512 },
      });

    expect(() => run({})).toThrow(/multiple of 16/);
    expect(() => run({ mistralEncoderModel: null, componentSourceModel: null, vae: null })).toThrow();
  });

  it('ignores Generate-only settings of a wider object: PiD does not constrain the edit size', () => {
    const { model, settings } = satisfiedSettingsFor('flux2', DEV);
    const wider = { ...settings, pidMode: 'native' as const, pidSteps: 0 };
    const graph = compileEditGraph({
      model,
      projectSettings: PROJECT,
      referenceImages: [],
      settings: wider,
      size: { height: 880, width: 1184 },
      source: { height: 512, image_name: 'source.png', width: 512 },
    }).backendGraph;

    expect(graph.nodes.denoise_latents).toMatchObject({ height: 880, width: 1184 });
    expect(Object.values(graph.nodes).some((node) => node.type.includes('pid'))).toBe(false);
  });

  it('rejects a base that cannot edit from instructions', () => {
    const { settings } = satisfiedSettingsFor('flux2', DEV);
    const { model: sdxl } = satisfiedSettingsFor('sdxl', { label: 'sdxl', overrides: { format: 'diffusers' } });

    expect(() =>
      compileEditGraph({
        model: sdxl,
        projectSettings: PROJECT,
        referenceImages: [],
        settings,
        size: { height: 1024, width: 1024 },
        source: { height: 512, image_name: 'source.png', width: 512 },
      })
    ).toThrow(/cannot edit images from instructions/);
  });
});

const QWEN21_GGUF: ModelShape = { ggufEncoder: true, label: 'gguf', overrides: { format: 'gguf_quantized' } };
const DIFFUSERS: ModelShape = { label: 'diffusers', overrides: { format: 'diffusers' } };
type GraphNode = BackendGraphContract['nodes'][string];

const compileBase = (
  base: 'flux3' | 'minimax-h3-image' | 'qwen-image-2-1',
  shape: ModelShape,
  referenceImages: ImageWithDims[] = [],
  patch: Record<string, unknown> = {}
) => {
  const { model, settings } = satisfiedSettingsFor(base, shape);

  return compileEditGraph({
    model,
    projectSettings: PROJECT,
    referenceImages,
    settings: { ...settings, ...patch },
    size: { height: 1024, width: 1024 },
    source: { height: 512, image_name: 'source.png', width: 512 },
  }).backendGraph;
};

const edgeInto = (graph: BackendGraphContract, nodeId: string, field: string) =>
  graph.edges.find((edge) => edge.destination.node_id === nodeId && edge.destination.field === field);

/** The item sources of a collect chain, first item first. */
const chainItems = (graph: BackendGraphContract, collectId: string | undefined): GraphNode[] => {
  const items: GraphNode[] = [];
  let collect = collectId;

  while (collect) {
    items.unshift(graph.nodes[edgeInto(graph, collect, 'item')!.source.node_id]!);
    collect = edgeInto(graph, collect, 'collection')?.source.node_id;
  }

  return items;
};

const refMetadata = (graph: BackendGraphContract) =>
  (
    coreMetadata(graph).ref_images as {
      config: { image: { original: { image: { image_name: string } } }; type: string };
    }[]
  ).map((ref) => ({ name: ref.config.image.original.image.image_name, type: ref.config.type }));

describe('compileEditGraph for Qwen-Image 2.1', () => {
  const refs = [reference('b.png'), reference('a.png')];

  it('shows the encoder every image and gives the denoise their latents, the source first', () => {
    const graph = compileBase('qwen-image-2-1', DIFFUSERS, refs);
    const shown = chainItems(graph, edgeInto(graph, 'pos_cond', 'reference_images')?.source.node_id);
    const latents = chainItems(graph, edgeInto(graph, 'denoise_latents', 'reference_latents')?.source.node_id);

    expect(shown.map((node) => (node.image as { image_name: string }).image_name)).toEqual([
      'source.png',
      'b.png',
      'a.png',
    ]);
    expect(latents).toHaveLength(3);
    expect(graph.nodes.denoise_latents).toMatchObject({ height: 1024, type: 'qwen_image_2_1_denoise', width: 1024 });
  });

  it('records the mode on the denoise record the decode node carries, and the references as Generate does', () => {
    const graph = compileBase('qwen-image-2-1', DIFFUSERS, refs);

    expect(coreMetadata(graph)).toMatchObject({
      edit_source_image_name: 'source.png',
      generation_mode: 'qwen_image_2_1_edit',
    });
    expect(edgeInto(graph, 'denoise_latents', 'metadata')?.source.node_id).toBe(coreMetadata(graph).id);
    expect(edgeInto(graph, 'canvas_output', 'metadata')?.source.node_id).toBe('denoise_latents');
    expect(graph.nodes.canvas_output).toMatchObject({ is_intermediate: false, type: 'qwen_image_2_1_l2i' });
    expect(refMetadata(graph)).toEqual([
      { name: 'source.png', type: 'qwen_image_2_1_reference_image' },
      { name: 'b.png', type: 'qwen_image_2_1_reference_image' },
      { name: 'a.png', type: 'qwen_image_2_1_reference_image' },
    ]);
  });

  it('takes the source and three references and refuses a fifth image', () => {
    const three = ['1', '2', '3'].map((name) => reference(`${name}.png`));

    expect(() => compileBase('qwen-image-2-1', DIFFUSERS, three)).not.toThrow();
    expect(() => compileBase('qwen-image-2-1', DIFFUSERS, [...three, reference('4.png')])).toThrow(
      /at most 4 reference images/
    );
  });

  it("needs the GGUF encoder's vision tower, and loads it when chosen", () => {
    const withTower = compileBase('qwen-image-2-1', QWEN21_GGUF);

    expect(withTower.nodes.model_loader?.qwen3_vl_vision_tower_model).toBeTruthy();
    expect(coreMetadata(withTower).qwen3_vl_vision_tower).toBeTruthy();
    expect(() => compileBase('qwen-image-2-1', QWEN21_GGUF, [], { qwen3VLVisionTowerModel: null })).toThrow(
      /Vision Tower/
    );
  });

  it('refuses a size off the 32 grid', () => {
    const { model, settings } = satisfiedSettingsFor('qwen-image-2-1', DIFFUSERS);

    expect(() =>
      compileEditGraph({
        model,
        projectSettings: PROJECT,
        referenceImages: [],
        settings,
        size: { height: 1024, width: 1040 },
        source: { height: 512, image_name: 'source.png', width: 512 },
      })
    ).toThrow(/multiple of 32/);
  });
});

describe('compileEditGraph for MiniMax-H3-Image', () => {
  const SINGLE_FILE: ModelShape = { label: 'single-file', overrides: { format: 'checkpoint' } };
  const refs = [reference('b.png'), reference('a.png')];
  const refImages = (graph: BackendGraphContract) =>
    (graph.nodes.pos_cond?.reference_images as { image_name: string }[] | undefined)?.map((ref) => ref.image_name);

  it('shows the encoder the source first, then the references, and gives the denoise the VAE that encodes them', () => {
    const graph = compileBase('minimax-h3-image', DIFFUSERS, refs);

    expect(refImages(graph)).toEqual(['source.png', 'b.png', 'a.png']);
    expect(edgeInto(graph, 'denoise_latents', 'vae')?.source.node_id).toBe('model_loader');
    // The 1024 x 1024 result is below the model's minimum area, so the denoise runs on 2048 x 2048.
    expect(graph.nodes.denoise_latents).toMatchObject({ height: 2048, type: 'minimax_h3_image_denoise', width: 2048 });
  });

  it('records the mode, six steps and no CFG or scheduler on the denoise record the decode carries', () => {
    const graph = compileBase('minimax-h3-image', DIFFUSERS, refs);

    expect(coreMetadata(graph)).toMatchObject({
      edit_source_image_name: 'source.png',
      generation_mode: 'minimax_h3_image_edit',
      steps: 6,
    });
    expect(coreMetadata(graph).cfg_scale).toBeUndefined();
    expect(coreMetadata(graph).scheduler).toBeUndefined();
    expect(edgeInto(graph, 'denoise_latents', 'metadata')?.source.node_id).toBe(coreMetadata(graph).id);
    expect(edgeInto(graph, 'canvas_output', 'metadata')?.source.node_id).toBe('denoise_latents');
    expect(edgeInto(graph, 'canvas_output', 'image')?.source.node_id).toBe('minimax_h3_image_l2i');
    expect(graph.nodes.canvas_output).toMatchObject({ height: 1024, is_intermediate: false, type: 'img_resize' });
    expect(refMetadata(graph)).toEqual([
      { name: 'source.png', type: 'minimax_h3_image_reference_image' },
      { name: 'b.png', type: 'minimax_h3_image_reference_image' },
      { name: 'a.png', type: 'minimax_h3_image_reference_image' },
    ]);
  });

  it('takes the source and fifteen references and refuses a seventeenth image', () => {
    const fifteen = Array.from({ length: 15 }, (_, index) => reference(`${index}.png`));

    expect(refImages(compileBase('minimax-h3-image', DIFFUSERS, fifteen))).toHaveLength(16);
    expect(() => compileBase('minimax-h3-image', DIFFUSERS, [...fifteen, reference('x.png')])).toThrow(
      /at most 16 reference images/
    );
  });

  it('loads a single-file model with its component source, and refuses one without', () => {
    expect(compileBase('minimax-h3-image', SINGLE_FILE).nodes.model_loader?.component_source).toBeTruthy();
    expect(() => compileBase('minimax-h3-image', SINGLE_FILE, [], { componentSourceModel: null })).toThrow(
      /component source/
    );
  });
});

describe('compileEditGraph for FLUX.3', () => {
  const KLEIN: ModelShape = { label: 'klein', overrides: { format: 'diffusers', variant: 'flux3_klein' } };
  const BASE: ModelShape = { label: 'base', overrides: { format: 'diffusers', variant: 'flux3_klein_base' } };

  it('gives the denoise the source first, then the references in order, and marks the boxes as edit targets', () => {
    const graph = compileBase('flux3', KLEIN, [reference('b.png'), reference('a.png')]);

    expect(conditionedImages(graph)).toEqual(['source.png', 'b.png', 'a.png']);
    expect(graph.nodes.layout_prompt).toMatchObject({ edit_targets: true, type: 'flux3_layout_prompt' });
    expect(Object.values(graph.nodes).some((node) => node.type === 'flux3_prompt_upsampler')).toBe(false);
  });

  it('records the mode, the source and the references with the FLUX.2 reference type Generate uses', () => {
    const graph = compileBase('flux3', KLEIN, [reference('a.png')]);

    expect(coreMetadata(graph)).toMatchObject({
      edit_source_image_name: 'source.png',
      generation_mode: 'flux3_edit',
      scheduler: 'euler',
    });
    expect(refMetadata(graph)).toEqual([
      { name: 'source.png', type: 'flux2_reference_image' },
      { name: 'a.png', type: 'flux2_reference_image' },
    ]);
    expect(graph.nodes.canvas_output).toMatchObject({ is_intermediate: false, type: 'flux2_vae_decode' });
  });

  it('takes the source and nine references and refuses an eleventh image', () => {
    const nine = Array.from({ length: 9 }, (_, index) => reference(`${index}.png`));

    expect(() => compileBase('flux3', KLEIN, nine)).not.toThrow();
    expect(() => compileBase('flux3', KLEIN, [...nine, reference('9.png')])).toThrow(/at most 10 reference images/);
  });

  it('runs Klein without negative conditioning and Klein Base with CFG, as Generate does', () => {
    const klein = compileBase('flux3', KLEIN);
    const base = compileBase('flux3', BASE);

    expect(klein.nodes.denoise_latents).toMatchObject({ cfg_scale: 1, type: 'flux3_denoise' });
    expect(klein.nodes.neg_cond).toBeUndefined();
    expect(base.nodes.denoise_latents?.cfg_scale).toBeGreaterThan(1);
    expect(base.nodes.neg_cond).toMatchObject({ type: 'flux3_text_encoder' });
  });
});

describe('compileEditGraph for Qwen-Image-Edit', () => {
  const EDIT: ModelShape = { label: 'edit', overrides: { format: 'diffusers', variant: 'edit' } };
  const source: ImageWithDims = { height: 1080, image_name: 'source.png', width: 1920 };
  const refs: ImageWithDims[] = [
    { height: 600, image_name: 'b.png', width: 800 },
    { height: 512, image_name: 'a.png', width: 512 },
  ];
  const compileEdit = (referenceImages: ImageWithDims[] = refs, patch: Record<string, unknown> = {}) => {
    const { model, settings } = satisfiedSettingsFor('qwen-image', EDIT);

    return compileEditGraph({
      model,
      projectSettings: PROJECT,
      referenceImages,
      settings: { ...settings, ...patch },
      size: { height: 1024, width: 1024 },
      source,
    }).backendGraph;
  };
  const shown = (graph: BackendGraphContract, encoder: string) =>
    chainItems(graph, edgeInto(graph, encoder, 'reference_images')?.source.node_id).map(
      (node) => (node.image as { image_name: string }).image_name
    );

  it('sizes each reference as diffusers does: one megapixel at its own aspect on the 32 grid', () => {
    expect(getQwenEditReferenceSize({ height: 1080, width: 1920 })).toEqual({ height: 768, width: 1376 });
    expect(getQwenEditReferenceSize({ height: 600, width: 800 })).toEqual({ height: 896, width: 1184 });
    expect(getQwenEditReferenceSize({ height: 512, width: 512 })).toEqual({ height: 1024, width: 1024 });
    // A small image is brought up to the area as well: the pipeline resizes every reference to it.
    expect(getQwenEditReferenceSize({ height: 100, width: 100 })).toEqual({ height: 1024, width: 1024 });
  });

  it('encodes every image at its own size and chains the latents into the denoise, the source first', () => {
    const graph = compileEdit();
    const latents = chainItems(graph, edgeInto(graph, 'denoise_latents', 'reference_latents')?.source.node_id);

    expect(latents.map((node) => node.type)).toEqual(['qwen_image_i2l', 'qwen_image_i2l', 'qwen_image_i2l']);
    expect(latents.map(({ height, width }) => ({ height, width }))).toEqual([
      { height: 768, width: 1376 },
      { height: 896, width: 1184 },
      { height: 1024, width: 1024 },
    ]);
    expect(latents.every((node) => node.reference === undefined)).toBe(true);

    // The latent of image N comes from image N.
    const encodedNames = latents.map((i2l) => {
      const imageNode = graph.nodes[edgeInto(graph, i2l.id, 'image')!.source.node_id]!;

      return (imageNode.image as { image_name: string }).image_name;
    });

    expect(encodedNames).toEqual(['source.png', 'b.png', 'a.png']);
  });

  it('chains collect nodes: none takes more than one item, so the order is defined', () => {
    const graph = compileEdit();
    const collects = Object.values(graph.nodes).filter((node) => node.type === 'collect');

    expect(collects).toHaveLength(6);
    for (const collect of collects) {
      const items = graph.edges.filter(
        (edge) => edge.destination.node_id === collect.id && edge.destination.field === 'item'
      );

      expect(items).toHaveLength(1);
    }
  });

  it('shows both encoders the same images in the same order with the Edit Plus template', () => {
    const graph = compileEdit();

    expect(shown(graph, 'pos_cond')).toEqual(['source.png', 'b.png', 'a.png']);
    expect(shown(graph, 'neg_cond')).toEqual(['source.png', 'b.png', 'a.png']);
    expect(graph.nodes.pos_cond).toMatchObject({ reference_template: 'edit_plus', type: 'qwen_image_text_encoder' });
    expect(graph.nodes.neg_cond).toMatchObject({ reference_template: 'edit_plus', type: 'qwen_image_text_encoder' });
  });

  it('negates with a single space, sent through the negative prompt node so the record keeps it, and only with CFG above 1', () => {
    const { model, settings } = satisfiedSettingsFor('qwen-image', EDIT);
    const compiled = compileEditGraph({
      model,
      projectSettings: PROJECT,
      referenceImages: refs,
      settings,
      size: { height: 1024, width: 1024 },
      source,
    });
    const graph = compiled.backendGraph;

    expect(compiled.negativePrompt).toBe(' ');
    expect(compiled.negativePromptNodeId).toBe('negative_prompt');
    expect(edgeInto(graph, 'neg_cond', 'prompt')?.source.node_id).toBe('negative_prompt');
    expect(edgeInto(graph, coreMetadata(graph).id, 'negative_prompt')?.source.node_id).toBe('negative_prompt');
    expect(edgeInto(graph, 'pos_cond', 'prompt')?.source.node_id).toBe('positive_prompt');

    const noCfg = compileEdit(refs, { cfgScale: 1 });

    expect(noCfg.nodes.neg_cond).toBeUndefined();
    expect(shown(noCfg, 'pos_cond')).toEqual(['source.png', 'b.png', 'a.png']);
  });

  it('runs the denoise at the given size and records the edit mode with the references as Generate does', () => {
    const graph = compileEdit();

    expect(graph.nodes.denoise_latents).toMatchObject({
      cfg_scale: 4,
      height: 1024,
      type: 'qwen_image_denoise',
      width: 1024,
    });
    expect(coreMetadata(graph)).toMatchObject({
      edit_source_image_name: 'source.png',
      generation_mode: 'qwen_image_edit',
      qwen_image_shift: 'auto',
    });
    expect(graph.nodes.canvas_output).toMatchObject({ is_intermediate: false, type: 'qwen_image_l2i' });
    expect(refMetadata(graph)).toEqual([
      { name: 'source.png', type: 'qwen_image_reference_image' },
      { name: 'b.png', type: 'qwen_image_reference_image' },
      { name: 'a.png', type: 'qwen_image_reference_image' },
    ]);
  });

  it('sends the shift and the encoder quantization the user chose, to the denoise and to both encoders', () => {
    const graph = compileEdit(refs, { qwenImageEncoderQuantization: 'nf4', qwenImageShift: 3 });

    expect(graph.nodes.denoise_latents).toMatchObject({ shift: 3 });
    expect(graph.nodes.pos_cond).toMatchObject({ quantization: 'nf4' });
    expect(graph.nodes.neg_cond).toMatchObject({ quantization: 'nf4' });
    expect(coreMetadata(graph)).toMatchObject({ qwen_image_quantization: 'nf4', qwen_image_shift: 3 });
    expect(compileEdit().nodes.denoise_latents).not.toHaveProperty('shift');
  });

  it('takes the source and four references and refuses a sixth image', () => {
    const four = ['1', '2', '3', '4'].map((name) => reference(`${name}.png`));

    expect(() => compileEdit(four)).not.toThrow();
    expect(() => compileEdit([...four, reference('5.png')])).toThrow(/at most 5 reference images/);
  });

  it('is not offered for the other variants of the base', () => {
    const { model, settings } = satisfiedSettingsFor('qwen-image', DIFFUSERS);

    expect(() =>
      compileEditGraph({
        model,
        projectSettings: PROJECT,
        referenceImages: [],
        settings,
        size: { height: 1024, width: 1024 },
        source,
      })
    ).toThrow(/cannot edit images from instructions/);
  });
});

describe('compileEditGraph with a painted area', () => {
  const SOURCE: ImageWithDims = { height: 512, image_name: 'source.png', width: 512 };
  const MASK: ImageWithDims = { height: 512, image_name: 'mask.png', width: 512 };
  const FAMILIES = [
    { base: 'flux2', encode: 'flux2_vae_encode', shape: DEV },
    {
      base: 'flux3',
      encode: 'flux2_vae_encode',
      shape: { label: 'klein', overrides: { format: 'diffusers', variant: 'flux3_klein' } },
    },
    {
      base: 'qwen-image',
      encode: 'qwen_image_i2l',
      shape: { label: 'edit', overrides: { format: 'diffusers', variant: 'edit' } },
    },
    { base: 'qwen-image-2-1', encode: 'qwen_image_2_1_i2l', shape: DIFFUSERS },
  ] as const;
  const compileMasked = (
    family: (typeof FAMILIES)[number],
    size = { height: 1024, width: 1024 },
    mask: ImageWithDims = MASK
  ) => {
    const { model, settings } = satisfiedSettingsFor(family.base, family.shape);

    return compileEditGraph({
      mask,
      model,
      projectSettings: PROJECT,
      referenceImages: [],
      settings,
      size,
      source: SOURCE,
    }).backendGraph;
  };
  const from = (graph: BackendGraphContract, nodeId: string, field: string) => edgeInto(graph, nodeId, field)?.source;

  it.each(FAMILIES)(
    '$base: pins the source outside the area and pastes the result back over it, all at the result size',
    (family) => {
      const graph = compileMasked(family);
      const denoiseId = graph.edges.find((edge) => edge.destination.field === 'denoise_mask')!.destination.node_id;
      const encode = graph.nodes[from(graph, denoiseId, 'latents')!.node_id]!;

      // The source and the mask reach the model at the result's size, not their own.
      expect(graph.nodes.edit_resize_source).toMatchObject({
        height: 1024,
        image: { image_name: 'source.png' },
        width: 1024,
      });
      expect(graph.nodes.edit_resize_mask).toMatchObject({
        height: 1024,
        image: { image_name: 'mask.png' },
        width: 1024,
      });
      expect(encode.type).toBe(family.encode);
      expect(from(graph, encode.id, 'image')?.node_id).toBe('edit_resize_source');
      expect(from(graph, denoiseId, 'denoise_mask')?.node_id).toBe('create_gradient_mask');
      // Inside the area the denoise still starts from pure noise; the source latents only pin what is kept.
      // Unset is the denoise nodes' default, 0.
      expect(graph.nodes[denoiseId]?.denoising_start ?? 0).toBe(0);
      expect(graph.nodes[denoiseId]?.add_noise).not.toBe(false);
      expect(from(graph, 'create_gradient_mask', 'mask')?.node_id).toBe('edit_resize_mask');
      expect(from(graph, 'create_gradient_mask', 'image')?.node_id).toBe('edit_resize_source');
      // The saved result is the composite: the decode over the source, through the faded area.
      expect(graph.nodes.canvas_output).toMatchObject({ is_intermediate: false, type: 'invokeai_img_blend' });
      expect(graph.nodes.canvas_l2i?.is_intermediate).toBe(true);
      expect(from(graph, 'canvas_output', 'layer_upper')?.node_id).toBe('canvas_l2i');
      expect(from(graph, 'canvas_output', 'layer_base')?.node_id).toBe('edit_resize_source');
      expect(from(graph, 'canvas_output', 'mask')?.node_id).toBe('expand_mask');
      expect(from(graph, 'expand_mask', 'mask')).toMatchObject({
        field: 'expanded_mask_area',
        node_id: 'create_gradient_mask',
      });
      expect(from(graph, 'canvas_output', 'metadata')).toBeDefined();
      expect(coreMetadata(graph)).toMatchObject({
        edit_mask_image_name: 'mask.png',
        edit_source_image_name: 'source.png',
      });
    }
  );

  describe('MiniMax-H3-Image, which denoises below 2048 x 2048 pixels on a larger canvas', () => {
    const compileH3 = (size: { width: number; height: number }, source: ImageWithDims, mask: ImageWithDims | null) => {
      const { model, settings } = satisfiedSettingsFor('minimax-h3-image', DIFFUSERS);

      return compileEditGraph({
        mask,
        model,
        projectSettings: PROJECT,
        referenceImages: [],
        settings,
        size,
        source,
      }).backendGraph;
    };
    const small = { height: 1024, width: 1024 };

    it('pins the start latents and the mask at the canvas and pastes back at the result size', () => {
      const graph = compileH3(small, { ...SOURCE, height: 1024, width: 1024 }, { ...MASK, height: 1024, width: 1024 });

      expect(graph.nodes.denoise_latents).toMatchObject({ height: 2048, width: 2048 });
      expect(graph.nodes.edit_resize_source).toMatchObject({ height: 2048, width: 2048 });
      expect(graph.nodes.edit_resize_mask).toMatchObject({ height: 2048, width: 2048 });
      expect(from(graph, 'edit_i2l', 'image')?.node_id).toBe('edit_resize_source');
      expect(graph.nodes.edit_i2l?.type).toBe('minimax_h3_image_i2l');
      expect(from(graph, 'denoise_latents', 'latents')?.node_id).toBe('edit_i2l');
      expect(from(graph, 'create_gradient_mask', 'mask')?.node_id).toBe('edit_resize_mask');
      expect(from(graph, 'denoise_latents', 'denoise_mask')?.node_id).toBe('create_gradient_mask');
      // The decode is resized to the result, the faded mask too, and the base is the source as it is.
      expect(graph.nodes.minimax_h3_image_l2i).toMatchObject({ is_intermediate: true });
      expect(graph.nodes.canvas_l2i).toMatchObject({ height: 1024, type: 'img_resize', width: 1024 });
      expect(graph.nodes.canvas_resize_output_mask_to_bbox).toMatchObject({ height: 1024, width: 1024 });
      expect(graph.nodes.canvas_output).toMatchObject({
        is_intermediate: false,
        layer_base: { image_name: 'source.png' },
        type: 'invokeai_img_blend',
      });
      expect(from(graph, 'canvas_output', 'layer_upper')?.node_id).toBe('canvas_l2i');
      expect(from(graph, 'canvas_output', 'mask')?.node_id).toBe('canvas_resize_output_mask_to_bbox');
      expect(from(graph, 'canvas_output', 'metadata')?.node_id).toBe('denoise_latents');
      expect(coreMetadata(graph)).toMatchObject({ height: 1024, width: 1024 });
    });

    it('resizes the source to the result size for the paste-back when it has another size', () => {
      const graph = compileH3(small, SOURCE, MASK);

      expect(graph.nodes.edit_resize_base).toMatchObject({ height: 1024, width: 1024 });
      expect(from(graph, 'canvas_output', 'layer_base')?.node_id).toBe('edit_resize_base');
    });

    it('resizes the decode back to the size asked for, without a mask', () => {
      const graph = compileH3(small, SOURCE, null);

      expect(graph.nodes.denoise_latents).toMatchObject({ height: 2048, width: 2048 });
      expect(graph.nodes.canvas_output).toMatchObject({ height: 1024, is_intermediate: false, type: 'img_resize' });
      expect(from(graph, 'canvas_output', 'image')?.node_id).toBe('minimax_h3_image_l2i');
      expect(from(graph, 'canvas_output', 'metadata')?.node_id).toBe('denoise_latents');
      expect(coreMetadata(graph)).toMatchObject({ height: 1024, width: 1024 });
    });

    it('denoises a size of 2048 x 2048 pixels or more as it is, with no resize', () => {
      const wide = { height: 2048, width: 3072 };
      const graph = compileH3(wide, SOURCE, null);
      const masked = compileH3(wide, { ...SOURCE, height: 2048, width: 3072 }, { ...MASK, height: 2048, width: 3072 });

      expect(graph.nodes.denoise_latents).toMatchObject({ height: 2048, width: 3072 });
      expect(graph.nodes.canvas_output).toMatchObject({ type: 'minimax_h3_image_l2i' });
      expect(Object.values(graph.nodes).some((node) => node.type === 'img_resize')).toBe(false);
      expect(masked.nodes.canvas_resize_output_mask_to_bbox).toBeUndefined();
      expect(masked.nodes.edit_resize_source).toBeUndefined();
      expect(masked.nodes.canvas_l2i).toMatchObject({ type: 'minimax_h3_image_l2i' });
    });
  });

  it('uses the source and the mask as they are when the result has the source size', () => {
    const graph = compileMasked(FAMILIES[0], { height: 512, width: 512 });

    expect(graph.nodes.edit_resize_source).toBeUndefined();
    expect(graph.nodes.create_gradient_mask).toMatchObject({
      image: { image_name: 'source.png' },
      mask: { image_name: 'mask.png' },
    });
    expect(graph.nodes.canvas_output).toMatchObject({ layer_base: { image_name: 'source.png' } });
  });

  it('refuses an area not painted at the size of the image being edited', () => {
    expect(() => compileMasked(FAMILIES[0], undefined, { ...MASK, width: 256 })).toThrow(/does not match the image/);
  });

  it('refuses a result of another shape, which would stretch the kept area, but allows the grid rounding of the fit', () => {
    const wide = { height: 720, image_name: 'wide.png', width: 1280 };
    const { model, settings } = satisfiedSettingsFor('flux2', DEV);
    const compileWide = (size: { width: number; height: number }) =>
      compileEditGraph({
        mask: { ...wide, image_name: 'mask.png' },
        model,
        projectSettings: PROJECT,
        referenceImages: [],
        settings,
        size,
        source: wide,
      });

    expect(() => compileWide({ height: 1024, width: 1024 })).toThrow(/keeps the shape of the image being edited/);
    expect(() => compileWide(fitToOptimalArea(wide, model))).not.toThrow();
  });

  it('records the Euler sampling a masked FLUX.2 step runs, whatever scheduler is chosen', () => {
    const { model, settings } = satisfiedSettingsFor('flux2', DEV);
    const compileWith = (mask: ImageWithDims | null) =>
      compileEditGraph({
        mask,
        model,
        projectSettings: PROJECT,
        referenceImages: [],
        settings: { ...settings, scheduler: 'heun' },
        size: { height: 1024, width: 1024 },
        source: SOURCE,
      }).backendGraph;

    expect(coreMetadata(compileWith(MASK)).scheduler).toBe('euler');
    expect(coreMetadata(compileWith(null)).scheduler).toBe('heun');
  });
});

describe('compileEditGraph with boxes', () => {
  const SOURCE: ImageWithDims = { height: 512, image_name: 'source.png', width: 512 };
  const KLEIN3: ModelShape = { label: 'klein', overrides: { format: 'diffusers', variant: 'flux3_klein' } };
  const HAT: EditBox = { action: 'change', box: [100, 100, 500, 500], description: 'a hat', id: 'box_1' };
  const compileBoxed = (
    boxes: EditBox[],
    {
      base = 'flux3',
      shape = KLEIN3,
      size = { height: 1024, width: 1024 },
    }: { base?: 'flux2' | 'flux3'; shape?: ModelShape; size?: { width: number; height: number } } = {}
  ) => {
    const { model, settings } = satisfiedSettingsFor(base, shape);

    return compileEditGraph({
      boxes,
      model,
      projectSettings: PROJECT,
      referenceImages: [],
      settings,
      size,
      source: SOURCE,
    }).backendGraph;
  };

  it('records the table and leaves the prompt to pass through the layout node, whose own table it keeps', () => {
    const graph = compileBoxed([HAT]);

    expect(coreMetadata(graph).edit_boxes).toEqual([
      { desc: 'a hat', from: 'target', id: 'box_1', src_bbox: null, tgt_bbox: [100, 100, 500, 500] },
    ]);
    expect(graph.nodes.layout_prompt).not.toHaveProperty('regions');
  });

  it('refuses boxes for a model that does not read them, an undescribed box, and a move with nowhere to go', () => {
    expect(() => compileBoxed([HAT], { base: 'flux2', shape: DEV })).toThrow(/Only FLUX.3 Klein places elements/);
    expect(() => compileBoxed([{ ...HAT, description: ' ' }])).toThrow(/Describe box_1/);
    expect(() => compileBoxed([{ ...HAT, action: 'move' }])).toThrow(/Draw where box_1 moves to/);
  });

  it('refuses a result of another shape, which would move the boxes on the stretched grid', () => {
    expect(() => compileBoxed([HAT], { size: { height: 768, width: 1024 } })).toThrow(/With boxes the result keeps/);
  });
});

describe('fitToOptimalArea', () => {
  const model = { base: 'flux2', type: 'main' as const, variant: 'dev' };
  const { grid, optimal } = getGenerationDimensions(model);

  it('shrinks a large source to the ideal area on the grid, keeping its aspect ratio', () => {
    const size = fitToOptimalArea({ height: 3000, width: 4000 }, model);

    expect(size.width % grid).toBe(0);
    expect(size.height % grid).toBe(0);
    expect(size).toEqual({ height: 880, width: 1184 });
    expect(Math.abs(size.width / size.height - 4 / 3)).toBeLessThan(0.02);
    expect(Math.abs(size.width * size.height - optimal * optimal) / (optimal * optimal)).toBeLessThan(0.03);
  });

  it('grows a small source the same way', () => {
    expect(fitToOptimalArea({ height: 256, width: 256 }, model)).toEqual({ height: optimal, width: optimal });
    expect(fitToOptimalArea({ height: 200, width: 100 }, model)).toEqual({ height: 1456, width: 720 });
  });
});
