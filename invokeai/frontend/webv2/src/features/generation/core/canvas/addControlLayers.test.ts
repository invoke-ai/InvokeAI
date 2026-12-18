import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { describe, expect, it } from 'vitest';

import type { AddControlLayersOptions, ControlLayerGraphInput, ControlModelIdentifier } from './addControlLayers';

import { addControlLayers, isControlKindSupportedForBase } from './addControlLayers';

interface TestGraph {
  id: string;
  nodes: Record<string, { id: string; type: string; [key: string]: unknown }>;
  edges: {
    source: { node_id: string; field: string };
    destination: { node_id: string; field: string };
  }[];
}

const baseGraph = (): TestGraph => ({
  id: 'g',
  nodes: {
    denoise_latents: { id: 'denoise_latents', type: 'denoise_latents' },
  },
  edges: [],
});

const model = (base: string, type = 'controlnet'): ControlModelIdentifier => ({
  key: `model-${base}`,
  name: `Model ${base}`,
  base,
  type,
});

const layer = (overrides: Partial<ControlLayerGraphInput> = {}): ControlLayerGraphInput => ({
  id: 'layer1',
  imageName: 'image1.png',
  kind: 'controlnet',
  model: model('sd-1'),
  weight: 0.75,
  beginEndStepPct: [0.1, 0.8],
  controlMode: 'balanced',
  ...overrides,
});

/** The options a case sets; the family facts only a Krea-2 Control LoRA reads default to a graph without a VAE. */
type TestOptions = Omit<AddControlLayersOptions, 'denoise' | 'denoiseSize' | 'latents'> &
  Partial<Pick<AddControlLayersOptions, 'denoiseSize' | 'latents'>>;

// Cast: TestGraph is structurally the BackendGraphContract shape addControlLayers needs.
const addTo = (graph: TestGraph, options: TestOptions) =>
  addControlLayers(graph as never, {
    denoiseSize: { height: 1024, width: 1024 },
    latents: null,
    ...options,
    denoise: graph.nodes.denoise_latents,
  });

const run = (options: TestOptions) => {
  const graph = baseGraph();
  addTo(graph, options);
  return graph;
};

const edgesTo = (graph: TestGraph, nodeId: string, field: string) =>
  graph.edges.filter((e) => e.destination.node_id === nodeId && e.destination.field === field);

seedArchitectureCapabilities();

describe('isControlKindSupportedForBase', () => {
  it.each([
    { base: 'sd-1', kind: 'controlnet', outcome: 'supported' },
    { base: 'sdxl', kind: 'controlnet', outcome: 'supported' },
    { base: 'flux', kind: 'controlnet', outcome: 'supported' },
    { base: 'sd-2', kind: 'controlnet', outcome: 'unsupported' },
    { base: 'sd-3', kind: 'controlnet', outcome: 'unsupported' },
    { base: 'sd-1', kind: 't2i_adapter', outcome: 'supported' },
    { base: 'sdxl', kind: 't2i_adapter', outcome: 'supported' },
    { base: 'flux', kind: 't2i_adapter', outcome: 'unsupported' },
    { base: 'sd-2', kind: 't2i_adapter', outcome: 'unsupported' },
    { base: 'anima', kind: 'anima_lllite', outcome: 'supported' },
    { base: 'sdxl', kind: 'anima_lllite', outcome: 'unsupported' },
    { base: 'anima', kind: 'controlnet', outcome: 'unsupported' },
    { base: 'qwen-image', kind: 'qwen_image_control', outcome: 'supported' },
    { base: 'z-image', kind: 'qwen_image_control', outcome: 'unsupported' },
    { base: 'qwen-image', kind: 'controlnet', outcome: 'unsupported' },
    { base: 'qwen-image', kind: 'z_image_control', outcome: 'unsupported' },
    { base: 'flux2', kind: 'flux2_control', outcome: 'supported' },
    { base: 'qwen-image', kind: 'flux2_control', outcome: 'unsupported' },
    { base: 'flux2', kind: 'controlnet', outcome: 'unsupported' },
    { base: 'flux2', kind: 'qwen_image_control', outcome: 'unsupported' },
    { base: 'flux', kind: 'control_lora', outcome: 'supported' },
    { base: 'krea-2', kind: 'control_lora', outcome: 'supported' },
    { base: 'krea-2', kind: 'controlnet', outcome: 'unsupported' },
    { base: 'sd-1', kind: 'control_lora', outcome: 'unsupported' },
    { base: 'sdxl', kind: 'control_lora', outcome: 'unsupported' },
    { base: 'sd-2', kind: 'control_lora', outcome: 'unsupported' },
    { base: 'moss-image', kind: 'moss_image_edit_lora', outcome: 'supported' },
    { base: 'moss-image', kind: 'controlnet', outcome: 'unsupported' },
    { base: 'flux2', kind: 'moss_image_edit_lora', outcome: 'unsupported' },
  ] as const)('$kind is $outcome on $base', ({ base, kind, outcome }) => {
    expect(isControlKindSupportedForBase(base, kind)).toBe(outcome === 'supported');
  });
});

describe('addControlLayers — controlnet on sd-1', () => {
  it('creates a controlnet node with exact fields and wires the collector to denoise.control', () => {
    const m = model('sd-1');
    const graph = run({
      base: 'sd-1',
      layers: [
        layer({
          id: 'L1',
          imageName: 'ctrl.png',
          model: m,
          weight: 0.6,
          beginEndStepPct: [0.2, 0.9],
          controlMode: null,
        }),
      ],
    });

    const node = graph.nodes['control_net_L1'];
    expect(node).toBeDefined();
    expect(node.type).toBe('controlnet');
    expect(node.begin_step_percent).toBe(0.2);
    expect(node.end_step_percent).toBe(0.9);
    expect(node.control_model).toBe(m);
    expect(node.control_weight).toBe(0.6);
    expect(node.resize_mode).toBe('just_resize');
    expect(node.control_mode).toBe('balanced');
    expect(node.image).toEqual({ image_name: 'ctrl.png' });

    expect(graph.nodes['control_net_collector']).toBeDefined();
    expect(graph.nodes['control_net_collector'].type).toBe('collect');

    expect(
      graph.edges.some(
        (e) =>
          e.source.node_id === 'control_net_L1' &&
          e.source.field === 'control' &&
          e.destination.node_id === 'control_net_collector' &&
          e.destination.field === 'item'
      )
    ).toBe(true);

    expect(
      graph.edges.some(
        (e) =>
          e.source.node_id === 'control_net_collector' &&
          e.source.field === 'collection' &&
          e.destination.node_id === 'denoise_latents' &&
          e.destination.field === 'control'
      )
    ).toBe(true);
  });

  it('carries an explicit controlMode when provided', () => {
    const graph = run({
      base: 'sd-1',
      layers: [layer({ id: 'L1', controlMode: 'more_control' })],
    });
    expect(graph.nodes['control_net_L1'].control_mode).toBe('more_control');
  });
});

describe('addControlLayers — controlnet on flux', () => {
  it('uses flux_controlnet type and omits control_mode entirely', () => {
    const m = model('flux');
    const graph = run({
      base: 'flux',
      layers: [layer({ id: 'F1', kind: 'controlnet', model: m, controlMode: 'more_prompt' })],
    });

    const node = graph.nodes['control_net_F1'];
    expect(node).toBeDefined();
    expect(node.type).toBe('flux_controlnet');
    expect(node.resize_mode).toBe('just_resize');
    expect(node.control_model).toBe(m);
    expect(node).not.toHaveProperty('control_mode');

    expect(
      graph.edges.some(
        (e) =>
          e.source.node_id === 'control_net_collector' &&
          e.source.field === 'collection' &&
          e.destination.node_id === 'denoise_latents' &&
          e.destination.field === 'control'
      )
    ).toBe(true);
  });
});

describe('addControlLayers — FLUX InstantX Union mode', () => {
  it('sets instantx_control_mode on a FLUX controlnet layer that carries one, mode 0 included', () => {
    const graph = run({
      base: 'flux',
      layers: [
        layer({ id: 'depth', instantxControlMode: 2, model: model('flux') }),
        layer({ id: 'canny', instantxControlMode: 0, model: model('flux') }),
        layer({ id: 'dedicated', instantxControlMode: null, model: model('flux') }),
      ],
    });

    expect(graph.nodes['control_net_depth']?.instantx_control_mode).toBe(2);
    expect(graph.nodes['control_net_canny']?.instantx_control_mode).toBe(0);
    expect(graph.nodes['control_net_dedicated']).not.toHaveProperty('instantx_control_mode');
  });

  it('never sets it outside FLUX, even when a layer carries one', () => {
    const graph = run({ base: 'sdxl', layers: [layer({ instantxControlMode: 2, model: model('sdxl') })] });

    expect(graph.nodes['control_net_layer1']?.type).toBe('controlnet');
    expect(graph.nodes['control_net_layer1']).not.toHaveProperty('instantx_control_mode');
  });
});

describe('addControlLayers — t2i_adapter on sdxl', () => {
  it('creates a t2i_adapter node with exact fields and wires collector to denoise.t2i_adapter', () => {
    const m = model('sdxl', 't2i_adapter');
    const graph = run({
      base: 'sdxl',
      layers: [
        layer({
          id: 'T1',
          kind: 't2i_adapter',
          imageName: 't2i.png',
          model: m,
          weight: 0.5,
          beginEndStepPct: [0.05, 0.7],
        }),
      ],
    });

    const node = graph.nodes['t2i_adapter_T1'];
    expect(node).toBeDefined();
    expect(node.type).toBe('t2i_adapter');
    expect(node.begin_step_percent).toBe(0.05);
    expect(node.end_step_percent).toBe(0.7);
    expect(node.resize_mode).toBe('just_resize');
    expect(node.t2i_adapter_model).toBe(m);
    expect(node.weight).toBe(0.5);
    expect(node.image).toEqual({ image_name: 't2i.png' });
    expect(node).not.toHaveProperty('control_mode');
    expect(node).not.toHaveProperty('control_model');

    expect(graph.nodes['t2i_adapter_collector']).toBeDefined();
    expect(graph.nodes['t2i_adapter_collector'].type).toBe('collect');

    expect(
      graph.edges.some(
        (e) =>
          e.source.node_id === 't2i_adapter_T1' &&
          e.source.field === 't2i_adapter' &&
          e.destination.node_id === 't2i_adapter_collector' &&
          e.destination.field === 'item'
      )
    ).toBe(true);

    expect(
      graph.edges.some(
        (e) =>
          e.source.node_id === 't2i_adapter_collector' &&
          e.source.field === 'collection' &&
          e.destination.node_id === 'denoise_latents' &&
          e.destination.field === 't2i_adapter'
      )
    ).toBe(true);
  });
});

describe('addControlLayers — control_lora on flux', () => {
  it('creates a flux_control_lora_loader wired directly to denoise.control_lora with no collector', () => {
    const m = model('flux', 'control_lora');
    const graph = run({
      base: 'flux',
      layers: [layer({ id: 'CL1', kind: 'control_lora', imageName: 'lora.png', model: m, weight: 0.9 })],
    });

    const node = graph.nodes['control_lora_CL1'];
    expect(node).toBeDefined();
    expect(node.type).toBe('flux_control_lora_loader');
    expect(node.lora).toBe(m);
    expect(node.image).toEqual({ image_name: 'lora.png' });
    expect(node.weight).toBe(0.9);

    expect(
      graph.edges.some(
        (e) =>
          e.source.node_id === 'control_lora_CL1' &&
          e.source.field === 'control_lora' &&
          e.destination.node_id === 'denoise_latents' &&
          e.destination.field === 'control_lora'
      )
    ).toBe(true);

    expect(graph.nodes['control_net_collector']).toBeUndefined();
    expect(graph.nodes['t2i_adapter_collector']).toBeUndefined();
    expect(Object.values(graph.nodes).some((n) => n.type === 'collect')).toBe(false);
  });
});

describe('addControlLayers — control_lora on krea-2', () => {
  const krea2Graph = (): TestGraph => {
    const graph = baseGraph();
    graph.nodes.model_loader = { id: 'model_loader', type: 'krea2_model_loader' };
    return graph;
  };
  const krea2Layer = layer({
    id: 'K1',
    imageName: 'depth.png',
    kind: 'control_lora',
    model: model('krea-2', 'control_lora'),
    weight: 0.8,
  });

  it('encodes the control image at the denoise size with the graph VAE and feeds the Krea-2 Control LoRA node', () => {
    const graph = krea2Graph();
    addTo(graph, {
      base: 'krea-2',
      denoiseSize: { height: 1024, width: 768 },
      latents: { encodeType: 'qwen_image_i2l', vae: { field: 'vae', node: graph.nodes.model_loader } },
      layers: [krea2Layer],
    });

    expect(graph.nodes['control_lora_i2l_K1']).toMatchObject({
      height: 1024,
      image: { image_name: 'depth.png' },
      type: 'qwen_image_i2l',
      width: 768,
    });
    expect(graph.nodes['control_lora_i2l_K1']).not.toHaveProperty('reference');
    expect(graph.nodes['control_lora_K1']).toMatchObject({
      lora: krea2Layer.model,
      type: 'krea2_control_lora',
      weight: 0.8,
    });
    expect(graph.nodes['control_lora_K1']).not.toHaveProperty('image');
    expect(edgesTo(graph, 'control_lora_i2l_K1', 'vae').map((e) => e.source)).toEqual([
      { field: 'vae', node_id: 'model_loader' },
    ]);
    expect(edgesTo(graph, 'control_lora_K1', 'control_latents').map((e) => e.source)).toEqual([
      { field: 'latents', node_id: 'control_lora_i2l_K1' },
    ]);
    expect(edgesTo(graph, 'denoise_latents', 'control_lora').map((e) => e.source)).toEqual([
      { field: 'control_lora', node_id: 'control_lora_K1' },
    ]);
    expect(Object.values(graph.nodes).some((n) => n.type === 'flux_control_lora_loader')).toBe(false);
  });

  it('leaves a weight-0 Control LoRA out of the graph', () => {
    const graph = krea2Graph();
    addTo(graph, { base: 'krea-2', latents: null, layers: [{ ...krea2Layer, weight: 0 }] });

    expect(Object.keys(graph.nodes)).toEqual(['denoise_latents', 'model_loader']);
    expect(graph.edges).toEqual([]);
  });
});

describe('addControlLayers — MOSS-Image edit LoRA', () => {
  const mossGraph = (withNegative: boolean): TestGraph => {
    const graph = baseGraph();
    graph.nodes.model_loader = { id: 'model_loader', type: 'moss_image_model_loader' };
    graph.nodes.pos_cond = { id: 'pos_cond', type: 'moss_image_text_encoder' };
    if (withNegative) {
      graph.nodes.neg_cond = { id: 'neg_cond', type: 'moss_image_text_encoder' };
    }
    return graph;
  };
  const addMoss = (graph: TestGraph, layers: ControlLayerGraphInput[]) =>
    addTo(graph, {
      base: 'moss-image',
      denoiseSize: { height: 640, width: 1536 },
      latents: { encodeType: 'flux2_vae_encode', vae: { field: 'vae', node: graph.nodes.model_loader } },
      layers,
      referenceEncoders: [graph.nodes.pos_cond, ...(graph.nodes.neg_cond ? [graph.nodes.neg_cond] : [])],
    });
  const editLayer = layer({
    beginEndStepPct: [0, 0.6],
    controlMode: null,
    id: 'M1',
    imageName: 'depth.png',
    kind: 'moss_image_edit_lora',
    model: model('moss-image', 'lora'),
    weight: 0.9,
  });

  it.each([true, false])(
    'feeds the reference at the denoise size to the edit LoRA and every prompt encoder (negative: %s)',
    (withNegative) => {
      const graph = mossGraph(withNegative);
      addMoss(graph, [editLayer]);

      expect(graph.nodes['moss_image_edit_lora_M1']).toMatchObject({
        begin_step_percent: 0,
        end_step_percent: 0.6,
        height: 640,
        lora: editLayer.model,
        reference_images: [{ image_name: 'depth.png' }],
        type: 'moss_image_edit_lora',
        weight: 0.9,
        width: 1536,
      });
      expect(edgesTo(graph, 'moss_image_edit_lora_M1', 'vae').map((e) => e.source)).toEqual([
        { field: 'vae', node_id: 'model_loader' },
      ]);
      expect(edgesTo(graph, 'denoise_latents', 'edit_lora').map((e) => e.source)).toEqual([
        { field: 'edit_lora', node_id: 'moss_image_edit_lora_M1' },
      ]);
      const encoders = Object.values(graph.nodes).filter((n) => n.type === 'moss_image_text_encoder');
      expect(encoders).toHaveLength(withNegative ? 2 : 1);
      for (const encoder of encoders) {
        expect(encoder.reference_images).toEqual([{ image_name: 'depth.png' }]);
      }
    }
  );

  it('leaves a weight-0 edit LoRA and its reference out of the graph', () => {
    const graph = mossGraph(true);
    addMoss(graph, [{ ...editLayer, weight: 0 }]);

    expect(Object.keys(graph.nodes)).toEqual(['denoise_latents', 'model_loader', 'pos_cond', 'neg_cond']);
    expect(graph.nodes.pos_cond).not.toHaveProperty('reference_images');
    expect(graph.edges).toEqual([]);
  });

  it('grafts an edit LoRA below a weight-0 one, which takes no slot', () => {
    const graph = mossGraph(false);
    addMoss(graph, [{ ...editLayer, id: 'M0', weight: 0 }, editLayer]);

    expect(edgesTo(graph, 'denoise_latents', 'edit_lora').map((e) => e.source)).toEqual([
      { field: 'edit_lora', node_id: 'moss_image_edit_lora_M1' },
    ]);
    expect(graph.nodes).not.toHaveProperty('moss_image_edit_lora_M0');
  });

  it('rejects a second edit LoRA, as the denoise takes one', () => {
    expect(() => addMoss(mossGraph(false), [editLayer, { ...editLayer, id: 'M2' }])).toThrow(
      'moss_image_edit_lora_limit'
    );
  });
});

describe('addControlLayers — control_lora limits', () => {
  it('rejects a second control_lora with the shared reason code', () => {
    expect(() =>
      run({
        base: 'flux',
        layers: [
          layer({ id: 'CL1', kind: 'control_lora', model: model('flux', 'control_lora') }),
          layer({ id: 'CL2', kind: 'control_lora', model: model('flux', 'control_lora') }),
        ],
      })
    ).toThrow(/control_lora_limit/);
  });

  it('rejects control_lora for a dev_fill main model variant', () => {
    expect(() =>
      run({
        base: 'flux',
        modelVariant: 'dev_fill',
        layers: [layer({ id: 'CL1', kind: 'control_lora', model: model('flux', 'control_lora') })],
      })
    ).toThrow(/flux_fill_control_lora/);
  });
});

describe('addControlLayers — Z-Image control', () => {
  it('creates the exact backend node and connects it directly to Z-Image denoise', () => {
    const m = model('z-image', 'controlnet');
    const graph = run({
      base: 'z-image',
      layers: [
        layer({
          beginEndStepPct: [0.2, 0.9],
          controlMode: null,
          id: 'Z1',
          imageName: 'z-control.png',
          kind: 'z_image_control',
          model: m,
          weight: 0.7,
        }),
      ],
    });

    expect(graph.nodes.z_image_control_Z1).toEqual({
      begin_step_percent: 0.2,
      control_context_scale: 0.7,
      control_model: m,
      end_step_percent: 0.9,
      id: 'z_image_control_Z1',
      image: { image_name: 'z-control.png' },
      is_intermediate: true,
      type: 'z_image_control',
      use_cache: true,
    });
    expect(graph.edges).toContainEqual({
      destination: { field: 'control', node_id: 'denoise_latents' },
      source: { field: 'control', node_id: 'z_image_control_Z1' },
    });
    expect(Object.values(graph.nodes).some((node) => node.type === 'collect')).toBe(false);
  });

  it('rejects a second Z-Image control because denoise accepts a single field', () => {
    const m = model('z-image', 'controlnet');
    expect(() =>
      run({
        base: 'z-image',
        layers: [
          layer({ id: 'Z1', kind: 'z_image_control', model: m }),
          layer({ id: 'Z2', kind: 'z_image_control', model: m }),
        ],
      })
    ).toThrow(/z_image_control_limit/);
  });
});

describe('addControlLayers — Qwen-Image control', () => {
  const union = model('qwen-image', 'controlnet');
  const qwenLayer = (id: string, overrides: Partial<ControlLayerGraphInput> = {}) =>
    layer({
      beginEndStepPct: [0, 1],
      controlMode: null,
      id,
      imageName: `${id}.png`,
      kind: 'qwen_image_control',
      model: union,
      weight: 0.85,
      ...overrides,
    });
  const inpaint = { image: { image_name: 'composite.png' }, mask: { image_name: 'canvas-mask.png' } };

  it('creates the exact backend node and connects it directly to the Qwen-Image denoise', () => {
    const graph = run({
      base: 'qwen-image',
      layers: [qwenLayer('Q1', { beginEndStepPct: [0.2, 0.9], imageName: 'canny.png', weight: 0.7 })],
    });

    expect(graph.nodes.qwen_image_control_Q1).toEqual({
      begin_step_percent: 0.2,
      control_context_scale: 0.7,
      control_model: union,
      end_step_percent: 0.9,
      id: 'qwen_image_control_Q1',
      image: { image_name: 'canny.png' },
      is_intermediate: true,
      type: 'qwen_image_control',
      use_cache: true,
    });
    expect(graph.edges).toEqual([
      {
        destination: { field: 'control', node_id: 'denoise_latents' },
        source: { field: 'control', node_id: 'qwen_image_control_Q1' },
      },
    ]);
    expect(Object.keys(graph.nodes)).toEqual(['denoise_latents', 'qwen_image_control_Q1']);
  });

  it('feeds the inpaint image and the inverted canvas mask from fixed image fields', () => {
    const graph = run({ base: 'qwen-image', inpaint, layers: [qwenLayer('Q1')] });

    expect(graph.nodes.qwen_image_control_Q1).toMatchObject({ inpaint_image: { image_name: 'composite.png' } });
    // The canvas mask is white = keep; the node regenerates white, so 255 → 0 inverts it.
    expect(graph.nodes.qwen_image_control_mask_Q1).toEqual({
      id: 'qwen_image_control_mask_Q1',
      image: { image_name: 'canvas-mask.png' },
      is_intermediate: true,
      max: 0,
      min: 255,
      type: 'img_lerp',
      use_cache: true,
    });
    expect(edgesTo(graph, 'qwen_image_control_Q1', 'inpaint_mask').map((edge) => edge.source)).toEqual([
      { field: 'image', node_id: 'qwen_image_control_mask_Q1' },
    ]);
    expect(edgesTo(graph, 'qwen_image_control_Q1', 'inpaint_image')).toEqual([]);
  });

  it('feeds the inpaint image and mask through edges when nodes produce them', () => {
    const graph = baseGraph();
    const resize = { id: 'resize', type: 'img_resize' };
    const combine = { id: 'combine', type: 'mask_combine' };
    graph.nodes.resize = resize;
    graph.nodes.combine = combine;
    addTo(graph, {
      base: 'qwen-image',
      inpaint: { image: { field: 'image', node: resize }, mask: { field: 'image', node: combine } },
      layers: [qwenLayer('Q1')],
    });

    expect(graph.nodes.qwen_image_control_Q1).not.toHaveProperty('inpaint_image');
    expect(graph.nodes.qwen_image_control_mask_Q1).not.toHaveProperty('image');
    expect(edgesTo(graph, 'qwen_image_control_Q1', 'inpaint_image').map((edge) => edge.source)).toEqual([
      { field: 'image', node_id: 'resize' },
    ]);
    expect(edgesTo(graph, 'qwen_image_control_mask_Q1', 'image').map((edge) => edge.source)).toEqual([
      { field: 'image', node_id: 'combine' },
    ]);
    expect(edgesTo(graph, 'qwen_image_control_Q1', 'inpaint_mask').map((edge) => edge.source)).toEqual([
      { field: 'image', node_id: 'qwen_image_control_mask_Q1' },
    ]);
  });

  it('hands an InstantX union the control image alone, as the canvas inpaints', () => {
    const graph = run({
      base: 'qwen-image',
      inpaint,
      layers: [qwenLayer('Q1', { modelControlArchitecture: 'instantx_union' })],
    });

    expect(graph.nodes.qwen_image_control_Q1).toEqual({
      begin_step_percent: 0,
      control_context_scale: 0.85,
      control_model: union,
      end_step_percent: 1,
      id: 'qwen_image_control_Q1',
      image: { image_name: 'Q1.png' },
      is_intermediate: true,
      type: 'qwen_image_control',
      use_cache: true,
    });
    expect(Object.keys(graph.nodes)).toEqual(['denoise_latents', 'qwen_image_control_Q1']);
    expect(graph.edges.map((edge) => edge.destination)).toEqual([{ field: 'control', node_id: 'denoise_latents' }]);
  });

  it.each(['fun_union', null, undefined] as const)(
    'hands a Fun union (record says %s) the inpainted region as well',
    (modelControlArchitecture) => {
      const graph = run({ base: 'qwen-image', inpaint, layers: [qwenLayer('Q1', { modelControlArchitecture })] });

      expect(graph.nodes.qwen_image_control_Q1).toMatchObject({ inpaint_image: { image_name: 'composite.png' } });
      expect(edgesTo(graph, 'qwen_image_control_Q1', 'inpaint_mask')).toHaveLength(1);
    }
  );

  it('leaves the inpaint inputs to the kinds that condition on the region', () => {
    const graph = run({
      base: 'z-image',
      inpaint,
      layers: [layer({ id: 'Z1', kind: 'z_image_control', model: model('z-image', 'controlnet') })],
    });

    expect(graph.nodes.z_image_control_Z1).not.toHaveProperty('inpaint_image');
    expect(Object.values(graph.nodes).some((node) => node.type === 'img_lerp')).toBe(false);
  });

  it('rejects the control on the Edit variant, whose transformer the denoise refuses to control', () => {
    expect(() => run({ base: 'qwen-image', layers: [qwenLayer('Q1')], modelVariant: 'edit' })).toThrow(
      /qwen_image_edit_control/
    );
  });

  it.each([
    [{ weight: -0.01 }, /invalid_adapter_values/],
    [{ weight: 2.01 }, /invalid_adapter_values/],
    [{ model: model('z-image', 'controlnet') }, /incompatible_base/],
    [{ model: model('qwen-image', 'lora') }, /incompatible_adapter/],
    [{ kind: 'controlnet' as const }, /switch_adapter_kind/],
  ])('rejects %o', (overrides, reason) => {
    expect(() => run({ base: 'qwen-image', layers: [qwenLayer('Q1', overrides)] })).toThrow(reason);
  });
});

describe('addControlLayers — FLUX.2 control', () => {
  const union = model('flux2', 'controlnet');
  const flux2Layer = (id: string, overrides: Partial<ControlLayerGraphInput> = {}) =>
    layer({
      beginEndStepPct: [0, 1],
      controlMode: null,
      id,
      imageName: `${id}.png`,
      kind: 'flux2_control',
      model: union,
      weight: 0.75,
      ...overrides,
    });
  const dev = { base: 'flux2', modelVariant: 'dev' } as const;

  it('creates the exact backend node and connects it directly to the FLUX.2 denoise', () => {
    const graph = run({
      ...dev,
      layers: [flux2Layer('F1', { beginEndStepPct: [0.1, 0.8], imageName: 'depth.png', weight: 0.65 })],
    });

    expect(graph.nodes.flux2_control_F1).toEqual({
      begin_step_percent: 0.1,
      control_context_scale: 0.65,
      control_model: union,
      end_step_percent: 0.8,
      id: 'flux2_control_F1',
      image: { image_name: 'depth.png' },
      is_intermediate: true,
      type: 'flux2_control',
      use_cache: true,
    });
    expect(graph.edges).toEqual([
      {
        destination: { field: 'control', node_id: 'denoise_latents' },
        source: { field: 'control', node_id: 'flux2_control_F1' },
      },
    ]);
    expect(Object.keys(graph.nodes)).toEqual(['denoise_latents', 'flux2_control_F1']);
  });

  it('feeds the inpaint image and the inverted canvas mask, as the Qwen-Image union takes them', () => {
    const graph = run({
      ...dev,
      inpaint: { image: { image_name: 'composite.png' }, mask: { image_name: 'canvas-mask.png' } },
      layers: [flux2Layer('F1')],
    });

    expect(graph.nodes.flux2_control_F1).toMatchObject({ inpaint_image: { image_name: 'composite.png' } });
    expect(graph.nodes.flux2_control_mask_F1).toEqual({
      id: 'flux2_control_mask_F1',
      image: { image_name: 'canvas-mask.png' },
      is_intermediate: true,
      max: 0,
      min: 255,
      type: 'img_lerp',
      use_cache: true,
    });
    expect(edgesTo(graph, 'flux2_control_F1', 'inpaint_mask').map((edge) => edge.source)).toEqual([
      { field: 'image', node_id: 'flux2_control_mask_F1' },
    ]);
  });

  it.each(['klein_9b', 'klein_4b_base', undefined])(
    'rejects the control on FLUX.2 variant %s, whose transformer the denoise refuses to control',
    (modelVariant) => {
      expect(() => run({ base: 'flux2', layers: [flux2Layer('F1')], modelVariant })).toThrow(/flux2_klein_control/);
    }
  );

  it.each([
    [{ weight: -0.01 }, /invalid_adapter_values/],
    [{ model: model('flux', 'controlnet') }, /incompatible_base/],
    [{ model: model('flux2', 'lora') }, /incompatible_adapter/],
    [{ kind: 'qwen_image_control' as const }, /switch_adapter_kind/],
  ])('rejects %o', (overrides, reason) => {
    expect(() => run({ ...dev, layers: [flux2Layer('F1', overrides)] })).toThrow(reason);
  });
});

describe('addControlLayers — Anima ControlNet-LLLite', () => {
  const lllite = (key: string): ControlModelIdentifier => ({
    base: 'anima',
    hash: `hash-${key}`,
    key,
    name: `LLLite ${key}`,
    type: 'controlnet',
  });
  const lliteLayer = (id: string, key: string, overrides: Partial<ControlLayerGraphInput> = {}) =>
    layer({
      beginEndStepPct: [0, 1],
      controlMode: null,
      id,
      imageName: `${id}.png`,
      kind: 'anima_lllite',
      model: lllite(key),
      modelCondInChannels: 3,
      weight: 1,
      ...overrides,
    });
  const runAnima = (layers: ControlLayerGraphInput[]) => run({ base: 'anima', layers });

  it('adds nothing for an Anima graph without control layers', () => {
    expect(runAnima([])).toEqual(baseGraph());
  });

  it('builds one anima_lllite node per layer with the backend field names, without a mask', () => {
    const graph = runAnima([lliteLayer('A', 'sketch', { beginEndStepPct: [0.1, 0.8], weight: 0.6 })]);

    expect(graph.nodes.anima_lllite_A).toEqual({
      begin_step_percent: 0.1,
      control_model: lllite('sketch'),
      end_step_percent: 0.8,
      id: 'anima_lllite_A',
      image: { image_name: 'A.png' },
      is_intermediate: true,
      type: 'anima_lllite',
      use_cache: true,
      weight: 0.6,
    });
    expect(graph.nodes.control_lllite_collector).toEqual({
      id: 'control_lllite_collector',
      is_intermediate: true,
      type: 'collect',
      use_cache: true,
    });
    expect(graph.edges).toEqual([
      {
        destination: { field: 'control_lllite', node_id: 'denoise_latents' },
        source: { field: 'collection', node_id: 'control_lllite_collector' },
      },
      {
        destination: { field: 'item', node_id: 'control_lllite_collector' },
        source: { field: 'control', node_id: 'anima_lllite_A' },
      },
    ]);
  });

  it('fans several adapters into one collector feeding denoise.control_lllite once', () => {
    const graph = runAnima([
      lliteLayer('A', 'sketch'),
      lliteLayer('B', 'depth', { weight: -1 }),
      lliteLayer('C', 'pose', { weight: 2 }),
    ]);

    expect(Object.values(graph.nodes).filter((node) => node.type === 'anima_lllite')).toHaveLength(3);
    expect(Object.values(graph.nodes).filter((node) => node.type === 'collect')).toHaveLength(1);
    expect(edgesTo(graph, 'control_lllite_collector', 'item').map((edge) => edge.source)).toEqual([
      { field: 'control', node_id: 'anima_lllite_A' },
      { field: 'control', node_id: 'anima_lllite_B' },
      { field: 'control', node_id: 'anima_lllite_C' },
    ]);
    expect(edgesTo(graph, 'denoise_latents', 'control_lllite')).toHaveLength(1);
    expect(graph.nodes.anima_lllite_B?.weight).toBe(-1);
    expect(graph.nodes.anima_lllite_C?.weight).toBe(2);
    expect(graph.nodes.anima_lllite_A).not.toHaveProperty('control_mode');
    expect(graph.nodes.anima_lllite_A).not.toHaveProperty('mask');
  });

  it('rejects a model the denoiser would apply twice', () => {
    expect(() => runAnima([lliteLayer('A', 'sketch'), lliteLayer('B', 'sketch')])).toThrow(/duplicate_lllite_model/);
  });

  it.each([
    [{ modelCondInChannels: 4 }, /lllite_inpaint_adapter/],
    [{ modelCondInChannels: null }, /lllite_channels_unknown/],
    [{ modelCondInChannels: undefined }, /lllite_channels_unknown/],
    [{ weight: 2.01 }, /invalid_adapter_values/],
    [{ weight: -1.01 }, /invalid_adapter_values/],
    [{ beginEndStepPct: [0.5, 0.5] as [number, number] }, /invalid_adapter_values/],
    [{ model: { ...lllite('sd'), base: 'sd-1' } }, /incompatible_base/],
    [{ kind: 'controlnet' as const }, /switch_adapter_kind/],
  ])('rejects %o', (overrides, reason) => {
    expect(() => runAnima([lliteLayer('A', 'sketch', overrides)])).toThrow(reason);
  });

  it('rejects an LLLite layer on another base', () => {
    expect(() => run({ base: 'sdxl', layers: [lliteLayer('A', 'sketch', { model: lllite('x') })] })).toThrow(
      /switch_adapter_kind/
    );
  });
});

describe('addControlLayers — per-layer separation', () => {
  it('creates two distinct adapter nodes feeding one shared collector', () => {
    const graph = run({
      base: 'sd-1',
      layers: [layer({ id: 'A', imageName: 'a.png' }), layer({ id: 'B', imageName: 'b.png' })],
    });

    expect(graph.nodes['control_net_A']).toBeDefined();
    expect(graph.nodes['control_net_B']).toBeDefined();
    expect(graph.nodes['control_net_A'].image).toEqual({ image_name: 'a.png' });
    expect(graph.nodes['control_net_B'].image).toEqual({ image_name: 'b.png' });

    const collectors = Object.values(graph.nodes).filter((n) => n.type === 'collect');
    expect(collectors).toHaveLength(1);

    const itemEdges = graph.edges.filter(
      (e) => e.destination.node_id === 'control_net_collector' && e.destination.field === 'item'
    );
    expect(itemEdges).toHaveLength(2);
    expect(itemEdges.map((e) => e.source.node_id).sort()).toEqual(['control_net_A', 'control_net_B']);

    expect(edgesTo(graph, 'denoise_latents', 'control')).toHaveLength(1);
  });
});

describe('addControlLayers — unsupported kind rejected', () => {
  it('rejects a t2i_adapter layer on flux, which runs another kind', () => {
    expect(() =>
      run({
        base: 'flux',
        layers: [layer({ id: 'X', kind: 't2i_adapter', model: model('flux', 't2i_adapter') })],
      })
    ).toThrow(/switch_adapter_kind/);
  });

  it('rejects a mixed set containing an unsupported layer', () => {
    expect(() =>
      run({
        base: 'flux',
        layers: [
          layer({ id: 'skip', kind: 't2i_adapter', model: model('flux', 't2i_adapter') }),
          layer({ id: 'keep', kind: 'controlnet', model: model('flux') }),
        ],
      })
    ).toThrow(/switch_adapter_kind/);
  });

  it('rejects a graph input whose resolved model has an incompatible base', () => {
    expect(() => run({ base: 'sd-1', layers: [layer({ model: model('sdxl') })] })).toThrow(/incompatible_base/);
  });

  it('rejects malformed numeric adapter values at the graph boundary', () => {
    expect(() => run({ base: 'sd-1', layers: [layer({ weight: Number.NaN })] })).toThrow(/invalid_adapter_values/);
  });
});
