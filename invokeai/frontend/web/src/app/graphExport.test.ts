import type { BackendGraphContract, BackendInvocationContract } from '@features/generation/contracts';

import { generateGraphCases, satisfiedSettingsFor } from '@features/generation/core/graphCoverage.testing';
import { withArchitectureCapabilities } from '@features/models/architectures';
import { architectureCapabilitiesFixture } from '@features/models/core/architectureCapabilities.testing';
import { describe, expect, it } from 'vitest';

import { exportGraphs, GraphExportRequestError, type GraphExportCaseResult } from './graphExport';

const model = (key: string, base: string, type: string, extra: Record<string, unknown> = {}) => ({
  base,
  hash: `blake3:${key}`,
  key,
  name: `${key} name`,
  type,
  ...extra,
});

const MODELS = [
  model('sdxl', 'sdxl', 'main', { format: 'diffusers', variant: 'normal' }),
  model('sdxl-lora', 'sdxl', 'lora', { format: 'lycoris' }),
  model('sdxl-canny', 'sdxl', 'controlnet', { format: 'diffusers' }),
  model('sdxl-ip-adapter', 'sdxl', 'ip_adapter', { format: 'invokeai' }),
  model('z-image-gguf', 'z-image', 'main', { format: 'gguf_quantized' }),
  model('qwen3-06b', 'any', 'qwen3_encoder', { format: 'checkpoint', variant: 'qwen3_06b' }),
  model('qwen3-4b', 'any', 'qwen3_encoder', { format: 'checkpoint', variant: 'qwen3_4b' }),
  model('qwen3-8b', 'any', 'qwen3_encoder', { format: 'checkpoint', variant: 'qwen3_8b' }),
  model('qwen3-4b-gguf', 'any', 'qwen3_encoder', { format: 'gguf_quantized', variant: 'qwen3_4b' }),
  model('sdxl-vae', 'sdxl', 'vae', { format: 'diffusers' }),
  model('flux-vae', 'flux', 'vae', { format: 'checkpoint' }),
];

const sdxlCase = (id: string, overrides: Record<string, unknown> = {}) => ({
  height: 832,
  id,
  mode: 'txt2img',
  model_key: 'sdxl',
  negative_prompt: 'blurry',
  positive_prompt: 'a lighthouse at dusk',
  seed: 4242,
  steps: 12,
  width: 1216,
  ...overrides,
});

const reference = (imageName: string, width = 1024, height = 1024) => ({ height, image_name: imageName, width });

const request = (cases: unknown[], models: unknown[] = MODELS) => ({
  capabilities: architectureCapabilitiesFixture,
  cases,
  models,
  version: 2,
});

const exportOne = (testCase: Record<string, unknown>, models?: unknown[]) => {
  const [result] = exportGraphs(request([testCase], models)).cases;

  if (!result || !('batch' in result)) {
    throw new Error(`expected a batch, got ${JSON.stringify(result)}`);
  }

  return result;
};

const nodesOfType = (graph: BackendGraphContract, type: string): BackendInvocationContract[] =>
  Object.values(graph.nodes).filter((node) => node.type === type);

const errorOf = (result: GraphExportCaseResult | undefined): string =>
  result && 'error' in result ? result.error : '';

describe('graph export', () => {
  it('sends the case through Generate: seed and prompts as batch data, size and steps in the graph', () => {
    const { batch, id } = exportOne(sdxlCase('sdxl-t2i', { loras: [{ key: 'sdxl-lora', weight: 0.65 }] }));
    const { graph } = batch;
    const noise = nodesOfType(graph, 'noise')[0];
    const denoise = graph.nodes.denoise_latents;

    expect(id).toBe('sdxl-t2i');
    expect(batch.data).toEqual([
      [
        { field_name: 'value', items: [4242], node_path: 'seed' },
        { field_name: 'value', items: ['a lighthouse at dusk'], node_path: 'positive_prompt' },
        { field_name: 'value', items: ['blurry'], node_path: 'negative_prompt' },
      ],
    ]);
    expect(batch.data[0]?.map((datum) => graph.nodes[datum.node_path]?.type)).toEqual(['integer', 'string', 'string']);
    expect(batch).toMatchObject({ destination: 'gallery', origin: 'graphs-export:sdxl-t2i' });
    expect(graph.id).toBe('sdxl-t2i');
    expect([noise?.width, noise?.height, denoise?.steps]).toEqual([1216, 832, 12]);
    expect(
      nodesOfType(graph, 'lora_selector').map((node) => [(node.lora as { key: string }).key, node.weight])
    ).toEqual([['sdxl-lora', 0.65]]);
  });

  it('adds SDXL reference images as full-strength IP-Adapter references with the installed adapter', () => {
    const { graph } = exportOne(
      sdxlCase('sdxl-refs', { reference_images: [reference('first.png'), reference('second.png')] })
    ).batch;

    expect(nodesOfType(graph, 'ip_adapter')).toMatchObject(
      ['first.png', 'second.png'].map((imageName) => ({
        begin_step_percent: 0,
        clip_vision_model: 'ViT-H',
        end_step_percent: 1,
        image: { image_name: imageName },
        ip_adapter_model: { base: 'sdxl', key: 'sdxl-ip-adapter' },
        method: 'full',
        weight: 1,
      }))
    );
  });

  it('sizes a Qwen Image Edit reference by its own dimensions, whatever the output shape', () => {
    const models = [...MODELS, model('qwen-edit', 'qwen-image', 'main', { format: 'diffusers', variant: 'edit' })];
    const modes = [{ mode: 'txt2img' }, { init_image: { image_name: 'init.png', strength: 0.5 }, mode: 'img2img' }];
    const outputs = [
      { height: 1024, width: 1024 },
      { height: 1024, width: 768 },
    ];
    const encodedSizes = modes.flatMap((mode) =>
      outputs.map((output) => {
        const { graph } = exportOne(
          sdxlCase('qwen-edit', {
            ...mode,
            ...output,
            model_key: 'qwen-edit',
            reference_images: [reference('photo.png', 4032, 3024)],
          }),
          models
        ).batch;
        const encoderId = graph.edges.find(({ destination }) => destination.field === 'reference_latents')?.source
          .node_id;
        const encoder = graph.nodes[encoderId ?? ''];

        return [encoder?.width, encoder?.height];
      })
    );

    expect(encodedSizes).toEqual(Array(4).fill([1184, 896]));
  });

  it('sends img2img through Canvas with the uploaded image and strength', () => {
    const { graph } = exportOne(
      sdxlCase('sdxl-i2i', { init_image: { image_name: 'init.png', strength: 0.3 }, mode: 'img2img' })
    ).batch;

    expect(nodesOfType(graph, 'i2l').map((node) => node.image)).toEqual([{ image_name: 'init.png' }]);
    expect(graph.nodes.denoise_latents?.denoising_start).toBeCloseTo(0.7);
    expect(nodesOfType(graph, 'core_metadata')[0]).toMatchObject({ generation_mode: 'sdxl_img2img', strength: 0.3 });
  });

  it('adds each control entry as a Canvas control layer feeding the denoiser', () => {
    const { graph } = exportOne(
      sdxlCase('sdxl-control', {
        control: [{ begin: 0.1, end: 0.6, image_name: 'canny.png', model_key: 'sdxl-canny', weight: 0.9 }],
        mode: 'controlnet',
      })
    ).batch;
    const [controlNet] = nodesOfType(graph, 'controlnet');

    expect(controlNet).toMatchObject({
      begin_step_percent: 0.1,
      control_model: { key: 'sdxl-canny' },
      control_weight: 0.9,
      end_step_percent: 0.6,
      image: { image_name: 'canny.png' },
    });
    expect(graph.edges).toContainEqual({
      destination: { field: 'control', node_id: 'denoise_latents' },
      source: { field: 'collection', node_id: 'control_net_collector' },
    });
  });

  it('takes the default component the way Generate does: not while its files are missing', () => {
    const zImage = { ...sdxlCase('z-image'), model_key: 'z-image-gguf' };
    const withDefault = (flagged: boolean, missingFirst = false) => {
      const models = MODELS.map((entry) =>
        entry.key === 'z-image-gguf'
          ? { ...entry, default_settings: { components: { qwen3_encoder: 'qwen3-4b-gguf' } } }
          : entry.key === 'qwen3-4b-gguf'
            ? { ...entry, ...(flagged ? { is_missing: true } : {}) }
            : entry
      );
      const missing = models.find((entry) => entry.key === 'qwen3-4b-gguf')!;

      return missingFirst ? [missing, ...models.filter((entry) => entry !== missing)] : models;
    };

    expect(exportOne(zImage, withDefault(false)).components.qwen3EncoderModel).toBe('qwen3-4b-gguf');
    // Whichever comes first in the catalog, the required-slot fallback skips the missing encoder too.
    expect(exportOne(zImage, withDefault(true)).components.qwen3EncoderModel).toBe('qwen3-4b');
    expect(exportOne(zImage, withDefault(true, true)).components.qwen3EncoderModel).toBe('qwen3-4b');
  });

  // The working-memory planner sizes the decode by this pick: the first that fits, in the order the models are listed.
  it.each([
    ['a-vae', 'z-vae'],
    ['z-vae', 'a-vae'],
  ])('fills a tied VAE name with %s, listed before %s', (first, second) => {
    const vae = (key: string) => model(key, 'flux2', 'vae', { format: 'diffusers', name: 'AE' });
    const { batch } = exportOne(sdxlCase('klein', { model_key: 'klein', negative_prompt: '' }), [
      model('klein', 'flux2', 'main', { format: 'gguf_quantized', variant: 'klein_4b' }),
      model('qwen3-4b', 'any', 'qwen3_encoder', { format: 'checkpoint', variant: 'qwen3_4b' }),
      vae(first),
      vae(second),
    ]);
    const [loader] = nodesOfType(batch.graph, 'flux2_klein_model_loader');

    expect(loader?.vae_model).toMatchObject({ key: first });
  });

  it('fills required components from the installed models and keeps explicit picks', () => {
    const zImage = { ...sdxlCase('z-image'), model_key: 'z-image-gguf' };

    // The 0.6B encoder is listed first but Z-Image cannot use it.
    expect(exportOne(zImage).components).toEqual({ qwen3EncoderModel: 'qwen3-4b', vae: 'flux-vae' });
    expect(exportOne({ ...zImage, components: { qwen3EncoderModel: 'qwen3-4b-gguf' } }).components).toEqual({
      qwen3EncoderModel: 'qwen3-4b-gguf',
      vae: 'flux-vae',
    });
  });

  it('rejects a Vision Tower beside a safetensors encoder whatever order the picks are listed in', () => {
    // The model's default components set a GGUF encoder and its tower; the case asks for a safetensors encoder.
    const krea2Models = [
      ...MODELS,
      model('k2-gguf', 'krea-2', 'main', {
        default_settings: { components: { qwen3_vl_encoder: 'k2-encoder-gguf', qwen3_vl_vision_tower: 'k2-mmproj' } },
        format: 'gguf_quantized',
        variant: 'krea2_base',
      }),
      model('k2-encoder-gguf', 'any', 'qwen3_vl_encoder', { format: 'gguf_quantized', variant: 'qwen3_vl_4b' }),
      model('k2-encoder-st', 'any', 'qwen3_vl_encoder', { format: 'checkpoint', variant: 'qwen3_vl_4b' }),
      model('k2-mmproj', 'any', 'qwen3_vl_vision_tower', { format: 'gguf_quantized', variant: 'qwen3_vl_4b' }),
      model('k2-vae', 'qwen-image', 'vae', { format: 'checkpoint' }),
    ];
    const exportWith = (components: Record<string, string>) =>
      exportGraphs(request([sdxlCase('k2', { components, model_key: 'k2-gguf' })], krea2Models)).cases[0];
    const encoderFirst = { qwen3VLEncoderModel: 'k2-encoder-st', qwen3VLVisionTowerModel: 'k2-mmproj', vae: 'k2-vae' };
    const towerFirst = { qwen3VLVisionTowerModel: 'k2-mmproj', qwen3VLEncoderModel: 'k2-encoder-st', vae: 'k2-vae' };

    expect(errorOf(exportWith(encoderFirst))).toMatch(/Unknown component slot .{1,4}qwen3VLVisionTowerModel/);
    expect(errorOf(exportWith(towerFirst))).toMatch(/Unknown component slot .{1,4}qwen3VLVisionTowerModel/);
  });

  it('drops an inherited Vision Tower whose slot an encoder override closes', () => {
    const krea2Models = [
      ...MODELS,
      model('k2-gguf', 'krea-2', 'main', {
        default_settings: { components: { qwen3_vl_encoder: 'k2-encoder-gguf', qwen3_vl_vision_tower: 'k2-mmproj' } },
        format: 'gguf_quantized',
        variant: 'krea2_base',
      }),
      model('k2-encoder-gguf', 'any', 'qwen3_vl_encoder', { format: 'gguf_quantized', variant: 'qwen3_vl_4b' }),
      model('k2-encoder-st', 'any', 'qwen3_vl_encoder', { format: 'checkpoint', variant: 'qwen3_vl_4b' }),
      model('k2-mmproj', 'any', 'qwen3_vl_vision_tower', { format: 'gguf_quantized', variant: 'qwen3_vl_4b' }),
      model('k2-vae', 'qwen-image', 'vae', { format: 'checkpoint' }),
    ];
    const { batch, components } = exportOne(
      sdxlCase('k2', { components: { qwen3VLEncoderModel: 'k2-encoder-st', vae: 'k2-vae' }, model_key: 'k2-gguf' }),
      krea2Models
    );

    expect(components).toEqual({ qwen3VLEncoderModel: 'k2-encoder-st', vae: 'k2-vae' });
    expect(batch.graph.nodes.model_loader?.qwen3_vl_vision_tower_model).toBeUndefined();
  });

  it.each(generateGraphCases)('compiles $label from exactly the components it needs', ({ base, shape }) => {
    const {
      filled,
      model: main,
      settings,
    } = withArchitectureCapabilities(architectureCapabilitiesFixture, () => satisfiedSettingsFor(base, shape));
    const components = Object.fromEntries(filled.map((key) => [key, (settings[key] as { key: string }).key]));
    const testCase = sdxlCase(base, { height: settings.height, model_key: main.key, width: settings.width });

    expect(exportOne(testCase, [main, ...filled.map((key) => settings[key])]).components).toEqual(components);
  });

  it('reports unknown names per case, with the valid choices, and still exports the other cases', () => {
    const response = exportGraphs(
      request([
        sdxlCase('unknown-setting', { settings: { cfgscale: 3 } }),
        sdxlCase('unknown-slot', { components: { t5EncoderModel: 'qwen3-4b' }, model_key: 'z-image-gguf' }),
        sdxlCase('unknown-component', { components: { vae: 'missing-vae' }, model_key: 'z-image-gguf' }),
        sdxlCase('unknown-model', { model_key: 'missing' }),
        sdxlCase('unknown-lora', { loras: [{ key: 'missing-lora', weight: 1 }] }),
        sdxlCase('unknown-control', {
          control: [{ begin: 0, end: 1, image_name: 'canny.png', model_key: 'sdxl-lora', weight: 1 }],
          mode: 'controlnet',
        }),
        sdxlCase('ok'),
      ])
    );
    const errors = Object.fromEntries(response.cases.map((result) => [result.id, errorOf(result)]));

    expect(errors['unknown-setting']).toMatch(/^Unknown settings key "cfgscale"\. Valid keys: .*\bcfgScale\b/);
    expect(errors['unknown-slot']).toMatch(
      /^Unknown component slot "t5EncoderModel" .* Valid slots: .*qwen3EncoderModel, vae/
    );
    expect(errors['unknown-component']).toBe(
      'components.vae: model key "missing-vae" is not installed. Choices: flux-vae.'
    );
    expect(errors['unknown-model']).toBe(
      'model_key "missing" is not a selectable main model. Choices: sdxl, z-image-gguf.'
    );
    expect(errors['unknown-lora']).toMatch(/^loras\[0\]: "missing-lora" .* Choices: sdxl-lora\.$/);
    expect(errors['unknown-control']).toMatch(/^control\[0\]: "sdxl-lora" cannot drive .* Choices: sdxl-canny\.$/);
    expect(response.cases.find((result) => result.id === 'ok')).toHaveProperty('batch');
  });

  it('refuses a case that names a model whose files are gone like one that is not installed', () => {
    const models = MODELS.map((entry) =>
      entry.key === 'sdxl' || entry.key === 'sdxl-lora' ? { ...entry, is_missing: true } : entry
    );
    const [mainGone] = exportGraphs(request([sdxlCase('main-gone')], models)).cases;
    const [loraGone] = exportGraphs(
      request(
        [sdxlCase('lora-gone', { loras: [{ key: 'sdxl-lora', weight: 1 }] })],
        MODELS.map((entry) => (entry.key === 'sdxl-lora' ? { ...entry, is_missing: true } : entry))
      )
    ).cases;

    expect(errorOf(mainGone!)).toBe('model_key "sdxl" is not a selectable main model. Choices: z-image-gguf.');
    expect(errorOf(loraGone!)).toContain('"sdxl-lora" is not an installed LoRA');
  });

  it('exports identical requests identically, with stable node ids', () => {
    const cases = [
      sdxlCase('t2i', { loras: [{ key: 'sdxl-lora', weight: 1 }], reference_images: [reference('reference.png')] }),
      sdxlCase('i2i', { init_image: { image_name: 'init.png', strength: 0.5 }, mode: 'img2img' }),
      { ...sdxlCase('z-image'), model_key: 'z-image-gguf' },
    ];
    const first = exportGraphs(request(cases));
    const nodeIds = first.cases.flatMap((result) => ('batch' in result ? Object.keys(result.batch.graph.nodes) : []));

    expect(exportGraphs(request(cases))).toEqual(first);
    expect(nodeIds.filter((id) => /_[a-z0-9]{7,9}_[a-z0-9]{4,6}$/.test(id))).toEqual([]);
  });

  it('rejects a version 1 request with instructions for migrating filename-only references', () => {
    const legacy = request([sdxlCase('legacy', { reference_images: ['photo.png'] })]);

    expect(() => exportGraphs({ ...legacy, version: 1 })).toThrow(
      /version 1.*version 2.*reference_images.*image_name.*width.*height/
    );
  });

  it.each([
    ['a non-object request', []],
    ['another version', { ...request([]), version: 3 }],
    ['models that are not model configs', request([], [{ key: 'only-a-key' }])],
    ['cases without ids', request([{ mode: 'txt2img' }])],
    ['duplicate case ids', request([sdxlCase('same'), sdxlCase('same')])],
  ])('rejects %s as a malformed request', (_label, malformed) => {
    expect(() => exportGraphs(malformed)).toThrow(GraphExportRequestError);
  });
});
