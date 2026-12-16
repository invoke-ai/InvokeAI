import type { TFunction } from 'i18next';

import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import {
  canvasRecordCases,
  compileCanvasRecordCase,
  compileGenerateRecordCase,
  generateRecordCases,
} from '@workbench/image-actions/imageRecordCases.testing';
import { isRuntimeValue, recordOf } from '@workbench/image-actions/recallContract.testing';
import { videoRecordCases } from '@workbench/image-actions/videoRecordCases.testing';
import i18n from 'i18next';
import { beforeAll, describe, expect, it } from 'vitest';

import { parsePreviewMetadata } from './previewMetadata';

const englishCatalog = Object.values(
  import.meta.glob('../../../../public/locales/en.json', { eager: true, import: 'default' })
)[0] as Record<string, unknown>;
const instance = i18n.createInstance();
const t = instance.t.bind(instance) as TFunction;

beforeAll(async () => {
  await instance.init({
    initAsync: false,
    interpolation: { escapeValue: false },
    lng: 'en',
    resources: { en: { translation: englishCatalog } },
  });
});

seedArchitectureCapabilities();

const image = { kind: 'image', t } as const;
const video = { kind: 'video', t } as const;
const values = (entries: ReturnType<typeof parsePreviewMetadata>) =>
  Object.fromEntries(entries.map((entry) => [entry.key, entry.value]));

describe('parsePreviewMetadata', () => {
  it('parses the common generate metadata shape under localized labels', () => {
    const entries = parsePreviewMetadata(
      {
        cfg_scale: 7.5,
        clip_skip: 1,
        height: 1024,
        model: { key: 'abc123', name: 'Dreamshaper XL' },
        negative_prompt: 'blurry',
        positive_prompt: 'a lighthouse at dusk',
        scheduler: 'euler',
        seed: 1234567,
        steps: 30,
        width: 768,
      },
      image
    );

    expect(values(entries)).toEqual({
      cfgScale: '7.5',
      clipSkip: '1',
      model: 'Dreamshaper XL',
      negativePrompt: 'blurry',
      positivePrompt: 'a lighthouse at dusk',
      scheduler: 'euler',
      seed: '1234567',
      size: '768 x 1024',
      steps: '30',
    });
    expect(entries.map((entry) => entry.label)).toEqual([
      'Prompt',
      'Negative Prompt',
      'Model',
      'Seed',
      'Steps',
      'CFG Scale',
      'Scheduler',
      'CLIP Skip',
      'Size',
    ]);
    expect(entries.find((entry) => entry.key === 'positivePrompt')?.isMultiline).toBe(true);
  });

  it('skips missing and malformed fields instead of throwing', () => {
    const entries = parsePreviewMetadata(
      {
        cfg_scale: 'not-a-number',
        model: 'not-a-record',
        negative_prompt: null,
        positive_prompt: '',
        seed: Number.NaN,
        width: 512,
      },
      image
    );

    expect(entries).toEqual([]);
  });

  it('names the model from a pre-identifier record, or by its key when no name was recorded', () => {
    expect(values(parsePreviewMetadata({ model: { base_model: 'sd-1', model_name: 'Old Model' } }, image))).toEqual({
      model: 'Old Model',
    });
    expect(parsePreviewMetadata({ model: { key: 'abc123' } }, image)).toEqual([
      { key: 'model', label: 'Model', value: 'abc123' },
    ]);
  });

  it('shows the guidance a record stores without a CFG scale, whatever the model', () => {
    expect(parsePreviewMetadata({ guidance: 3.5, model: { name: 'Unknown' } }, image)).toContainEqual({
      key: 'guidance',
      label: 'Guidance',
      value: '3.5',
    });
    expect(values(parsePreviewMetadata({ cfg_scale: 1, guidance: 3.5 }, image))).toEqual({ cfgScale: '1' });
  });

  it('parses video rows: frames and FPS instead of the image-only fields', () => {
    const entries = parsePreviewMetadata(
      {
        cfg_scale: 5,
        clip_skip: 2,
        fps: 16,
        guidance: 3,
        height: 720,
        model: { base: 'wan', key: 'wan-key', name: 'Wan 2.2 T2V', type: 'main' },
        negative_prompt: 'blurry',
        num_frames: 81,
        positive_prompt: 'a red fox',
        scheduler: 'euler',
        seed: 7,
        steps: 30,
        width: 1280,
      },
      video
    );

    expect(values(entries)).toEqual({
      cfgScale: '5',
      fps: '16',
      frames: '81',
      model: 'Wan 2.2 T2V',
      negativePrompt: 'blurry',
      positivePrompt: 'a red fox',
      seed: '7',
      size: '1280 x 720',
      steps: '30',
    });
    expect(entries.find((entry) => entry.key === 'frames')?.label).toBe('Frames');
    expect(entries.find((entry) => entry.key === 'fps')?.label).toBe('FPS');
  });

  it('shows named MiniMax H3 references with their options and skips nameless entries', () => {
    expect(
      parsePreviewMetadata(
        {
          minimax_h3_references: [
            { detail: 'max', image_name: 'guidance.png', kind: 'image' },
            { conditioning: 'video', end_frame: 24, kind: 'video', start_frame: 0, video_name: 'motion.mp4' },
            { conditioning: 'audio', end_frame: 24, kind: 'video', start_frame: 0 },
          ],
        },
        video
      )
    ).toEqual([
      { key: 'minimax_h3_references-0', label: 'References', value: 'guidance.png · max' },
      { key: 'minimax_h3_references-1', label: 'References', value: 'motion.mp4 · video · Frames 0–24' },
    ]);
  });

  it('returns no entries for null metadata', () => {
    expect(parsePreviewMetadata(null, image)).toEqual([]);
    expect(parsePreviewMetadata(null, video)).toEqual([]);
  });

  it('keeps basic rows while omitting extra rows whose labels have not loaded', () => {
    const unavailableLabels = ((key: string) =>
      key.startsWith('widgets.preview.metadataLabels.') ? key : t(key)) as TFunction;
    expect(
      parsePreviewMetadata(
        {
          seed: 17,
          strength: 0.4,
          vae: { name: 'VAE' },
          ideogram4_color_palette: ['green'],
          control_layers: [{ model: { name: 'Depth model' } }],
          canvas_v3_metadata: { document: { stacks: { control: [{ id: 'control', name: 'Depth map' }] } } },
        },
        { kind: 'image', t: unavailableLabels }
      )
    ).toEqual([{ key: 'seed', label: 'Seed', value: '17' }]);
  });
});

it('shows useful controls, authored layers, adapters and family settings with raw records left intact', () => {
  const metadata = {
    strength: 0.4,
    refiner_scheduler: 'euler',
    wan_guidance_scale_low_noise: 2.5,
    ideogram4_color_palette: ['green', 'gold'],
    ref_images: [
      { config: { type: 'ip_adapter', model: { name: 'Style' }, image: { image_name: 'style.png' }, weight: 0.6 } },
      {
        config: { type: 'flux2_reference_image', image: { image_name: 'pose.png' } },
        name: `  Hero pose${' '.repeat(3)}`,
      },
      { config: { type: 'flux2_reference_image', image: { image_name: 'long.png' } }, name: 'x'.repeat(200) },
    ],
    control_layers: [
      { model: { name: 'Edges' }, image: { image_name: 'edges.png' }, type: 'controlnet', weight: 0.75 },
    ],
    canvas_v3_metadata: {
      document: {
        stacks: {
          control: [{ id: 'c', type: 'control', name: 'My edges', adapter: { model: 'control-key', weight: 0.75 } }],
        },
      },
      controlModels: { c: { name: 'Edges' } },
    },
  };
  const entries = parsePreviewMetadata(metadata, image);
  expect(values(entries)).toMatchObject({
    strength: '0.4',
    refiner_scheduler: 'euler',
    wan_guidance_scale_low_noise: '2.5',
    ideogram4_color_palette: 'green, gold',
    'control_layers-0': 'Edges · controlnet · edges.png · Weight 0.75',
    'ref_images-0': 'Style · ip_adapter · style.png · Weight 0.6',
    'ref_images-1': 'Hero pose · flux2_reference_image · pose.png',
    'ref_images-2': `${'x'.repeat(80)} · flux2_reference_image · long.png`,
    canvasLayerCount: '1 layer',
  });
  expect(entries.some((entry) => entry.value.includes('My edges') && entry.value.includes('Edges'))).toBe(true);
  expect(metadata.canvas_v3_metadata.document.stacks.control[0]?.id).toBe('c');
});

it('describes v4 IP-Adapters including model, image, vision, method, weight and schedule', () => {
  const entry = {
    ip_adapter_model: { model_name: 'Portrait', base_model: 'sdxl' },
    image: { image_name: 'portrait.png' },
    clip_vision_model: 'ViT-G',
    method: 'style_precise',
    weight: 0.65,
    begin_step_percent: 0.2,
    end_step_percent: 0.9,
  };
  const parsed = parsePreviewMetadata({ ipAdapters: [entry] }, image);
  expect(parsed).toHaveLength(1);
  expect(parsed[0]?.value).toBe('Portrait · portrait.png · ViT-G · style_precise · Weight 0.65 · Steps 0.2–0.9');
  expect(parsePreviewMetadata({ ref_images: [], ipAdapters: [entry] }, image)).toEqual([]);
});

it.each(['array', 'entities'] as const)(
  'summarizes historical global references in a %s without counting them as Canvas layers',
  (shape) => {
    const reference = {
      id: 'global-style',
      type: 'reference_image',
      name: 'Global style',
      isEnabled: true,
      ipAdapter: {
        type: 'ip_adapter',
        model: { key: 'style', name: 'Historical style', base: 'sdxl', type: 'ip_adapter' },
        image: { image_name: 'style.png', width: 320, height: 200 },
        weight: 0.6,
        method: 'composition',
        clipVisionModel: 'ViT-L',
        beginEndStepPct: [0.1, 0.8],
      },
    };
    const canvas = {
      rasterLayers: [{ id: 'raster', type: 'raster_layer', name: 'Authored raster' }],
      controlLayers: [],
      inpaintMasks: [],
      regionalGuidance: [],
      referenceImages: shape === 'array' ? [reference] : { entities: [reference] },
    };
    const metadata = {
      canvas_v2_metadata: canvas,
      ipAdapters: [{ ip_adapter_model: { name: 'Duplicate alias' }, image: { image_name: 'style.png' }, weight: 0.6 }],
    };
    const parsed = parsePreviewMetadata(metadata, image);
    expect(values(parsed)).toMatchObject({
      'ref_images-0': 'Historical style · ip_adapter · style.png · ViT-L · composition · Weight 0.6 · Steps 0.1–0.8',
      canvasLayerCount: '1 layer',
    });
    expect(parsed.find((entry) => entry.key === 'ref_images-0')?.label).toBe('Reference images');
    expect(parsed.filter((entry) => entry.value.includes('Historical style'))).toHaveLength(1);
    expect(
      parsed.some((entry) => entry.value.includes('Duplicate alias') || entry.value.includes('Global style'))
    ).toBe(false);
    for (const ref_images of [
      [],
      [
        {
          id: 'modern',
          config: {
            type: 'ip_adapter',
            model: { name: 'Modern style' },
            image: { image_name: 'modern.png' },
            weight: 0.4,
          },
        },
      ],
    ]) {
      const modern = parsePreviewMetadata({ ...metadata, ref_images }, image);
      expect(
        modern.some((entry) => entry.value.includes('Historical style') || entry.value.includes('Duplicate alias'))
      ).toBe(false);
      expect(modern.filter((entry) => entry.key.startsWith('ref_images-'))).toHaveLength(ref_images.length);
      expect(values(modern).canvasLayerCount).toBe('1 layer');
    }
  }
);

describe('record rows of newer keys', () => {
  it('names component models, writes booleans as On or Off and lists numbers', () => {
    const rows = values(
      parsePreviewMetadata(
        {
          clip_l_model: { key: 'l', name: 'CLIP L model' },
          color_compensation: true,
          moss_image_uncond_skip_layers: [10, 22],
          tile_controlnet: { key: 'tile', name: 'SDXL Tile', type: 'controlnet' },
          pid_mode: 'fit',
          pid_steps: 6,
          vae_precision: 'fp16',
        },
        image
      )
    );

    expect(rows).toEqual({
      clip_l_model: 'CLIP L model',
      color_compensation: 'On',
      moss_image_uncond_skip_layers: '10, 22',
      pid_mode: 'fit',
      pid_steps: '6',
      tile_controlnet: 'SDXL Tile',
      vae_precision: 'fp16',
    });
  });

  it('shows an explicitly empty MOSS skip-layer list as None, and no row where the record has no list', () => {
    expect(values(parsePreviewMetadata({ moss_image_uncond_skip_layers: [] }, image))).toEqual({
      moss_image_uncond_skip_layers: 'None',
    });
    expect(values(parsePreviewMetadata({ positive_prompt: 'p' }, image))).not.toHaveProperty(
      'moss_image_uncond_skip_layers'
    );
  });

  it('shows the SenseNova Image CFG when recorded', () => {
    const entries = parsePreviewMetadata({ sensenova_img_cfg_scale: 2.5 }, image);

    expect(entries.find((entry) => entry.key === 'sensenova_img_cfg_scale')).toMatchObject({
      label: 'SenseNova Image CFG',
      value: '2.5',
    });
  });

  it('shows the SenseNova timestep shift when recorded', () => {
    const entries = parsePreviewMetadata({ sensenova_timestep_shift: 3 }, image);

    expect(entries.find((entry) => entry.key === 'sensenova_timestep_shift')).toMatchObject({
      label: 'SenseNova timestep shift',
      value: '3',
    });
  });

  it.each([true, false])('shows recorded SenseNova self-correction settings when enabled is %s', (enabled) => {
    const entries = parsePreviewMetadata(
      {
        sensenova_self_correction: enabled,
        sensenova_max_revisions: 4,
        sensenova_critique_token_limit: 8192,
      },
      image
    );

    expect(entries).toEqual([
      {
        key: 'sensenova_self_correction',
        label: 'SenseNova self-correction',
        value: enabled ? 'On' : 'Off',
      },
      {
        key: 'sensenova_max_revisions',
        label: 'SenseNova maximum revisions',
        value: '4',
      },
      {
        key: 'sensenova_critique_token_limit',
        label: 'SenseNova critique token limit',
        value: '8192',
      },
    ]);
  });

  it('omits self-correction settings from older SenseNova records', () => {
    const entries = parsePreviewMetadata({ sensenova_timestep_shift: 3 }, image);

    expect(values(entries)).toEqual({
      sensenova_timestep_shift: '3',
    });
  });

  it('labels the VAE precision as the requested one, since the backend can decode in fp32 regardless', () => {
    const entries = parsePreviewMetadata({ vae_precision: 'fp16' }, image);

    expect(entries.find((entry) => entry.key === 'vae_precision')?.label).toBe('Requested VAE precision');
  });
});

/** Keys of a record the panel shows under another row, or not as one, with the reason. */
const NOT_ROWS: Readonly<Record<string, string>> = {
  canvas_v3_metadata: 'the Canvas document; its layer stacks show as the canvas layer rows',
  controlnets: 'the legacy alias of control_layers, which shows each executed control once',
  guidance: 'shown only for a record without cfg_scale; a record with both leaves open which one drove the run',
  height: 'shown with width as the size row',
  t2iAdapters: 'the legacy alias of control_layers, which shows each executed control once',
  width: 'shown with height as the size row',
};
const ROW_OF: Readonly<Record<string, string>> = {
  cfg_scale: 'cfgScale',
  clip_skip: 'clipSkip',
  negative_prompt: 'negativePrompt',
  positive_prompt: 'positivePrompt',
};
/** Keys whose values are a list: one row per entry, none for an empty list. */
const LISTS = new Set(['control_layers', 'loras', 'ref_images', 'regions']);

describe('image record keys', () => {
  it('shows a row for every key the shared image record cases write, or names why it does not', () => {
    const records = [
      ...generateRecordCases().map((testCase) => ({
        label: testCase.label,
        record: recordOf(compileGenerateRecordCase(testCase), testCase.settings),
      })),
      ...canvasRecordCases().map((testCase) => ({
        label: testCase.label,
        record: recordOf(compileCanvasRecordCase(testCase), testCase.settings),
      })),
    ];
    const failures = new Set<string>();
    const shownKeys = new Set<string>();

    for (const { label, record } of records) {
      const rows = new Set(parsePreviewMetadata(record, image).map((entry) => entry.key));

      for (const [key, value] of Object.entries(record)) {
        shownKeys.add(key);

        const isShown = LISTS.has(key)
          ? Array.isArray(value) && (value.length === 0 || [...rows].some((row) => row.startsWith(`${key}-`)))
          : rows.has(ROW_OF[key] ?? key);

        if (!isShown && !NOT_ROWS[key]) {
          failures.add(
            `\`${key}\` written by \`${label}\` has no row in the preview panel and is not listed as hidden`
          );
        }
      }
    }

    expect([...failures]).toEqual([]);
    // A hidden entry for a key no case writes is stale.
    expect(Object.keys(NOT_ROWS).filter((key) => !shownKeys.has(key))).toEqual([]);
  });
});

const BASE_PASS = "informational: half a two-stage run's canvas, which the size and two-stage rows state";
/** Keys of a video record the panel shows under another row, or not as one, with the reason. */
const VIDEO_NOT_ROWS: Readonly<Record<string, string>> = {
  height: 'shown with width as the size row',
  ltx2_base_height: BASE_PASS,
  ltx2_base_width: BASE_PASS,
  width: 'shown with height as the size row',
};
const VIDEO_ROW_OF: Readonly<Record<string, string>> = {
  cfg_scale: 'cfgScale',
  negative_prompt: 'negativePrompt',
  num_frames: 'frames',
  positive_prompt: 'positivePrompt',
};
const VIDEO_LISTS = new Set(['loras', 'minimax_h3_references']);

describe('video record keys', () => {
  it('shows a row for every key the tuned video record cases write, or names why it does not', () => {
    const failures = new Set<string>();
    const shownKeys = new Set<string>();

    for (const { label, record } of videoRecordCases()) {
      const rows = new Set(parsePreviewMetadata(record, video).map((entry) => entry.key));

      for (const [key, value] of Object.entries(record)) {
        // A stored record holds what the run produced here; the compiled one only names its source.
        if (isRuntimeValue(value)) {
          continue;
        }

        shownKeys.add(key);

        const isShown = VIDEO_LISTS.has(key)
          ? Array.isArray(value) && (value.length === 0 || [...rows].some((row) => row.startsWith(`${key}-`)))
          : rows.has(VIDEO_ROW_OF[key] ?? key);

        if (!isShown && !VIDEO_NOT_ROWS[key]) {
          failures.add(
            `\`${key}\` written by \`${label}\` has no row in the preview panel and is not listed as hidden`
          );
        }
      }
    }

    expect([...failures]).toEqual([]);
    expect(Object.keys(VIDEO_NOT_ROWS).filter((key) => !shownKeys.has(key))).toEqual([]);
  });
});

it('formats CFG schedule arrays cleanly and omits malformed or empty arrays', () => {
  expect(values(parsePreviewMetadata({ cfg_scale: [7, 5.5, 3] }, image))).toEqual({
    cfgScale: '7, 5.5, 3',
  });
  expect(values(parsePreviewMetadata({ guidance: [3.5, 2.5] }, image))).toEqual({
    guidance: '3.5, 2.5',
  });
  expect(values(parsePreviewMetadata({ cfg_scale: [] }, image))).toEqual({});
  expect(values(parsePreviewMetadata({ cfg_scale: [7, 'bad'] }, image))).toEqual({});
  expect(values(parsePreviewMetadata({ cfg_scale: [7, Number.NaN] }, image))).toEqual({});
});
