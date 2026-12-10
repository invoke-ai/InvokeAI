import { describe, expect, it } from 'vitest';

import {
  canRedownloadModel,
  EDITABLE_MODEL_FORMATS,
  getModelSourceHref,
  getModelFormatLabel,
  getModelTypeLabel,
  getModelVariantLabel,
  getVariantOptionsFor,
  getUnrecordedModelFact,
} from './taxonomy';

describe('label fallbacks', () => {
  it('title-cases unknown open-union values', () => {
    expect(getModelTypeLabel('some_new_type')).toBe('Some New Type');
    expect(getModelFormatLabel('some_new-format')).toBe('Some New Format');
  });

  it('prefers curated labels for known values', () => {
    expect(getModelTypeLabel('lora')).toBe('LoRA');
    expect(getModelTypeLabel('qwen3_vl_encoder')).toBe('Qwen3 VL Encoder');
    expect(getModelTypeLabel('qwen3_vl_vision_tower')).toBe('Qwen3 VL Vision Tower');
    expect(getModelTypeLabel('gemma2_encoder')).toBe('Gemma 2 Encoder');
    expect(getModelTypeLabel('pid_decoder')).toBe('PiD Decoder');
    expect(getModelFormatLabel('gguf_quantized')).toBe('GGUF');
    expect(getModelFormatLabel('sdnq_quantized')).toBe('SDNQ');
  });
});

describe('variant options', () => {
  it('offers main-model variants keyed by base', () => {
    expect(getVariantOptionsFor('sd-1', 'main')).toEqual(['normal', 'inpaint']);
    expect(getVariantOptionsFor('sd-2', 'main')).toEqual(['normal', 'inpaint', 'depth']);
    expect(getVariantOptionsFor('flux', 'main')).toEqual(['schnell', 'dev', 'dev_fill']);
    expect(getVariantOptionsFor('wan', 'main')).toEqual(['t2v_a14b', 'i2v_a14b', 'ti2v_5b']);
    expect(getVariantOptionsFor('minimax-h3', 'main')).toEqual(['fl2va', 'ref2va']);
  });

  it('offers LoRA variants where the LoRA size decides which mains it fits', () => {
    expect(getVariantOptionsFor('wan', 'lora')).toEqual(['a14b', '5b']);
    expect(getVariantOptionsFor('sd-3', 'lora')).toEqual(['sd3_medium', 'sd3_large']);
    expect(getVariantOptionsFor('sd-3', 'main')).toEqual(['sd3_medium', 'sd3_large']);
    expect(getVariantOptionsFor('sdxl', 'lora')).toEqual([]);
  });

  it('offers per-type variants for encoder-style types regardless of base', () => {
    expect(getVariantOptionsFor('any', 'clip_embed')).toEqual(['large', 'gigantic']);
    expect(getVariantOptionsFor('flux2', 'qwen3_encoder')).toEqual(['qwen3_4b', 'qwen3_8b', 'qwen3_06b']);
  });

  it('offers both Qwen3.5 sizes, which condition different architectures', () => {
    expect(getVariantOptionsFor('any', 'qwen3_5_encoder')).toEqual(['qwen3_5_4b', 'qwen3_5_9b']);
    expect(getModelVariantLabel('qwen3_5_9b')).toBe('Qwen3.5 9B (MOSS-Image)');
  });

  it('offers both Qwen3-VL sizes, because the field is required on the config', () => {
    expect(getVariantOptionsFor('any', 'qwen3_vl_encoder')).toEqual(['qwen3_vl_4b', 'qwen3_vl_8b']);
    expect(getModelVariantLabel('qwen3_vl_8b')).toBe('Qwen3-VL 8B (Ideogram 4, Qwen-Image-2.1)');
    expect(getVariantOptionsFor('minimax-h3', 'qwen3_vl_encoder')).toEqual([]);
    expect(getVariantOptionsFor('any', 'qwen3_vl_vision_tower')).toEqual(['qwen3_vl_4b', 'qwen3_vl_8b']);
  });

  it('returns empty for pairs with no variant concept, enabling free text', () => {
    expect(getVariantOptionsFor('sdxl', 'vae')).toEqual([]);
    expect(getVariantOptionsFor('unknown', 'main')).toEqual([]);
  });

  it('labels known variants and title-cases unknown ones', () => {
    expect(getModelVariantLabel('dev_fill')).toBe('FLUX Dev - Fill');
    expect(getModelVariantLabel('fl2va')).toBe('MiniMax H3 FL2VA');
    expect(getModelVariantLabel('ref2va')).toBe('MiniMax H3 Ref2VA');
    expect(getModelVariantLabel('some_new_variant')).toBe('Some New Variant');
  });

  it('keeps unknown and external_api out of the assignable formats', () => {
    expect(EDITABLE_MODEL_FORMATS).not.toContain('unknown');
    expect(EDITABLE_MODEL_FORMATS).not.toContain('external_api');
    expect(EDITABLE_MODEL_FORMATS).toContain('checkpoint');
    expect(EDITABLE_MODEL_FORMATS).toContain('diffusers');
  });
});

describe('getModelSourceHref', () => {
  it('links http(s) sources directly and repo ids to their HuggingFace page', () => {
    expect(getModelSourceHref('https://civitai.com/api/download/models/1', 'url')).toBe(
      'https://civitai.com/api/download/models/1'
    );
    expect(getModelSourceHref('owner/repo', 'hf_repo_id')).toBe('https://huggingface.co/owner/repo');
    expect(getModelSourceHref('owner/repo:fp16:path/x.safetensors', 'hf_repo_id')).toBe(
      'https://huggingface.co/owner/repo'
    );
  });

  it('returns null for local paths and unlinkable sources', () => {
    expect(getModelSourceHref('/models/x.safetensors', 'path')).toBeNull();
    expect(getModelSourceHref('C:\\models\\x.safetensors', 'path')).toBeNull();
    expect(getModelSourceHref('some-name', 'unknown')).toBeNull();
  });
});

describe('canRedownloadModel', () => {
  it('allows URL and HuggingFace repo-id sources and rejects local or empty sources', () => {
    expect(canRedownloadModel({ source: 'https://civitai.com/api/download/models/1', source_type: 'url' })).toBe(true);
    expect(canRedownloadModel({ source: 'owner/repo::model.safetensors', source_type: 'hf_repo_id' })).toBe(true);
    expect(canRedownloadModel({ source: '/models/x.safetensors', source_type: 'path' })).toBe(false);
    expect(canRedownloadModel({ source: '   ', source_type: 'hf_repo_id' })).toBe(false);
  });
});

describe('getUnrecordedModelFact', () => {
  const fact = (model: Partial<Parameters<typeof getUnrecordedModelFact>[0]>) =>
    getUnrecordedModelFact({ base: 'any', type: 'main', ...model } as Parameters<typeof getUnrecordedModelFact>[0]);

  it('flags Anima ControlNets whose adapter channels were never recorded', () => {
    expect(fact({ base: 'anima', cond_in_channels: null, type: 'controlnet' })).toBe('adapter_type');
    expect(fact({ base: 'anima', type: 'controlnet' })).toBe('adapter_type');
    expect(fact({ base: 'anima', cond_in_channels: 3, type: 'controlnet' })).toBeNull();
    expect(fact({ base: 'anima', cond_in_channels: 4, type: 'controlnet' })).toBeNull();
    expect(fact({ base: 'sdxl', cond_in_channels: null, type: 'controlnet' })).toBeNull();
  });

  it('flags upscalers whose native scale was never recorded', () => {
    expect(fact({ scale: null, type: 'spandrel_image_to_image' })).toBe('native_scale');
    expect(fact({ type: 'spandrel_image_to_image' })).toBe('native_scale');
    expect(fact({ scale: 1, type: 'spandrel_image_to_image' })).toBeNull();
    expect(fact({ scale: null, type: 'main' })).toBeNull();
  });
});
