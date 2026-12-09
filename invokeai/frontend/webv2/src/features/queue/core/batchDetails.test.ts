import { describe, expect, it } from 'vitest';

import { describeItemVariations, describeWorkflowInputs, extractBatchSettings } from './batchDetails';

const prompt = (value: string) => ({ fieldName: 'value', nodePath: 'positive_prompt', value });
const seed = (value: number) => ({ fieldName: 'value', nodePath: 'seed', value });

describe('extractBatchSettings', () => {
  it('reads the core_metadata node, whatever its id, and leaves out what it does not record', () => {
    const graph = {
      nodes: {
        core_metadata_lx2k_ab12: {
          cfg_scale: 6,
          height: 1280,
          id: 'core_metadata_lx2k_ab12',
          loras: [{ model: { key: 'a' } }, { model: { key: 'b' } }],
          model: { base: 'sdxl', key: 'jxl', name: 'Juggernaut XL', type: 'main' },
          scheduler: 'dpmpp_2m',
          steps: 30,
          type: 'core_metadata',
          width: 1024,
        },
        flux_meta: { guidance: 3.5, id: 'flux_meta', type: 'core_metadata' },
        seed: { id: 'seed', type: 'integer', value: 1 },
      },
    };

    expect(extractBatchSettings(graph)).toEqual({
      cfgScale: 6,
      height: 1280,
      loraCount: 2,
      model: 'Juggernaut XL',
      scheduler: 'dpmpp_2m',
      steps: 30,
      width: 1024,
    });
    expect(extractBatchSettings({ nodes: { meta: { guidance: 3.5, id: 'meta', type: 'core_metadata' } } })).toEqual({
      cfgScale: 3.5,
    });
    expect(extractBatchSettings({})).toBeNull();
  });
});

describe('describeItemVariations', () => {
  it('names only the words of a prompt that differ, and the seed apart', () => {
    const items = ['a sailor', 'a nun', 'a child', 'a chef'].map((subject, index) => ({
      fieldValues: [prompt(`portrait of ${subject}, studio light, 85mm`), seed(100 + index)],
    }));

    expect(
      describeItemVariations(items, [
        { distinct: 5, fieldName: 'value', nodePath: 'positive_prompt' },
        { distinct: 2, fieldName: 'value', nodePath: 'seed' },
      ])
    ).toEqual([
      { label: 'sailor', seed: 100 },
      { label: 'nun', seed: 101 },
      { label: 'child', seed: 102 },
      { label: 'chef', seed: 103 },
    ]);
  });

  it('finds what varies from the items themselves when the server recorded no variations', () => {
    const items = [
      { fieldValues: [prompt('a fox'), { fieldName: 'steps', nodePath: 'denoise', value: 20 }, seed(1)] },
      { fieldValues: [prompt('a fox'), { fieldName: 'steps', nodePath: 'denoise', value: 30 }, seed(2)] },
    ];

    expect(describeItemVariations(items, null)).toEqual([
      { label: '20', seed: 1 },
      { label: '30', seed: 2 },
    ]);
  });
});

describe('describeWorkflowInputs', () => {
  it('names each input by its node and field labels, falling back to their ids', () => {
    const workflow = {
      nodes: [{ data: { inputs: { scale: { label: '', name: 'scale' } }, label: 'Upscale' }, id: 'upscale_scale' }],
    };

    expect(
      describeWorkflowInputs(
        [
          { fieldName: 'scale', nodePath: 'upscale_scale', value: 4 },
          { fieldName: 'size', nodePath: 'tiles', value: 1024 },
        ],
        workflow
      )
    ).toEqual([
      { field: 'scale', node: 'Upscale', value: '4' },
      { field: 'size', node: 'tiles', value: '1024' },
    ]);
  });
});
