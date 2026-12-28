import { describe, expect, it } from 'vitest';

import type { ModelConfig } from './types';

import {
  buildExportData,
  dataUrlToFile,
  isImageDataUrl,
  isSafeUrl,
  partitionImportableFields,
  sanitizeFilename,
  validateImportData,
} from './modelSettingsIO';

// 1x1 transparent PNG.
const PNG_DATA_URL =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==';

const model = (overrides: Partial<ModelConfig>): ModelConfig =>
  ({
    base: 'sdxl',
    file_size: 1,
    format: 'checkpoint',
    hash: 'hash',
    key: 'key',
    name: 'Model',
    path: '/models/m.safetensors',
    source: '/models/m.safetensors',
    source_type: 'path',
    type: 'main',
    ...overrides,
  }) as ModelConfig;

describe('sanitizeFilename', () => {
  it('replaces filesystem-unsafe characters with underscores', () => {
    expect(sanitizeFilename('a/b\\c:d*e?f"g<h>i|j')).toBe('a_b_c_d_e_f_g_h_i_j');
    expect(sanitizeFilename('Juggernaut XL v9')).toBe('Juggernaut XL v9');
  });
});

describe('isSafeUrl', () => {
  it('accepts only http(s)', () => {
    expect(isSafeUrl('https://example.com')).toBe(true);
    expect(isSafeUrl('http://example.com')).toBe(true);
    expect(isSafeUrl('javascript:alert(1)')).toBe(false);
    expect(isSafeUrl('file:///etc/passwd')).toBe(false);
  });
});

describe('isImageDataUrl / dataUrlToFile', () => {
  it('accepts base64 image data URLs and rejects everything else', () => {
    expect(isImageDataUrl(PNG_DATA_URL)).toBe(true);
    expect(isImageDataUrl('data:text/html;base64,PGI+')).toBe(false);
    expect(isImageDataUrl('data:image/png,not-base64')).toBe(false);
    expect(isImageDataUrl('https://example.com/x.png')).toBe(false);
  });

  it('decodes a valid data URL into a File and returns null otherwise', () => {
    const file = dataUrlToFile(PNG_DATA_URL, 'cover.png');

    expect(file).toBeInstanceOf(File);
    expect(file?.type).toBe('image/png');
    expect(file?.name).toBe('cover.png');

    expect(dataUrlToFile('not-a-data-url', 'x.png')).toBeNull();
    expect(dataUrlToFile('data:image/png;base64,', 'x.png')).toBeNull();
    expect(dataUrlToFile('data:image/png;base64,!!!not-base64!!!', 'x.png')).toBeNull();
  });
});

describe('buildExportData', () => {
  it('includes only present, non-empty fields', () => {
    expect(buildExportData(model({ description: null, name: '', source_urls: [] }))).toEqual({});

    expect(
      buildExportData(
        model({
          cpu_only: false,
          default_settings: { weight: 0.8 },
          description: 'desc',
          name: 'Named',
          source_url: 'https://example.com',
          source_urls: ['https://example.com/model', 'https://example.com/quantized'],
          trigger_phrases: ['t1'],
        })
      )
    ).toEqual({
      cpu_only: false,
      default_settings: { weight: 0.8 },
      description: 'desc',
      name: 'Named',
      source_url: 'https://example.com',
      source_urls: ['https://example.com/model', 'https://example.com/quantized'],
      trigger_phrases: ['t1'],
    });
  });

  it('never includes the cover image (fetched separately, async)', () => {
    expect(buildExportData(model({ cover_image: 'present', name: 'X' }))).toEqual({ name: 'X' });
  });
});

describe('validateImportData', () => {
  it('accepts an empty object and a fully populated export, rejects non-objects', () => {
    expect(validateImportData({})).toBe(true);
    expect(
      validateImportData({
        cover_image: PNG_DATA_URL,
        cpu_only: true,
        default_settings: { weight: 1 },
        description: 'd',
        name: 'n',
        source_url: 'https://example.com',
        source_urls: ['https://example.com/model'],
        trigger_phrases: ['a', 'b'],
        unknown_field: 'ignored',
      })
    ).toBe(true);
    expect(validateImportData(null)).toBe(false);
    expect(validateImportData([])).toBe(false);
    expect(validateImportData('json')).toBe(false);
  });

  it('rejects wrong field types and unsafe values', () => {
    expect(validateImportData({ name: 42 })).toBe(false);
    expect(validateImportData({ description: {} })).toBe(false);
    expect(validateImportData({ source_url: 'javascript:alert(1)' })).toBe(false);
    expect(validateImportData({ source_url: '' })).toBe(true);
    expect(validateImportData({ source_urls: ['https://example.com', 'javascript:alert(1)'] })).toBe(false);
    expect(validateImportData({ source_urls: 'https://example.com' })).toBe(false);
    expect(validateImportData({ source_urls: ['https:///no-host'] })).toBe(false);
    expect(validateImportData({ source_urls: ['https://example.com/a b'] })).toBe(false);
    expect(validateImportData({ cover_image: 'https://example.com/x.png' })).toBe(false);
    expect(validateImportData({ trigger_phrases: ['ok', 5] })).toBe(false);
    expect(validateImportData({ default_settings: [] })).toBe(false);
    expect(validateImportData({ cpu_only: 'yes' })).toBe(false);
  });
});

describe('partitionImportableFields', () => {
  it('applies fields the target config carries and skips the rest', () => {
    const target = model({ default_settings: null, description: null, trigger_phrases: null });
    const { body, skipped } = partitionImportableFields(
      {
        cpu_only: true,
        default_settings: { steps: 20 },
        name: 'Renamed',
        source_urls: ['https://example.com/model'],
        trigger_phrases: ['x'],
      },
      { ...target, source_urls: [] }
    );

    expect(body).toEqual({
      default_settings: { steps: 20 },
      name: 'Renamed',
      source_urls: ['https://example.com/model'],
      trigger_phrases: ['x'],
    });
    expect(skipped).toEqual(['cpu_only']);
  });

  it('ignores null and undefined import values', () => {
    const { body, skipped } = partitionImportableFields({ description: null, name: undefined }, model({}));

    expect(body).toEqual({});
    expect(skipped).toEqual([]);
  });

  it('imports compatible settings and reports unavailable storage choices inside default_settings', () => {
    const target = model({
      default_settings: null,
      description: null,
      trigger_phrases: null,
      weight_storage_options: ['default', 'dense'],
    });
    const { body, skipped } = partitionImportableFields(
      {
        name: 'Renamed',
        description: 'Kept',
        default_settings: {
          steps: 28,
          cfg_scale: 6.5,
          weight_storage: 'nvfp4',
          fp8_storage: true,
        },
        trigger_phrases: ['first', 'second'],
      },
      target
    );

    expect(body).toEqual({
      name: 'Renamed',
      description: 'Kept',
      default_settings: { steps: 28, cfg_scale: 6.5 },
      trigger_phrases: ['first', 'second'],
    });
    expect(skipped).toEqual(['default_settings.weight_storage', 'default_settings.fp8_storage']);
  });

  it('imports an advertised storage choice and omits only an unavailable paired field', () => {
    const { body, skipped } = partitionImportableFields(
      { default_settings: { weight_storage: 'dense', fp8_storage: true } },
      model({ default_settings: null, weight_storage_options: ['default', 'dense'] })
    );

    expect(body).toEqual({ default_settings: { weight_storage: 'dense' } });
    expect(skipped).toEqual(['default_settings.fp8_storage']);
  });

  it.each([false, true])('ignores the null FP8 shadow from a settings export (FP8 support: %s)', (supported) => {
    const payload = buildExportData(model({ default_settings: { steps: 28, fp8_storage: null } }));

    expect(
      partitionImportableFields(
        payload,
        model({
          default_settings: { weight_storage: supported ? 'fp8_invokeai' : 'dense' },
          weight_storage_options: supported ? ['default', 'fp8_invokeai'] : ['default', 'dense'],
        }),
        supported
      )
    ).toEqual({ body: { default_settings: { steps: 28 }, name: 'Model' }, skipped: [] });
  });

  it('ignores an empty legacy storage pair but retains a standalone selector clear', () => {
    const target = model({
      default_settings: { weight_storage: 'dense' },
      weight_storage_options: ['default', 'dense'],
    });

    expect(
      partitionImportableFields({ default_settings: { weight_storage: null, fp8_storage: null } }, target)
    ).toEqual({ body: {}, skipped: [] });
    expect(partitionImportableFields({ default_settings: { weight_storage: null } }, target)).toEqual({
      body: { default_settings: { weight_storage: null } },
      skipped: [],
    });
  });

  it.each([true, false])(
    'imports an explicit legacy FP8 setting (%s) when the loader supports it without advertising an FP8 selector',
    (fp8_storage) => {
      const { body, skipped } = partitionImportableFields(
        { default_settings: { steps: 28, fp8_storage } },
        model({ default_settings: null, weight_storage_options: ['default', 'dense'] }),
        true
      );

      expect(body).toEqual({ default_settings: { steps: 28, fp8_storage } });
      expect(skipped).toEqual([]);
    }
  );

  it('round trips a real selector-free legacy FP8 export onto a Dense-capable target', () => {
    const payload = buildExportData(
      model({ default_settings: { fp8_storage: true }, weight_storage_options: ['default', 'dense'] })
    );

    expect(payload).toEqual({ default_settings: { fp8_storage: true }, name: 'Model' });
    expect(
      partitionImportableFields(
        payload,
        model({ default_settings: { weight_storage: 'dense' }, weight_storage_options: ['default', 'dense'] }),
        true
      )
    ).toEqual({ body: { default_settings: { fp8_storage: true }, name: 'Model' }, skipped: [] });
  });

  it('strips explicit null from an accepted legacy backup over a supported Dense target', () => {
    expect(
      partitionImportableFields(
        { default_settings: { weight_storage: null, fp8_storage: true } },
        model({ default_settings: { weight_storage: 'dense' }, weight_storage_options: ['default', 'dense'] }),
        true
      )
    ).toEqual({ body: { default_settings: { fp8_storage: true } }, skipped: [] });
  });

  it('skips both values from an explicit-null legacy backup when FP8 is unsupported', () => {
    expect(
      partitionImportableFields(
        { default_settings: { weight_storage: null, fp8_storage: true } },
        model({ default_settings: { weight_storage: 'dense' }, weight_storage_options: ['default', 'dense'] }),
        false
      )
    ).toEqual({
      body: {},
      skipped: ['default_settings.weight_storage', 'default_settings.fp8_storage'],
    });
  });

  it('maps the compatible fp8_scaled alias to fp8_invokeai', () => {
    const { body, skipped } = partitionImportableFields(
      { default_settings: { weight_storage: 'fp8_scaled' } },
      model({ default_settings: null, weight_storage_options: ['default', 'fp8_invokeai'] }),
      true
    );

    expect(body).toEqual({ default_settings: { weight_storage: 'fp8_invokeai' } });
    expect(skipped).toEqual([]);
  });

  it.each([undefined, null])(
    'skips a legacy FP8 import over an existing scaled FP8 selector (%s)',
    (weight_storage) => {
      const { body, skipped } = partitionImportableFields(
        { default_settings: { fp8_storage: true, weight_storage } },
        model({
          default_settings: { weight_storage: 'fp8_invokeai' },
          weight_storage_options: ['default', 'fp8_invokeai'],
        }),
        true
      );

      expect(body).toEqual({});
      expect(skipped).toEqual(
        weight_storage === null
          ? ['default_settings.fp8_storage', 'default_settings.weight_storage']
          : ['default_settings.fp8_storage']
      );
    }
  );

  it.each([
    [null, ['default_settings.weight_storage']],
    [false, ['default_settings.weight_storage', 'default_settings.fp8_storage']],
    [true, ['default_settings.weight_storage', 'default_settings.fp8_storage']],
  ] as const)(
    'skips unavailable storage without reporting an empty fp8 shadow (%s)',
    (fp8_storage, expectedSkipped) => {
      const { body, skipped } = partitionImportableFields(
        {
          name: 'Renamed',
          default_settings: { steps: 28, weight_storage: 'nvfp4', fp8_storage },
        },
        model({ default_settings: {}, weight_storage_options: ['default', 'fp8'] }),
        true
      );

      expect(body).toEqual({ name: 'Renamed', default_settings: { steps: 28 } });
      expect(skipped).toEqual(expectedSkipped);
    }
  );

  it('still skips default settings when the target config does not carry them', () => {
    const target = model({});
    delete target.default_settings;

    expect(partitionImportableFields({ default_settings: { steps: 28 } }, target)).toEqual({
      body: {},
      skipped: ['default_settings'],
    });
  });
});
