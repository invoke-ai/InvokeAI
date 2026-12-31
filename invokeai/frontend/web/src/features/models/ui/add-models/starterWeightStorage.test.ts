import type { StarterModel } from '@features/models/core/types';
import type { Fp8StorageSupportSnapshot } from '@features/models/data/fp8StorageSupportStore';

import { describe, expect, it } from 'vitest';

import { getStarterWeightStorageOptions, getStarterWeightStorageSelection } from './starterWeightStorage';

const support = (format: string): Fp8StorageSupportSnapshot => ({
  byKey: new Map([
    [
      `krea-2\u0000main\u0000${format}`,
      { base: 'krea-2', format, supported: true, type: 'main', weight_storage: ['default', 'dense', 'nvfp4'] },
    ],
  ]),
  status: 'loaded',
});

const starter = (overrides: Partial<StarterModel> = {}): StarterModel => ({
  base: 'krea-2',
  description: '',
  is_installed: false,
  name: 'Krea',
  source: 'krea/model',
  type: 'main',
  ...overrides,
});

describe('starter weight storage', () => {
  it('offers choices only for a starter with a known supported format', () => {
    const snapshot = support('checkpoint');

    expect(getStarterWeightStorageOptions(snapshot, starter())).toBeNull();
    expect(getStarterWeightStorageOptions(snapshot, starter({ format: 'diffusers' }))).toBeNull();
    expect(getStarterWeightStorageOptions(snapshot, starter({ format: 'checkpoint' }))).toEqual([
      'default',
      'dense',
      'nvfp4',
    ]);
  });

  it('rejects stale or ineligible selections before install submission', () => {
    const snapshot = support('checkpoint');
    const checkpoint = starter({ format: 'checkpoint' });
    const unknownFormat = starter();

    expect(getStarterWeightStorageSelection(snapshot, checkpoint, 'nvfp4')).toBe('nvfp4');
    expect(getStarterWeightStorageSelection(snapshot, checkpoint, 'fp8')).toBeUndefined();
    expect(getStarterWeightStorageSelection(snapshot, checkpoint, 'int8')).toBeUndefined();
    expect(getStarterWeightStorageSelection(snapshot, unknownFormat, 'nvfp4')).toBeUndefined();
    expect(
      getStarterWeightStorageSelection(snapshot, starter({ format: 'checkpoint', type: 'lora' }), 'nvfp4')
    ).toBeUndefined();
  });
});
