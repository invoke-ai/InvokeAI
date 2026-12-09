import { describe, expect, it } from 'vitest';

import { describeUnloadResult, formatModelCacheRange } from './modelCacheStore';

const t = ((key: string, values?: Record<string, unknown>) =>
  values ? `${key} ${JSON.stringify(values)}` : key) as never;

describe('model cache helpers', () => {
  it('names a shared unit once in the usage range, and both units when they differ', () => {
    const gib = 1024 ** 3;

    expect(formatModelCacheRange(6.2 * gib, 12 * gib)).toBe('6.2/12.0 GiB');
    expect(formatModelCacheRange(512 * 1024 ** 2, 12 * gib)).toBe('512.0 MiB/12.0 GiB');
    expect(formatModelCacheRange(0, 0)).toBe('0/0 B');
  });

  it('says what an unload freed, which models stayed in use, and when the GPU kept its memory', () => {
    expect(
      describeUnloadResult(
        { bytesFreed: 2 * 1024 ** 3, modelsUnloaded: 2, skippedInUse: 0, vramReleaseRefused: false },
        t
      )
    ).toEqual({ lines: ['widgets.queue.caches.unloaded {"bytes":"2.0\u00a0GiB","count":2}'], tone: 'info' });

    expect(
      describeUnloadResult({ bytesFreed: 0, modelsUnloaded: 0, skippedInUse: 1, vramReleaseRefused: true }, t)
    ).toEqual({
      lines: [
        'widgets.queue.caches.nothingUnloaded',
        'widgets.queue.caches.skippedInUse {"count":1}',
        'widgets.queue.caches.vramKept',
      ],
      tone: 'warning',
    });
  });
});
