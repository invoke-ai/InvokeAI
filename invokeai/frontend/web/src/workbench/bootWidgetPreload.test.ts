import { describe, expect, it, vi } from 'vitest';

import { getBootWidgetHostIds, readBootWidgetHint, writeBootWidgetHint } from './bootWidgetPreload';

const storage = new Map<string, string>();

vi.stubGlobal('window', {
  localStorage: {
    getItem: (key: string): string | null => storage.get(key) ?? null,
    setItem: (key: string, value: string): void => {
      storage.set(key, value);
    },
  },
});

const HINT_KEY = 'invokeai:v7:webv2:boot-widgets';

describe('boot widget preload', () => {
  it('round-trips the hint through storage', () => {
    writeBootWidgetHint(['canvas', 'gallery', 'server-status']);

    expect(readBootWidgetHint()).toEqual(['canvas', 'gallery', 'server-status']);
  });

  it('rejects malformed hints instead of throwing', () => {
    storage.set(HINT_KEY, 'not json {');
    expect(readBootWidgetHint()).toBeNull();

    storage.set(HINT_KEY, '{"widgets":"canvas"}');
    expect(readBootWidgetHint()).toBeNull();

    storage.set(HINT_KEY, '[]');
    expect(readBootWidgetHint()).toBeNull();

    storage.set(HINT_KEY, '[1, "", "canvas"]');
    expect(readBootWidgetHint()).toEqual(['canvas']);
  });

  it('caps an oversized hint instead of fanning out unbounded preloads', () => {
    storage.set(HINT_KEY, JSON.stringify(Array.from({ length: 100 }, (_, index) => `widget-${index}`)));

    expect(readBootWidgetHint()).toHaveLength(32);
  });

  it('preloads the workflow host only for layouts that place the workflow widget', () => {
    expect(getBootWidgetHostIds(['generate', 'gallery'])).toEqual(expect.arrayContaining(['image-map', 'queue']));
    expect(getBootWidgetHostIds(['generate', 'gallery'])).not.toContain('workflow');
    expect(getBootWidgetHostIds(['workflow'])).toContain('workflow');
  });
});
