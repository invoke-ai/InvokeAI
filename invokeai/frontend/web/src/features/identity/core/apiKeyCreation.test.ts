import { describe, expect, it } from 'vitest';

import { isApiKeyLifetimeValid, normalizeApiKeyName } from './apiKeyCreation';

describe('API-key creation input', () => {
  it('trims the name and counts Unicode code points, not UTF-16 units', () => {
    expect(normalizeApiKeyName('  Remote worker 🎨  ')).toBe('Remote worker 🎨');
    expect(normalizeApiKeyName('🎨'.repeat(128))).toBe('🎨'.repeat(128));
    expect(normalizeApiKeyName('🎨'.repeat(129))).toBeNull();
  });

  it.each(['', '   ', 'worker\tname', 'worker\nname', 'worker\u200bname', 'worker\u00a0name', null])(
    'rejects empty or non-printable names (%s)',
    (name) => {
      expect(normalizeApiKeyName(name)).toBeNull();
    }
  );

  it('accepts only whole days in the live configured range', () => {
    expect(isApiKeyLifetimeValid(1, 7)).toBe(true);
    expect(isApiKeyLifetimeValid(7, 7)).toBe(true);
    expect(isApiKeyLifetimeValid(365, 365)).toBe(true);
    for (const days of [0, -1, 1.5, 8, NaN, Infinity]) {
      expect(isApiKeyLifetimeValid(days, 7)).toBe(false);
    }
    expect(isApiKeyLifetimeValid(1, 0)).toBe(false);
    expect(isApiKeyLifetimeValid(1, 366)).toBe(false);
  });
});
