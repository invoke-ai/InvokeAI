import { formatRelativeTime } from '@workbench/launchpad/formatRelativeTime';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const NOW = new Date('2026-08-18T12:00:00.000Z');

describe('formatRelativeTime', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(NOW);
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('moves to the next unit when the rounded value would reach the boundary', () => {
    const minutesAgo = (minutes: number): string => new Date(NOW.getTime() - minutes * 60_000).toISOString();

    expect(formatRelativeTime(minutesAgo(59.6))).toBe('1 hour ago');
    expect(formatRelativeTime(minutesAgo(23 * 60 + 40))).toBe('yesterday');
  });
});
