import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { createDeferredReconciler } from './deferredReconciler';

describe('createDeferredReconciler', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('defers and coalesces synchronous notifications', () => {
    const reconcile = vi.fn();
    const scheduler = createDeferredReconciler(reconcile);

    scheduler.schedule();
    scheduler.schedule();

    expect(reconcile).not.toHaveBeenCalled();

    vi.runAllTimers();

    expect(reconcile).toHaveBeenCalledOnce();
  });

  it('cancels pending reconciliation on disposal', () => {
    const reconcile = vi.fn();
    const scheduler = createDeferredReconciler(reconcile);

    scheduler.schedule();
    scheduler.dispose();
    vi.runAllTimers();

    expect(reconcile).not.toHaveBeenCalled();
  });
});
