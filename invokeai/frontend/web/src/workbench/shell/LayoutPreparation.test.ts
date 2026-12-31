import { createWorkbenchStore } from '@workbench/workbenchStore';
import { describe, expect, it } from 'vitest';

import type { PreparedInstance } from './useKeptInstanceIds';

import { findNextPreparation } from './LayoutPreparation';

const planPreparation = (store: ReturnType<typeof createWorkbenchStore>): string[] => {
  const prepared: PreparedInstance[] = [];

  for (
    let next = findNextPreparation(store.getSnapshot(), prepared);
    next;
    next = findNextPreparation(store.getSnapshot(), prepared)
  ) {
    prepared.push(next);
  }

  return prepared.map(({ instanceId, region }) => `${region}:${instanceId}`);
};

describe('layout preparation', () => {
  it('readies what the other presets show in strip order, then the rest of this layout, except widgets on screen', () => {
    const store = createWorkbenchStore();

    expect(planPreparation(store)).toEqual([
      'center:canvas',
      'right:layers',
      'left:video',
      'center:workflow:center',
      'left:workflow',
      'right:queue',
      'center:gallery:center',
      'left:upscale',
      'right:image-map',
    ]);

    store.commands.widgets.select({ region: 'right', widgetId: 'queue' });

    expect(planPreparation(store)).not.toContain('right:queue');
  });
});
