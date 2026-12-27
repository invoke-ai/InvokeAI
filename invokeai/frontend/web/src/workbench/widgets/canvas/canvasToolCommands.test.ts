import type { TFunction } from 'i18next';

import { expect, it, vi } from 'vitest';

import { reportSelectLayerPixels } from './canvasToolCommands';

it('reports a failed Select pixels with its message and stays quiet for a superseded one', () => {
  const report = { error: vi.fn(), notice: vi.fn() };
  const layer = { id: 'a', name: 'A' };
  const t = ((key: string) => key) as unknown as TFunction;

  reportSelectLayerPixels({ status: 'superseded' }, layer, report, t);
  reportSelectLayerPixels({ message: 'readback failed', status: 'failed' }, layer, report, t);

  expect(report.error.mock.calls).toEqual([['widgets.layers.actions.actionFailed', 'readback failed']]);
  expect(report.notice).not.toHaveBeenCalled();
});
