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

it('reports a too detailed Select pixels as one notice about the layer', () => {
  const report = { error: vi.fn(), notice: vi.fn() };
  const t = ((key: string, options?: { name: string }) =>
    options ? `${key}:${options.name}` : key) as unknown as TFunction;

  reportSelectLayerPixels({ status: 'too-detailed' }, { id: 'a', name: 'A' }, report, t);

  expect(report.notice.mock.calls).toEqual([
    [
      'select-pixels:too-detailed:a',
      'widgets.layers.actions.selectPixelsTooDetailed',
      'widgets.layers.actions.selectPixelsTooDetailedMessage:A',
    ],
  ]);
  expect(report.error).not.toHaveBeenCalled();
});
