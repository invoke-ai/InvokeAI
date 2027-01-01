import type { CanvasLayerContract } from '@workbench/canvas-engine/contracts';

import { layerContract } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { describe, expect, it } from 'vitest';

import { planTransformBake, type TransformBakeOptions } from './transformBakePlan';

const IMAGE = { image: { height: 4, imageName: 'photo.png', width: 4 }, type: 'image' } as const;
const SHAPE = { fill: '#fff', height: 4, kind: 'rect', stroke: null, strokeWidth: 0, type: 'shape', width: 4 } as const;
const NOISE = {
  amount: 0.3,
  distribution: 'gaussian',
  grain: 'color',
  id: 'noise',
  isEnabled: true,
  response: 'flat',
  seed: 1,
  size: 1,
  type: 'noise',
} as const;
const COLOR = { brightness: 0.1, contrast: 0, id: 'bc', isEnabled: true, type: 'brightness-contrast' } as const;

const layer = (type: CanvasLayerContract['type'], overrides: Record<string, unknown> = {}) =>
  layerContract('layer', type, overrides as Partial<CanvasLayerContract>);
const paint = layer('raster');
const image = layer('raster', { source: IMAGE });
const control = layer('control', { original: IMAGE });
const mask = layer('inpaint_mask');

const plain: TransformBakeOptions = { canResample: true, resampleMode: 'lanczos', smoothing: false, warped: false };
const smooth: TransformBakeOptions = { ...plain, smoothing: true };
const warped: TransformBakeOptions = { ...plain, warped: true };

const warpPlan = (overrides: Record<string, unknown>) => ({
  bakesAdjustments: false,
  detachesOriginal: false,
  filter: 'bilinear',
  kind: 'warp',
  rasterizes: false,
  result: 'paint',
  space: 'document',
  undoKeepsPixels: false,
  ...overrides,
});

describe('planTransformBake', () => {
  it.each([
    ['paint', paint, plain, { kind: 'paint' }],
    [
      'paint with noise',
      layer('raster', { adjustments: [NOISE] }),
      plain,
      { bakesAdjustments: true, kind: 'resample', resampleMode: null },
    ],
    ['paint with colour only', layer('raster', { adjustments: [COLOR] }), plain, { kind: 'paint' }],
    ['smoothed image', image, smooth, { bakesAdjustments: false, kind: 'resample', resampleMode: 'lanczos' }],
    ['smoothed image without the adapter', image, { ...smooth, canResample: false }, { kind: 'patch' }],
    ['image', image, plain, { kind: 'patch' }],
    ['shape', layer('raster', { source: SHAPE }), smooth, { kind: 'patch' }],
    ['inpaint mask', mask, smooth, { kind: 'patch' }],
    ['vector', layer('vector'), warped, { kind: 'patch' }],
  ])('without a warp, %s', (_, target, options, expected) => {
    expect(planTransformBake(target, options)).toEqual(expected);
  });

  it.each([
    [
      'paint bakes in document space and keeps its pixels for undo',
      paint,
      smooth,
      { filter: 'bicubic', undoKeepsPixels: true },
    ],
    [
      'paint with noise bakes the stack',
      layer('raster', { adjustments: [NOISE, COLOR] }),
      plain,
      { bakesAdjustments: true, undoKeepsPixels: true },
    ],
    ['image bakes layer-local and restores by contract', image, smooth, { filter: 'bicubic', space: 'layer' }],
    [
      'smoothed text rasterizes bicubic',
      layer('raster', { source: { content: 'Hi', fontFamily: 'Inter', fontSize: 12, type: 'text' } }),
      smooth,
      { filter: 'bicubic', rasterizes: true },
    ],
    [
      'a smoothed Bicubic choice samples bicubic',
      image,
      { ...smooth, resampleMode: 'bicubic' },
      { filter: 'bicubic', space: 'layer' },
    ],
    ['a smoothed Bilinear choice samples bilinear', image, { ...smooth, resampleMode: 'bilinear' }, { space: 'layer' }],
    ['smoothing off samples bilinear', image, { ...plain, resampleMode: 'bicubic' }, { space: 'layer' }],
    ['gradient rasterizes', layer('raster', { source: { type: 'gradient' } }), plain, { rasterizes: true }],
    [
      'control samples bilinear and detaches its original',
      control,
      smooth,
      { detachesOriginal: true, undoKeepsPixels: true },
    ],
    [
      'regional guidance is new bilinear coverage',
      layer('regional_guidance'),
      smooth,
      { result: 'mask', space: 'layer', undoKeepsPixels: true },
    ],
  ] as const)('with a warp, %s', (_, target, options, expected) => {
    expect(planTransformBake(target, { ...options, warped: true })).toEqual(warpPlan(expected));
  });
});
