import type {
  CanvasControlLayerContract,
  CanvasDocumentContractV3,
  CanvasLayerContract,
  CanvasRegionalGuidanceLayerContract,
} from '@workbench/canvas-engine/api';

import { describe, expect, it } from 'vitest';

import {
  getControlImageState,
  hasControlLayerContent,
  hasRegionalGuidanceMaskContent,
  isCompositableControlLayer,
  isCompositableRegionalGuidanceLayer,
  isLayerInFrame,
} from './canvasLayerContent';

const controlLayer = (
  id: string,
  overrides: { isEnabled?: boolean; source?: CanvasControlLayerContract['source'] } = {}
): CanvasControlLayerContract => ({
  adapter: { beginEndStepPct: [0, 1], controlMode: null, kind: 'controlnet', model: null, weight: 1 },
  blendMode: 'normal',
  id,
  isEnabled: overrides.isEnabled ?? true,
  isLocked: false,
  name: id,
  opacity: 1,
  source: overrides.source ?? { image: { height: 64, imageName: `${id}.png`, width: 64 }, type: 'image' },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
  type: 'control',
  withTransparencyEffect: true,
});

const regionalLayer = (
  id: string,
  overrides: { isEnabled?: boolean; bitmap?: CanvasRegionalGuidanceLayerContract['mask']['bitmap'] } = {}
): CanvasRegionalGuidanceLayerContract => ({
  autoNegative: false,
  blendMode: 'normal',
  id,
  isEnabled: overrides.isEnabled ?? true,
  isLocked: false,
  mask: {
    bitmap: overrides.bitmap === undefined ? ({ height: 8, width: 8 } as never) : overrides.bitmap,
    fill: { color: '#ffffff', style: 'solid' },
    offset: { x: 0, y: 0 },
  },
  name: id,
  negativePrompt: null,
  opacity: 1,
  positivePrompt: null,
  referenceImages: [],
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
  type: 'regional_guidance',
});

describe('hasControlLayerContent', () => {
  it('accepts an image source and committed paint pixels, rejects blank paint', () => {
    expect(hasControlLayerContent(controlLayer('image'))).toBe(true);
    expect(
      hasControlLayerContent(
        controlLayer('painted', { source: { bitmap: { height: 8, width: 8 } as never, type: 'paint' } })
      )
    ).toBe(true);
    expect(hasControlLayerContent(controlLayer('blank', { source: { bitmap: null, type: 'paint' } }))).toBe(false);
  });
});

describe('isCompositableControlLayer', () => {
  it('requires the control type, enablement, and content together', () => {
    expect(isCompositableControlLayer(controlLayer('ready'))).toBe(true);
    expect(isCompositableControlLayer(controlLayer('disabled', { isEnabled: false }))).toBe(false);
    expect(isCompositableControlLayer(controlLayer('blank', { source: { bitmap: null, type: 'paint' } }))).toBe(false);
    expect(isCompositableControlLayer(regionalLayer('not-control') as CanvasLayerContract)).toBe(false);
  });
});

describe('hasRegionalGuidanceMaskContent', () => {
  it('requires a persisted mask bitmap', () => {
    expect(hasRegionalGuidanceMaskContent(regionalLayer('masked'))).toBe(true);
    expect(hasRegionalGuidanceMaskContent(regionalLayer('empty', { bitmap: null }))).toBe(false);
  });
});

describe('isCompositableRegionalGuidanceLayer', () => {
  it('requires the regional type, enablement, and a mask together', () => {
    expect(isCompositableRegionalGuidanceLayer(regionalLayer('ready'))).toBe(true);
    expect(isCompositableRegionalGuidanceLayer(regionalLayer('disabled', { isEnabled: false }))).toBe(false);
    expect(isCompositableRegionalGuidanceLayer(regionalLayer('empty', { bitmap: null }))).toBe(false);
    expect(isCompositableRegionalGuidanceLayer(controlLayer('not-regional') as CanvasLayerContract)).toBe(false);
  });
});

describe('isLayerInFrame', () => {
  const frame = { bbox: { height: 64, width: 64, x: 0, y: 0 } } as CanvasDocumentContractV3;

  it.each([
    ['inside', 16, 16, true],
    ['off in x', 100, 16, false],
    ['off in y', 16, 100, false],
    ['touching the right edge', 64, 16, false],
    ['touching the bottom edge', 16, 64, false],
  ])('%s', (_, x, y, expected) => {
    const layer = { ...controlLayer('c'), transform: { rotation: 0, scaleX: 1, scaleY: 1, x, y } };

    expect(isLayerInFrame(layer, frame)).toBe(expected);
  });
});

describe('getControlImageState', () => {
  const photo = { image: { height: 64, imageName: 'photo.png', width: 96 }, type: 'image' } as const;
  const emptyPaint = { bitmap: null, type: 'paint' } as const;

  it('reads the original before the map, and live strokes the document has not saved yet', () => {
    const detectedMap = { ...controlLayer('detected', { source: emptyPaint }), original: photo };
    expect(getControlImageState(detectedMap, true)).toBe('image');
    expect(getControlImageState(controlLayer('drawn', { source: emptyPaint }), true)).toBe('drawn');
    expect(getControlImageState(controlLayer('empty', { source: emptyPaint }), false)).toBe('empty');
  });
});
