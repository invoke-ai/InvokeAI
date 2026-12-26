import { describe, expect, it } from 'vitest';

import {
  DEFAULT_CANVAS_DENOISING_STRENGTH,
  getCanvasStrengthDefault,
  readCanvasDenoisingStrength,
} from './canvasStrength';

const hosted = (capabilities: Record<string, unknown>, strength?: number) => ({
  model: {
    base: 'external',
    capabilities,
    default_settings: { strength },
    key: 'hosted',
    name: 'Hosted',
    type: 'external_image_generator',
  },
});

describe('canvas strength default', () => {
  it('takes a hosted model default only where the model supports strength, and never over a value the user set', () => {
    const supported = getCanvasStrengthDefault(hosted({ supports_strength: true }, 0.4));

    expect(supported).toBe(0.4);
    expect(getCanvasStrengthDefault(hosted({ supports_strength: false }, 0.4))).toBe(DEFAULT_CANVAS_DENOISING_STRENGTH);
    expect(getCanvasStrengthDefault({ model: { base: 'sdxl', key: 'm', name: 'M', type: 'main' } })).toBe(
      DEFAULT_CANVAS_DENOISING_STRENGTH
    );
    expect(readCanvasDenoisingStrength({}, supported)).toBe(0.4);
    expect(readCanvasDenoisingStrength({ denoisingStrength: 0.9 }, supported)).toBe(0.9);
  });
});
