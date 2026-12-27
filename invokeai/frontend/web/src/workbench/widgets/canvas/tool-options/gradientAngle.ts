import type { AngleDialFrame } from '@platform/ui/AngleDial';
import type { LayerTransform } from '@workbench/canvas-engine/api';

const RAD_TO_DEG = 180 / Math.PI;

/**
 * A gradient's angle is layer-local and starts at 3 o'clock, so the layer's rotation, flip and stretch turn the way
 * its ramp runs on the canvas.
 */
export const gradientDialFrame = ({
  rotation,
  scaleX,
  scaleY,
}: Pick<LayerTransform, 'rotation' | 'scaleX' | 'scaleY'>): AngleDialFrame => {
  const zeroAt = 90 + rotation * RAD_TO_DEG;
  return {
    toNeedle: (value) => {
      const radians = value / RAD_TO_DEG;
      return zeroAt + Math.atan2(scaleY * Math.sin(radians), scaleX * Math.cos(radians)) * RAD_TO_DEG;
    },
    toValue: (needle) => {
      const radians = (needle - zeroAt) / RAD_TO_DEG;
      return Math.atan2(Math.sin(radians) / scaleY, Math.cos(radians) / scaleX) * RAD_TO_DEG;
    },
  };
};
