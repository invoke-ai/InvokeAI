import type { TransformRect } from '@workbench/canvas-engine/transform/transformMath';
import type { LayerWarp } from '@workbench/canvas-engine/transform/warp/warpContracts';

import { isWarpIdentity, warpBounds } from '@workbench/canvas-engine/transform/warp/warpMap';

/** The rect Free-mode handles, flips and numeric fields act on: the warped bounds once a warp is not identity. */
export const transformFrameRect = (contentRect: TransformRect, warp: LayerWarp | null): TransformRect =>
  warp && !isWarpIdentity(warp) ? warpBounds(warp) : contentRect;
