// SPDX-License-Identifier: Apache-2.0
import type { WarpRasterExecutor } from '@workbench/canvas-engine/render/warp/warpRasterService';
import type { WarpTriangles } from '@workbench/canvas-engine/transform/warp/warpContracts';

import {
  createWarpRasterPass,
  type PreparedWarpSource,
  prepareWarpSource,
} from '@workbench/canvas-engine/render/warp/warpKernel';

/** Runs the kernel on the calling thread, yielding a microtask between bands, so Node tests keep async boundaries. */
export const createInlineWarpExecutor = (): WarpRasterExecutor => {
  const sources = new Map<string, PreparedWarpSource>();
  return {
    dispose: () => sources.clear(),
    load: async (key, source) => {
      await Promise.resolve();
      try {
        sources.set(key, prepareWarpSource(source));
        return 'ok';
      } catch {
        return 'error';
      }
    },
    render: async (key, job, signal) => {
      await Promise.resolve();
      const prepared = sources.get(key);
      if (!prepared) {
        return { status: 'missing' };
      }
      try {
        const pass = createWarpRasterPass(prepared, job);
        for (let band = 0; band < pass.bandCount; band++) {
          if (signal.aborted) {
            return { status: 'aborted' };
          }
          pass.renderBand(band);
          await Promise.resolve();
        }
        return { buffer: pass.finish().buffer as ArrayBuffer, status: 'ok' };
      } catch {
        return { status: 'error' };
      }
    },
    unload: (key) => {
      sources.delete(key);
    },
  };
};

/**
 * Tessellates the source rect into `cols × rows` cells of two triangles each; `place` maps source pixels to a
 * destination point and its homogeneous weight.
 */
export const gridWarpTriangles = (
  sourceWidth: number,
  sourceHeight: number,
  cols: number,
  rows: number,
  place: (u: number, v: number) => readonly [x: number, y: number, w: number]
): WarpTriangles => {
  const positions = new Float32Array((cols + 1) * (rows + 1) * 3);
  const uvs = new Float32Array((cols + 1) * (rows + 1) * 2);
  for (let j = 0; j <= rows; j++) {
    for (let i = 0; i <= cols; i++) {
      const vertex = j * (cols + 1) + i;
      const u = (i / cols) * sourceWidth;
      const v = (j / rows) * sourceHeight;
      const [x, y, w] = place(u, v);
      positions.set([x * w, y * w, w], vertex * 3);
      uvs.set([u, v], vertex * 2);
    }
  }
  const indices = new Uint32Array(cols * rows * 6);
  for (let j = 0; j < rows; j++) {
    for (let i = 0; i < cols; i++) {
      const a = j * (cols + 1) + i;
      const b = a + 1;
      const c = a + cols + 2;
      const d = a + cols + 1;
      indices.set([a, b, c, a, c, d], (j * cols + i) * 6);
    }
  }
  return { indices, positions, uvs };
};
