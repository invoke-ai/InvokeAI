// SPDX-License-Identifier: Apache-2.0
/** Module worker behind `warpRasterService`: keeps prepared sources by key and renders one job at a time in bands. */

import type { WarpWorkerRequest, WarpWorkerResponse } from '@workbench/canvas-engine/render/warp/warpRasterService';

import {
  createWarpRasterPass,
  type PreparedWarpSource,
  prepareWarpSource,
} from '@workbench/canvas-engine/render/warp/warpKernel';

const sources = new Map<string, PreparedWarpSource>();
let running: number | null = null;
let cancelled = false;
let channel: MessageChannel | null = null;
let wake: (() => void) | null = null;

const reply = (response: WarpWorkerResponse, transfer: Transferable[] = []) => {
  self.postMessage(response, { transfer });
};

const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

/** Lets queued messages (a cancel) run between bands; a MessageChannel task is not clamped like a timer. */
const yieldToMessages = () =>
  new Promise<void>((resolve) => {
    if (!channel) {
      channel = new MessageChannel();
      channel.port1.onmessage = () => {
        const resume = wake;
        wake = null;
        resume?.();
      };
    }
    wake = resolve;
    channel.port2.postMessage(null);
  });

const render = async (id: number, key: string, request: Extract<WarpWorkerRequest, { type: 'render' }>['job']) => {
  const prepared = sources.get(key);
  if (!prepared) {
    reply({ id, status: 'missing' });
    return;
  }
  running = id;
  cancelled = false;
  try {
    const pass = createWarpRasterPass(prepared, request);
    for (let band = 0; band < pass.bandCount; band++) {
      if (band > 0) {
        await yieldToMessages();
      }
      if (cancelled) {
        reply({ id, status: 'aborted' });
        return;
      }
      pass.renderBand(band);
    }
    const { buffer } = pass.finish();
    reply({ buffer: buffer as ArrayBuffer, id, status: 'ok' }, [buffer]);
  } catch (error) {
    reply({ id, message: message(error), status: 'error' });
  } finally {
    running = null;
  }
};

self.addEventListener('message', (event: MessageEvent<WarpWorkerRequest>) => {
  const request = event.data;
  switch (request.type) {
    case 'load': {
      const { buffer, height, id, key, width } = request;
      sources.delete(key);
      try {
        sources.set(key, prepareWarpSource({ height, pixels: new Uint8ClampedArray(buffer), width }));
        reply({ id, status: 'ok' });
      } catch (error) {
        reply({ id, message: message(error), status: 'error' });
      }
      return;
    }
    case 'unload':
      sources.delete(request.key);
      return;
    case 'render':
      void render(request.id, request.key, request.job);
      return;
    case 'cancel':
      if (request.id === running) {
        cancelled = true;
      }
  }
});
