/**
 * Live preview of a warped transform session. The layer's displayed pixels stay resident in the warp raster worker; each
 * screen frame asks for the preview, which re-renders at a bounded resolution (a draft for every new warp and while a
 * gesture runs, full once the shown draft matches a resting warp) and keeps showing the last finished result until the
 * next lands. A processing session (the bake) keeps showing it without the worker source.
 */

import type {
  RasterMemoryBudgetController,
  RasterMemoryLease,
} from '@workbench/canvas-engine/controllers/rasterMemoryBudgetController';
import type { DerivedSurfaceCache } from '@workbench/canvas-engine/render/derivedSurfaceCache';
import type { LayerPreviewComposite } from '@workbench/canvas-engine/render/groupCompositeScopes';
import type { LayerCacheEntry, LayerCacheStore } from '@workbench/canvas-engine/render/layerCache';
import type { RasterBackend, RasterSurface } from '@workbench/canvas-engine/render/raster';
import type { WarpRasterService, WarpRenderResult } from '@workbench/canvas-engine/render/warp/warpRasterService';
import type { LayerWarp } from '@workbench/canvas-engine/transform/warp/warpContracts';
import type { Mat2d, Rect, Vec2 } from '@workbench/canvas-engine/types';

import { invert } from '@workbench/canvas-engine/math/mat2d';
import { intersect, isEmpty, roundOut, transformBounds, union } from '@workbench/canvas-engine/math/rect';
import { renderControlTransparency } from '@workbench/canvas-engine/render/controlTransparency';
import { imageDataOf } from '@workbench/canvas-engine/render/exactAdjustments';
import { MAX_WARP_SIDE } from '@workbench/canvas-engine/transform/warp/warpLimits';
import {
  isWarpIdentity,
  tessellateWarp,
  warpBounds,
  warpRasterRect,
  warpSourceRect,
} from '@workbench/canvas-engine/transform/warp/warpMap';

/** Preview pixels for a new warp or while a pointer gesture runs (~20 ms of kernel time). */
export const WARP_PREVIEW_DRAFT_PIXELS = 300_000;
/** Preview pixels at rest (~250 ms of kernel time); also bounds the preview surface. */
export const WARP_PREVIEW_FULL_PIXELS = 4_000_000;
/** A larger layer is downscaled before it is loaded into the worker. */
export const WARP_PREVIEW_SOURCE_PIXELS = 4096 * 4096;

const SERVICE_KEY = 'preview';
const FOOTPRINT_PAD = 0.25;
const TOLERANCE_PX = 0.5;
const SCALE_STEPS_PER_OCTAVE = 4;
const DRAFT_SUPERSAMPLE = 1;
const FULL_SUPERSAMPLE = 2;

export interface WarpPreviewFrame {
  /** Layer-local → screen device pixels, the session transform included. */
  readonly layerToScreen: Mat2d;
  readonly screenRect: Rect;
}

export interface WarpPreviewResult {
  readonly layerId: string;
  readonly preview: LayerPreviewComposite;
}

/** How the compositor displays a layer's committed pixels; `adjusted` is null when a raster layer draws them raw. */
export type WarpPreviewDisplay =
  | { readonly kind: 'raster'; readonly adjusted: RasterSurface | null; readonly adjustmentsKey: string }
  | { readonly kind: 'control-transparency' }
  | { readonly kind: 'mask' }
  | { readonly kind: 'pixels' };

export interface WarpPreviewDeps {
  readonly backend: RasterBackend;
  readonly service: Pick<WarpRasterService, 'load' | 'render' | 'reserve' | 'unload'>;
  readonly memory: Pick<RasterMemoryBudgetController, 'trackDetached'>;
  readonly layerCache: Pick<LayerCacheStore, 'peek'>;
  readonly derivedSurfaces: DerivedSurfaceCache;
  /** Null when the document has no such layer. */
  readonly getDisplay: (layerId: string, entry: LayerCacheEntry) => WarpPreviewDisplay | null;
  readonly getSession: () => { readonly layerId: string; readonly processing?: boolean } | null;
  readonly getWarp: () => LayerWarp | null;
  /** Changes when a layer's displayed pixels change without a cache version (a spatial result landing). */
  readonly displayedVersion: (layerId: string) => number | undefined;
  readonly isGestureActive: () => boolean;
  /** Requests a frame repainting the layer-local `rect`. */
  readonly invalidate: (layerId: string, rect: Rect) => void;
}

export interface WarpPreviewController {
  /** Asked once per screen frame for the session layer; null draws the committed pixels. */
  get(frame: WarpPreviewFrame): WarpPreviewResult | null;
  /** Upgrades a resting preview to full quality; the engine calls it when a pointer gesture ends, which paints nothing. */
  gestureEnded(): void;
  /** Drops pixels, the worker source and any render in flight (session end, cooldown). */
  release(): void;
  /**
   * Unloads the worker source and aborts any render in flight but keeps showing the last preview; the next frame after
   * the session stops processing loads the source again. A bake calls it so the layer's pixels are not resident twice.
   */
  releaseSource(): void;
  dispose(): void;
}

/** What the compositor would draw for the layer, at its cache's layer-local landing, and the warp source it fills. */
interface DisplayedSource {
  readonly surface: RasterSurface;
  readonly rect: Rect;
  readonly domain: Rect;
  readonly token: string;
  readonly displayed: boolean;
}

interface LoadedSource {
  readonly layerId: string;
  readonly token: string;
  /** Layer-local position of the loaded buffer's pixel origin. */
  readonly origin: Vec2;
  /** Loaded buffer pixels per layer-local unit, at most 1. */
  readonly scale: number;
  readonly rect: Rect;
  readonly displayed: boolean;
  readonly reloaded: boolean;
  /** Aborts this source's load and every render issued against it. */
  readonly controller: AbortController;
  status: 'loading' | 'ready' | 'failed';
}

interface PreviewTarget {
  readonly warp: LayerWarp;
  readonly scale: number;
  /** Layer-local, on the preview's pixel grid: the surface is stretched over it. */
  readonly region: Rect;
  /** The part of `region` the frame shows; a render covering it at the same or a finer scale is reused. */
  readonly needed: Rect;
  readonly width: number;
  readonly height: number;
}

interface IssuedRender {
  readonly target: PreviewTarget;
  readonly draft: boolean;
  readonly abort: AbortController;
}

const contains = (outer: Rect, inner: Rect): boolean =>
  inner.x >= outer.x &&
  inner.y >= outer.y &&
  inner.x + inner.width <= outer.x + outer.width &&
  inner.y + inner.height <= outer.y + outer.height;

const sameRect = (a: Rect, b: Rect): boolean =>
  a.x === b.x && a.y === b.y && a.width === b.width && a.height === b.height;

const covers = (rendered: PreviewTarget | null, wanted: PreviewTarget): boolean =>
  !!rendered &&
  rendered.warp === wanted.warp &&
  rendered.scale >= wanted.scale &&
  contains(rendered.region, wanted.needed);

const sameTarget = (a: PreviewTarget, b: PreviewTarget): boolean =>
  a.warp === b.warp && a.scale === b.scale && sameRect(a.region, b.region);

/** Rounded down to a quarter octave, so small zoom changes keep the shown preview. */
const quantizeScale = (scale: number): number =>
  2 ** (Math.floor(Math.log2(scale) * SCALE_STEPS_PER_OCTAVE) / SCALE_STEPS_PER_OCTAVE);

const toPreviewPixels = ({ height, region, width }: PreviewTarget): Mat2d => {
  const sx = width / region.width;
  const sy = height / region.height;
  return { a: sx, b: 0, c: 0, d: sy, e: -region.x * sx, f: -region.y * sy };
};

const scaling = (scale: number): Mat2d => ({ a: scale, b: 0, c: 0, d: scale, e: 0, f: 0 });

export const createWarpPreviewController = (deps: WarpPreviewDeps): WarpPreviewController => {
  const objectIds = new WeakMap<object, number>();
  let nextObjectId = 1;
  let lastFrame: WarpPreviewFrame | null = null;
  let loaded: LoadedSource | null = null;
  /** Token of a source the worker lost once already, so a second loss gives up. */
  let reloadToken: string | null = null;
  let inFlight: IssuedRender | null = null;
  let shown: { readonly target: PreviewTarget; readonly token: string; readonly layerId: string } | null = null;
  let shownPreview: LayerPreviewComposite | null = null;
  let failed: PreviewTarget | null = null;
  let surface: RasterSurface | null = null;
  let lease: RasterMemoryLease | null = null;
  let trackedBytes = 0;
  let version = 0;
  let rasterMemo: { readonly warp: LayerWarp; readonly scale: number; readonly rect: Rect } | null = null;
  let disposed = false;

  const objectId = (value: object): number => {
    let id = objectIds.get(value);
    if (id === undefined) {
      id = nextObjectId++;
      objectIds.set(value, id);
    }
    return id;
  };

  /** The bake's rect rule in preview pixels: the warped surface's bounds at `scale`, rounded outward. */
  const rasterRectOf = (warp: LayerWarp, scale: number): Rect => {
    if (rasterMemo?.warp !== warp || rasterMemo.scale !== scale) {
      rasterMemo = { rect: warpRasterRect(warp, scaling(scale)), scale, warp };
    }
    return rasterMemo.rect;
  };

  const describeSource = (layerId: string, domain: Rect): DisplayedSource | null => {
    const entry = deps.layerCache.peek(layerId);
    if (!entry || entry.stale || isEmpty(entry.rect) || entry.surface.width <= 0) {
      return null;
    }
    const display = deps.getDisplay(layerId, entry);
    if (!display) {
      return null;
    }
    const rect = { ...entry.rect };
    const base = `${entry.version}@${rect.x},${rect.y},${rect.width},${rect.height}>${domain.x},${domain.y},${domain.width},${domain.height}`;
    if (display.kind === 'raster') {
      const adjusted = display.adjusted ?? entry.surface;
      const extra = `${display.adjustmentsKey}:${deps.displayedVersion(layerId) ?? '-'}`;
      return { displayed: true, domain, rect, surface: adjusted, token: `r${objectId(adjusted)}:${base}:${extra}` };
    }
    if (display.kind === 'control-transparency') {
      // The compositor's own slot, so the preview adds no derived surface of its own.
      const effect = deps.derivedSurfaces.get({
        create: (target) =>
          renderControlTransparency(deps.backend, entry.surface, entry.surface.width, entry.surface.height, target),
        kind: 'control-transparency',
        layerId,
        paramsKey: 'committed',
        source: entry.surface,
        sourceVersion: entry.version,
      });
      return { displayed: true, domain, rect, surface: effect, token: `c${objectId(effect)}:${base}` };
    }
    return {
      displayed: display.kind !== 'mask',
      domain,
      rect,
      surface: entry.surface,
      token: `${display.kind}${objectId(entry.surface)}:${base}`,
    };
  };

  /** The loaded size of the domain: downscaled when it exceeds the source budget. */
  const loadedSize = ({ domain }: DisplayedSource): { width: number; height: number } => {
    const { height, width } = domain;
    const factor = Math.min(
      1,
      Math.sqrt(WARP_PREVIEW_SOURCE_PIXELS / (width * height)),
      MAX_WARP_SIDE / Math.max(width, height)
    );
    return factor >= 1
      ? { height, width }
      : { height: Math.max(1, Math.floor(height * factor)), width: Math.max(1, Math.floor(width * factor)) };
  };

  /**
   * Reads the domain once at `size`, transparent where the cache has no pixels (edge clamping would smear its edge
   * there), downscaled through a canvas when that is smaller.
   */
  const readPixels = (
    { domain, rect, surface }: DisplayedSource,
    { height, width }: { width: number; height: number }
  ) => {
    if (width === domain.width && height === domain.height) {
      // A read past the surface's bitmap is transparent black.
      return surface.ctx.getImageData(domain.x - rect.x, domain.y - rect.y, width, height).data;
    }
    const sx = width / domain.width;
    const sy = height / domain.height;
    const scratch = deps.backend.createSurface(width, height);
    try {
      scratch.ctx.imageSmoothingEnabled = true;
      scratch.ctx.imageSmoothingQuality = 'high';
      scratch.ctx.drawImage(
        surface.canvas,
        (rect.x - domain.x) * sx,
        (rect.y - domain.y) * sy,
        rect.width * sx,
        rect.height * sy
      );
      return scratch.ctx.getImageData(0, 0, width, height).data;
    } finally {
      scratch.resize(0, 0);
    }
  };

  const dropSurface = (): void => {
    surface?.resize(0, 0);
    surface = null;
    lease?.release();
    lease = null;
    trackedBytes = 0;
  };

  /** Stops showing a preview; the committed pixels draw again. */
  const hide = (source: LoadedSource): void => {
    const before = shown?.target.region;
    shown = null;
    shownPreview = null;
    dropSurface();
    if (before) {
      deps.invalidate(source.layerId, union(before, source.rect));
    }
  };

  const show = (source: LoadedSource, target: PreviewTarget, pixels: Uint8ClampedArray): void => {
    const { height, width } = target;
    if (!surface) {
      surface = deps.backend.createSurface(width, height);
    } else if (surface.width !== width || surface.height !== height) {
      surface.resize(width, height);
    }
    const bytes = width * height * 4;
    if (bytes !== trackedBytes) {
      lease?.release();
      lease = deps.memory.trackDetached(bytes);
      trackedBytes = bytes;
    }
    surface.ctx.putImageData(imageDataOf(pixels, width, height), 0, 0);
    const before = shown ? shown.target.region : source.rect;
    version += 1;
    shown = { layerId: source.layerId, target, token: source.token };
    shownPreview = { displayed: source.displayed, rect: target.region, surface, version };
    deps.invalidate(source.layerId, union(before, target.region));
  };

  const releaseSource = (): void => {
    reloadToken = null;
    inFlight = null;
    failed = null;
    if (loaded) {
      loaded.controller.abort();
      loaded = null;
      deps.service.unload(SERVICE_KEY);
    }
  };

  const release = (): void => {
    lastFrame = null;
    rasterMemo = null;
    shown = null;
    shownPreview = null;
    releaseSource();
    dropSurface();
  };

  const load = (layerId: string, source: DisplayedSource): void => {
    loaded?.controller.abort();
    inFlight = null;
    failed = null;
    const size = loadedSize(source);
    const next: LoadedSource = {
      controller: new AbortController(),
      displayed: source.displayed,
      layerId,
      origin: { x: source.domain.x, y: source.domain.y },
      rect: source.rect,
      reloaded: reloadToken === source.token,
      scale: size.width / source.domain.width,
      status: 'loading',
      token: source.token,
    };
    reloadToken = null;
    loaded = next;
    // Admitted before the read, so a source that cannot load never pays for it.
    const reservation = deps.service.reserve(size.width * size.height * 4);
    if (!reservation) {
      next.status = 'failed';
      hide(next);
      return;
    }
    let pixels: Uint8ClampedArray;
    try {
      pixels = readPixels(source, size);
    } catch (error) {
      reservation.release();
      throw error;
    }
    const options = { reservation, signal: next.controller.signal };
    void deps.service.load(SERVICE_KEY, { ...size, pixels }, options).then((result) => {
      if (loaded !== next) {
        return;
      }
      if (result === 'ok') {
        next.status = 'ready';
        step();
      } else if (result !== 'aborted') {
        next.status = 'failed';
        hide(next);
      }
    });
  };

  const land = (source: LoadedSource, job: IssuedRender, result: WarpRenderResult): void => {
    if (inFlight === job) {
      inFlight = null;
    }
    if (disposed || source !== loaded || source.status === 'failed' || deps.getSession()?.layerId !== source.layerId) {
      if (result.status === 'ok') {
        result.lease.release();
      }
      return;
    }
    switch (result.status) {
      case 'ok':
        // The frame `show` requests upgrades a resting draft, so a scrub's next value can still replace it.
        try {
          show(source, job.target, result.pixels);
        } finally {
          result.lease.release();
        }
        return;
      case 'superseded':
      case 'aborted':
        return;
      case 'missing':
        if (source.reloaded) {
          source.status = 'failed';
          hide(source);
        } else {
          reloadToken = source.token;
          loaded = null;
          step();
        }
        return;
      default:
        failed = job.target;
        hide(source);
    }
  };

  const issue = (source: LoadedSource, target: PreviewTarget, draft: boolean): void => {
    // A full render for an older warp would hold the worker for the draft that replaces it.
    if (draft && inFlight && !inFlight.draft) {
      inFlight.abort.abort();
    }
    const abort = new AbortController();
    const job: IssuedRender = { abort, draft, target };
    inFlight = job;
    const triangles = tessellateWarp(target.warp, {
      sourceOrigin: source.origin,
      sourceScale: source.scale,
      toDestination: toPreviewPixels(target),
      tolerance: TOLERANCE_PX,
    });
    void deps.service
      .render(SERVICE_KEY, {
        filter: 'bilinear',
        height: target.height,
        priority: 'preview',
        signal: AbortSignal.any([source.controller.signal, abort.signal]),
        supersample: draft ? DRAFT_SUPERSAMPLE : FULL_SUPERSAMPLE,
        triangles,
        width: target.width,
      })
      .then((result) => land(source, job, result));
  };

  const targetFor = (
    warp: LayerWarp,
    source: LoadedSource,
    frame: WarpPreviewFrame,
    draft: boolean
  ): PreviewTarget | null => {
    const m = frame.layerToScreen;
    const maxScale = Math.min(source.scale, Math.max(Math.hypot(m.a, m.b), Math.hypot(m.c, m.d)));
    const bounds = warpBounds(warp);
    if (!(maxScale > 0) || !Number.isFinite(maxScale) || isEmpty(bounds)) {
      return null;
    }
    let area = bounds;
    let needed = bounds;
    if (bounds.width * bounds.height * maxScale * maxScale > WARP_PREVIEW_FULL_PIXELS) {
      const screenToLayer = invert(m);
      if (!screenToLayer) {
        return null;
      }
      const { height, width, x, y } = frame.screenRect;
      const padded = {
        height: height * (1 + 2 * FOOTPRINT_PAD),
        width: width * (1 + 2 * FOOTPRINT_PAD),
        x: x - width * FOOTPRINT_PAD,
        y: y - height * FOOTPRINT_PAD,
      };
      const visible = intersect(roundOut(transformBounds(screenToLayer, frame.screenRect)), bounds);
      const padRegion = intersect(roundOut(transformBounds(screenToLayer, padded)), bounds);
      if (!visible || !padRegion || isEmpty(visible)) {
        return null;
      }
      needed = visible;
      area = padRegion;
    }
    const budget = draft ? WARP_PREVIEW_DRAFT_PIXELS : WARP_PREVIEW_FULL_PIXELS;
    const pixelsAt = (scale: number): Rect | null => {
      const whole = rasterRectOf(warp, scale);
      return area === bounds
        ? whole
        : intersect(
            roundOut({ height: area.height * scale, width: area.width * scale, x: area.x * scale, y: area.y * scale }),
            whole
          );
    };
    let scale = quantizeScale(Math.min(maxScale, Math.sqrt(budget / (area.width * area.height))));
    let pixels = pixelsAt(scale);
    // Rounding outward adds up to a pixel ring, which can tip a budget-sized region over.
    while (pixels && pixels.width * pixels.height > budget) {
      scale *= 2 ** (-1 / SCALE_STEPS_PER_OCTAVE);
      pixels = pixelsAt(scale);
    }
    if (!pixels || isEmpty(pixels)) {
      return null;
    }
    return {
      height: pixels.height,
      needed,
      region: { height: pixels.height / scale, width: pixels.width / scale, x: pixels.x / scale, y: pixels.y / scale },
      scale,
      warp,
      width: pixels.width,
    };
  };

  function step(): WarpPreviewResult | null {
    const frame = lastFrame;
    const session = deps.getSession();
    const warp = deps.getWarp();
    if (disposed || !frame) {
      return null;
    }
    if (!session || !warp || isWarpIdentity(warp)) {
      release();
      return null;
    }
    const { layerId } = session;
    const held = loaded ?? shown;
    if (held && held.layerId !== layerId) {
      release();
      lastFrame = frame;
    }
    if (session.processing) {
      return shownPreview && { layerId, preview: shownPreview };
    }
    const source = describeSource(layerId, warpSourceRect(warp));
    if (source && loaded?.token !== source.token) {
      load(layerId, source);
    }
    if (!loaded || loaded.status === 'failed') {
      return null;
    }
    const result = shownPreview && { layerId, preview: shownPreview };
    const current = shown?.token === loaded.token ? shown.target : null;
    // A warp whose render failed at rest stays failed, rather than alternating a draft and a failing full render.
    const draft = deps.isGestureActive() || (current?.warp !== warp && failed?.warp !== warp);
    // Entirely off screen: keep what is shown rather than let the unwarped pixels draw.
    const target = targetFor(warp, loaded, frame, draft);
    if (!target) {
      return result;
    }
    if (failed && sameTarget(failed, target)) {
      return null;
    }
    failed = null;
    const rendered = inFlight ? inFlight.target : current;
    if (loaded.status === 'ready' && !covers(rendered, target)) {
      issue(loaded, target, draft);
    }
    return result;
  }

  return {
    dispose: () => {
      release();
      disposed = true;
    },
    gestureEnded: () => {
      step();
    },
    releaseSource,
    get: (frame) => {
      if (disposed) {
        return null;
      }
      lastFrame = frame;
      return step();
    },
    release,
  };
};
