/**
 * Engine-owned, unpersisted selection state uses snapshots for undo. The bounded document-space alpha mask is
 * authoritative for clipping and boolean operations; paths serve only ants rendering.
 *
 * Replace uses its path; boolean operations retrace actual mask edges. Add may fall back to source paths when stub
 * pixels cannot be read; empty subtract/intersect results clear selection. Replace/add emptiness is structural, while
 * subtract/intersect inspect alpha.
 *
 * `applyMask` reserves its working memory from the raster budget before it allocates; no other change reserves, and the
 * resident mask is not accounted. Tracing stops at an edge limit: `applyMask` then refuses, while `replaceMask` and
 * boolean commits keep their exact mask and outline the selection bounds. Replace commits, `selectAll` and `invert` never
 * trace.
 */

import type { CreatePath2D } from '@workbench/canvas-engine/freehand';
import type { RasterBackend, RasterSurface } from '@workbench/canvas-engine/render/raster';
import type { PlacedSurface, Rect, SelectionOp, Vec2 } from '@workbench/canvas-engine/types';

import { intersect, isEmpty, roundOut, union } from '@workbench/canvas-engine/math/rect';
import { traceMaskOutlinePath } from '@workbench/canvas-engine/selection/maskOutline';
import { rectPathData } from '@workbench/canvas-engine/selection/selectionPaths';

/** A committed selection contribution: the closed path and the op it applied. */
export interface SelectionCommit {
  path: Path2D;
  /** The path's document-space bounds (used to maintain the selection bounds cheaply). */
  bounds: Rect;
  op: SelectionOp;
}

/**
 * A restorable capture of the selection: the mask's alpha plane over `rect` plus the bookkeeping the mask alone cannot
 * recover. Alpha-only keeps a full-document capture at one byte per pixel; the mask is white by contract.
 */
export interface SelectionSnapshot {
  readonly alpha: Uint8ClampedArray<ArrayBuffer> | null;
  readonly rect: Rect | null;
  readonly commits: readonly SelectionCommit[];
  readonly bounds: Rect | null;
  readonly selected: boolean;
}

/**
 * `empty`: the surface has no coverage; `no-selection`: nothing to subtract from. Neither changes the selection.
 * `over-budget`: the raster budget lacks the working memory, or history could never keep the step. `too-detailed`: the
 * resulting outline passes the edge limit. `busy` comes only from the history wrapper. All three leave the selection as it
 * was.
 */
export type ApplyMaskOutcome = 'applied' | 'empty' | 'no-selection' | 'busy' | 'over-budget' | 'too-detailed';

export interface SelectionState {
  /** Whether a selection currently exists (drives clip/fill/ants gating). */
  hasSelection(): boolean;
  /** The selection's document-space bounds, or `null` when empty. */
  bounds(): Rect | null;
  /** Document-space mask surface and extent, or null when empty. */
  mask(): PlacedSurface | null;
  /** The committed path outlines, for marching-ants rendering. */
  antsPaths(): readonly Path2D[];
  /** True if `p` (document space) is inside the selection. Cheap 1×1 read; `false` when empty. */
  containsPoint(p: Vec2): boolean;
  /** Applies a committed lasso path against the mask with the given boolean op. */
  commit(commit: SelectionCommit): void;
  /** Replaces the selection with an alpha-bearing surface placed in document space. */
  replaceMask(mask: PlacedSurface): void;
  /** Replaces, adds or subtracts an alpha-bearing document-space surface, keeping its partial coverage. */
  applyMask(mask: PlacedSurface, op: Exclude<SelectionOp, 'intersect'>): ApplyMaskOutcome;
  /**
   * The mask extent {@link applyMask} would allocate for the same arguments, or null when the source has no pixels or
   * there is nothing to subtract from.
   */
  applyMaskExtent(mask: PlacedSurface, op: Exclude<SelectionOp, 'intersect'>): Rect | null;
  /** Selects the whole `domain` rectangle (the engine passes `content ∪ bbox`). */
  selectAll(domain: Rect): void;
  /** Complements within a bounded domain; empty selection selects it. Engine domain is content union bbox. */
  invert(domain: Rect): void;
  clear(): void;
  /** Captures the selection for a later {@link restore}; the capture is immutable and detached. */
  snapshot(): SelectionSnapshot;
  /** Reinstates a captured selection exactly, notifying like any other mutation. */
  restore(snapshot: SelectionSnapshot): void;
  /** Moves on every change notification, a repeated deselect included; equal values mean nothing happened between. */
  revision(): number;
  /** Releases the mask surface reference. */
  dispose(): void;
}

export interface SelectionStateDeps {
  backend: RasterBackend;
  createPath2D: CreatePath2D;
  /** Current document pixel size (the mask surface size), or `null` when no document. */
  getDocumentSize(): { width: number; height: number } | null;
  /** Reserves raster working memory until released; null when it does not fit. */
  reserveRaster(bytes: number): { release(): void } | null;
  /** Boundary edges an outline may have; the tracer's own limit when omitted. */
  outlineEdgeLimit?: number;
  /** Called after every mutation (engine syncs the `hasSelection` store + overlay/ants). */
  onChange(): void;
}

const MASK_FILL = '#ffffff';

/** `ImageData` is absent on the node raster stub; a structural stand-in carries the same fields. */
const createImageData = (data: Uint8ClampedArray<ArrayBuffer>, width: number, height: number): ImageData =>
  typeof ImageData === 'undefined'
    ? ({ colorSpace: 'srgb', data, height, width } as ImageData)
    : new ImageData(data, width, height);

const hasAnyAlpha = (data: Uint8ClampedArray): boolean => {
  for (let index = 3; index < data.length; index += 4) {
    if (data[index] !== 0) {
      return true;
    }
  }
  return false;
};

const alphaOf = (pixels: ImageData): Uint8ClampedArray<ArrayBuffer> => {
  const alpha = new Uint8ClampedArray(pixels.width * pixels.height);
  for (let index = 0; index < alpha.length; index += 1) {
    alpha[index] = pixels.data[index * 4 + 3] ?? 0;
  }
  return alpha;
};

/** Expands an alpha plane back into the mask's white-with-coverage pixels. */
const pixelsOf = (alpha: Uint8ClampedArray<ArrayBuffer>, width: number, height: number): ImageData => {
  const data = new Uint8ClampedArray(alpha.length * 4).fill(255);
  for (let index = 0; index < alpha.length; index += 1) {
    data[index * 4 + 3] = alpha[index] ?? 0;
  }
  return createImageData(data, width, height);
};

/**
 * The coverage's edge as path data: '' without any coverage, null past the edge limit. Coverage that is faint throughout
 * is traced as a whole.
 */
const traceOutline = (pixels: ImageData, origin: Vec2, edgeLimit?: number): string | null => {
  if (!hasAnyAlpha(pixels.data)) {
    return '';
  }
  const outline = traceMaskOutlinePath(pixels, origin, undefined, edgeLimit);
  return outline === '' ? traceMaskOutlinePath(pixels, origin, 1, edgeLimit) : outline;
};

const sameSize = (left: { width: number; height: number }, right: { width: number; height: number }): boolean =>
  left.width === right.width && left.height === right.height;

/**
 * What `applyMask` allocates at a known size: the source readback, the staged surface and its readback, the tracer's
 * corner grid (a faint mask's second trace replaces the first) and the alpha plane. The tracer's vertex list and path are
 * not counted: they follow the edge, and the tracer's edge limit bounds them.
 */
const applyMaskBytes = (source: RasterSurface, extent: Rect, readsBack: boolean): number => {
  const pixels = extent.width * extent.height;
  const cornerGrid = (extent.width + 1) * (extent.height + 1);
  return source.width * source.height * 4 + pixels * (readsBack ? 8 : 4) + cornerGrid + pixels;
};

/** Builds a closed rectangle `Path2D` (document space) via the injected factory. */
const rectPath = (createPath2D: CreatePath2D, r: Rect): Path2D => createPath2D(rectPathData(r));

/** The canvas composite op that realizes each boolean selection op on the mask. */
const compositeForOp = (op: SelectionOp): GlobalCompositeOperation => {
  switch (op) {
    case 'add':
    case 'replace':
      return 'source-over';
    case 'subtract':
      return 'destination-out';
    case 'intersect':
      return 'destination-in';
  }
};

export const createSelectionState = (deps: SelectionStateDeps): SelectionState => {
  const { backend, createPath2D, getDocumentSize, onChange, outlineEdgeLimit, reserveRaster } = deps;

  let mask: RasterSurface | null = null;
  // The mask surface's document-space bounds (its origin/extent). The mask is bounded to the selection, not the
  // document — surface pixel (sx,sy) maps to document (maskRect.x+sx, maskRect.y+sy).
  let maskRect: Rect | null = null;
  let commits: SelectionCommit[] = [];
  let selectionBounds: Rect | null = null;
  let selected = false;
  // The last capture stays valid until the next mutation, so a before/after change reads the mask back once, not twice.
  let cachedSnapshot: SelectionSnapshot | null = null;

  let revision = 0;

  const changed = (captured: SelectionSnapshot | null = null): void => {
    revision += 1;
    cachedSnapshot = captured;
    onChange();
  };

  /** Ensure integer mask bounds, preserving old pixels at their shifted offset when growing. */
  const ensureMask = (rect: Rect): RasterSurface => {
    const want: Rect = roundOut(rect);
    if (!mask || !maskRect) {
      mask = backend.createSurface(Math.max(0, want.width), Math.max(0, want.height));
      maskRect = want;
      return mask;
    }
    const grown = union(maskRect, want);
    if (
      grown.x === maskRect.x &&
      grown.y === maskRect.y &&
      grown.width === maskRect.width &&
      grown.height === maskRect.height
    ) {
      return mask;
    }
    // Grow, preserving old pixels at their new offset (snapshot before resize).
    let snapshot: ImageData | null = null;
    if (maskRect.width > 0 && maskRect.height > 0) {
      snapshot = mask.ctx.getImageData(0, 0, maskRect.width, maskRect.height);
    }
    mask.resize(grown.width, grown.height);
    if (snapshot) {
      mask.ctx.putImageData(snapshot, maskRect.x - grown.x, maskRect.y - grown.y);
    }
    maskRect = grown;
    return mask;
  };

  /** Resets the mask surface to exactly `rect` (cleared), for `replace`-style ops. */
  const resetMask = (rect: Rect): RasterSurface => {
    const want: Rect = roundOut(rect);
    if (!mask) {
      mask = backend.createSurface(Math.max(0, want.width), Math.max(0, want.height));
    } else if (mask.width !== want.width || mask.height !== want.height) {
      mask.resize(Math.max(0, want.width), Math.max(0, want.height));
    }
    maskRect = want;
    clearSurface(mask);
    return mask;
  };

  /** Draw document paths with document-to-mask translation under the boolean operation's composite mode. */
  const fillPath = (surface: RasterSurface, origin: Vec2, path: Path2D, op: GlobalCompositeOperation): void => {
    const ctx = surface.ctx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, -origin.x, -origin.y);
    ctx.globalCompositeOperation = op;
    ctx.globalAlpha = 1;
    ctx.fillStyle = MASK_FILL;
    ctx.fill(path);
    ctx.restore();
  };

  const clearSurface = (surface: RasterSurface): void => {
    const ctx = surface.ctx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.clearRect(0, 0, surface.width, surface.height);
    ctx.restore();
  };

  const clear = (): void => {
    commits = [];
    selectionBounds = null;
    selected = false;
    if (mask) {
      clearSurface(mask);
    }
    changed();
  };

  /** Detaches the old surface: a fallible in-place clear after changing logical flags would break atomicity. */
  const publishEmpty = (): void => {
    mask = null;
    maskRect = null;
    commits = [];
    selectionBounds = null;
    selected = false;
    changed();
  };

  const replaceMask = (next: PlacedSurface): void => {
    const rect = roundOut(next.rect);
    if (isEmpty(rect) || next.surface.width <= 0 || next.surface.height <= 0) {
      publishEmpty();
      return;
    }

    const source = next.surface.ctx.getImageData(0, 0, next.surface.width, next.surface.height);
    if (!hasAnyAlpha(source.data)) {
      publishEmpty();
      return;
    }
    if (publishReplacement(rect, next.surface, source, 'outline-bounds') === 'empty') {
      publishEmpty();
    }
  };

  const publishReplacement = (
    rect: Rect,
    surface: RasterSurface,
    source: ImageData,
    whenTooDetailed: 'refuse' | 'outline-bounds'
  ): 'applied' | 'empty' | 'too-detailed' =>
    publishStaged(
      rect,
      rect,
      (ctx) => ctx.drawImage(surface.canvas, 0, 0),
      sameSize(source, rect) ? source : null,
      whenTooDetailed
    );

  /**
   * Draws and captures the next mask off to the side, then publishes it whole; anything that throws leaves the prior
   * selection exact. `known` spares the readback when the drawn pixels are already in hand. Only `applied` publishes.
   */
  const publishStaged = (
    rect: Rect,
    bounds: Rect,
    draw: (ctx: RasterSurface['ctx']) => void,
    known: ImageData | null,
    whenTooDetailed: 'refuse' | 'outline-bounds'
  ): 'applied' | 'empty' | 'too-detailed' => {
    const staged = backend.createSurface(rect.width, rect.height);
    let captured: SelectionSnapshot | null = null;
    try {
      draw(staged.ctx);
      const pixels = known ?? staged.ctx.getImageData(0, 0, rect.width, rect.height);
      const outline = traceOutline(pixels, rect, outlineEdgeLimit);
      if (outline === '') {
        return 'empty';
      }
      if (outline === null && whenTooDetailed === 'refuse') {
        return 'too-detailed';
      }
      const path = outline === null ? rectPath(createPath2D, bounds) : createPath2D(outline);
      captured = { alpha: alphaOf(pixels), bounds, commits: [{ bounds, op: 'replace', path }], rect, selected: true };
    } finally {
      if (!captured) {
        staged.resize(0, 0);
      }
    }
    mask = staged;
    maskRect = rect;
    commits = [...captured.commits];
    selectionBounds = bounds;
    selected = true;
    // History captures right after a change: seeding the capture means that step cannot fail on a second readback.
    changed(captured);
    return 'applied';
  };

  const currentMask = (): { bounds: Rect; mask: RasterSurface; maskRect: Rect } | null =>
    selected && mask && maskRect && selectionBounds ? { bounds: selectionBounds, mask, maskRect } : null;

  const hasNoPixels = ({ rect, surface }: PlacedSurface): boolean =>
    isEmpty(roundOut(rect)) || surface.width <= 0 || surface.height <= 0;

  const applyMaskExtent: SelectionState['applyMaskExtent'] = (next, op) => {
    if (hasNoPixels(next)) {
      return null;
    }
    const rect = roundOut(next.rect);
    const current = currentMask();
    if (op === 'subtract') {
      return current?.maskRect ?? null;
    }
    return op === 'add' && current ? union(current.maskRect, rect) : rect;
  };

  const applyMask: SelectionState['applyMask'] = (next, op) => {
    const nextRect = applyMaskExtent(next, op);
    if (!nextRect) {
      return hasNoPixels(next) ? 'empty' : 'no-selection';
    }
    const readsBack = (op !== 'replace' && currentMask() !== null) || !sameSize(next.surface, nextRect);
    const reservation = reserveRaster(applyMaskBytes(next.surface, nextRect, readsBack));
    if (!reservation) {
      return 'over-budget';
    }
    try {
      return drawMask(next, op, nextRect);
    } finally {
      reservation.release();
    }
  };

  const drawMask = (
    next: PlacedSurface,
    op: Exclude<SelectionOp, 'intersect'>,
    nextRect: Rect
  ): 'applied' | 'empty' | 'too-detailed' => {
    const rect = roundOut(next.rect);
    const current = currentMask();
    const source = next.surface.ctx.getImageData(0, 0, next.surface.width, next.surface.height);
    if (!hasAnyAlpha(source.data)) {
      return 'empty';
    }
    if (op === 'replace' || !current) {
      return publishReplacement(nextRect, next.surface, source, 'refuse');
    }
    const outcome = publishStaged(
      nextRect,
      op === 'add' ? union(current.bounds, rect) : current.bounds,
      (ctx) => {
        ctx.drawImage(current.mask.canvas, current.maskRect.x - nextRect.x, current.maskRect.y - nextRect.y);
        ctx.globalCompositeOperation = compositeForOp(op);
        ctx.drawImage(next.surface.canvas, rect.x - nextRect.x, rect.y - nextRect.y);
        ctx.globalCompositeOperation = 'source-over';
      },
      null,
      'refuse'
    );
    if (outcome === 'empty') {
      // Added coverage cannot vanish: a blank result means the browser gave an unusable canvas, as past its side limit.
      if (op === 'add') {
        throw new Error('The browser could not draw the combined selection.');
      }
      publishEmpty();
      return 'applied';
    }
    return outcome;
  };

  const commit = (next: SelectionCommit): void => {
    if (!getDocumentSize()) {
      return;
    }
    const bounds = isEmpty(next.bounds) ? null : roundOut(next.bounds);

    if (next.op === 'replace') {
      if (!bounds) {
        clear();
        return;
      }
      const surface = resetMask(bounds);
      fillPath(surface, { x: maskRect!.x, y: maskRect!.y }, next.path, 'source-over');
      commits = [next];
      selectionBounds = bounds;
      selected = true;
      changed();
      return;
    }

    if (next.op === 'intersect' && (!selected || !selectionBounds)) {
      clear();
      return;
    }

    // `add` may grow the mask to include the new path; `subtract` / `intersect` only remove, never grow.
    const surface =
      next.op === 'add' && bounds
        ? ensureMask(bounds)
        : ensureMask(selectionBounds ?? bounds ?? { height: 0, width: 0, x: 0, y: 0 });
    fillPath(surface, { x: maskRect!.x, y: maskRect!.y }, next.path, compositeForOp(next.op));

    switch (next.op) {
      case 'add':
        selectionBounds = selectionBounds && bounds ? union(selectionBounds, bounds) : (bounds ?? selectionBounds);
        selected = selected || bounds !== null;
        break;
      case 'subtract':
        // Retain conservative prior bounds; tracing determines whether coverage remains.
        break;
      case 'intersect':
        selectionBounds = selectionBounds && bounds ? intersect(selectionBounds, bounds) : null;
        selected = selectionBounds !== null;
        break;
    }

    const outline = selected ? traceCurrentOutline() : '';
    if (outline !== '') {
      const outlined = selectionBounds ?? roundOut(next.bounds);
      const path = outline === null ? rectPath(createPath2D, outlined) : createPath2D(outline);
      commits = [{ bounds: outlined, op: 'replace', path }];
    } else if (next.op === 'add') {
      commits.push(next);
    } else {
      clear();
      return;
    }
    changed();
  };

  /** The mask's true edge as path data: '' when it holds no pixels, null past the edge limit. */
  const traceCurrentOutline = (): string | null => {
    if (!mask || !maskRect || isEmpty(maskRect)) {
      return '';
    }
    const pixels = mask.ctx.getImageData(0, 0, maskRect.width, maskRect.height);
    return traceOutline(pixels, maskRect, outlineEdgeLimit);
  };

  const selectAll = (domain: Rect): void => {
    const rect = roundOut(domain);
    const surface = resetMask(rect);
    const ctx = surface.ctx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.globalAlpha = 1;
    ctx.fillStyle = MASK_FILL;
    ctx.fillRect(0, 0, surface.width, surface.height);
    ctx.restore();
    commits = [{ bounds: rect, op: 'replace', path: rectPath(createPath2D, rect) }];
    selectionBounds = rect;
    selected = !isEmpty(rect);
    changed();
  };

  const invert = (domain: Rect): void => {
    if (!selected || !mask || !maskRect) {
      selectAll(domain);
      return;
    }
    const rect = roundOut(domain);
    // Copy the placed mask into a domain-local temporary before complementing.
    const temp = backend.createSurface(Math.max(0, rect.width), Math.max(0, rect.height));
    const tctx = temp.ctx;
    tctx.setTransform(1, 0, 0, 1, 0, 0);
    tctx.globalCompositeOperation = 'source-over';
    tctx.globalAlpha = 1;
    tctx.fillStyle = MASK_FILL;
    tctx.fillRect(0, 0, temp.width, temp.height);
    tctx.globalCompositeOperation = 'destination-out';
    // Punch out the current mask at its offset within the domain.
    tctx.drawImage(mask.canvas, maskRect.x - rect.x, maskRect.y - rect.y);

    const surface = resetMask(rect);
    const ctx = surface.ctx;
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.globalCompositeOperation = 'source-over';
    ctx.drawImage(temp.canvas, 0, 0);
    ctx.restore();

    // Ants: the outer domain border plus the former outlines (now holes).
    commits = [{ bounds: rect, op: 'replace', path: rectPath(createPath2D, rect) }, ...commits];
    selectionBounds = rect;
    selected = true;
    changed();
  };

  const snapshot = (): SelectionSnapshot => {
    if (cachedSnapshot) {
      return cachedSnapshot;
    }
    const captured = selected && mask && maskRect && !isEmpty(maskRect) ? maskRect : null;
    cachedSnapshot = {
      alpha: captured ? alphaOf(mask!.ctx.getImageData(0, 0, captured.width, captured.height)) : null,
      bounds: selectionBounds,
      commits: [...commits],
      rect: captured,
      selected,
    };
    return cachedSnapshot;
  };

  const restore = (next: SelectionSnapshot): void => {
    if (next.alpha && next.rect) {
      const surface = resetMask(next.rect);
      surface.ctx.putImageData(pixelsOf(next.alpha, next.rect.width, next.rect.height), 0, 0);
    } else if (mask) {
      clearSurface(mask);
    }
    commits = [...next.commits];
    selectionBounds = next.bounds;
    selected = next.selected;
    changed(next);
  };

  const containsPoint = (p: Vec2): boolean => {
    if (!selected || !mask || !maskRect) {
      return false;
    }
    const x = Math.floor(p.x) - maskRect.x;
    const y = Math.floor(p.y) - maskRect.y;
    if (x < 0 || y < 0 || x >= mask.width || y >= mask.height) {
      return false;
    }
    const pixel = mask.ctx.getImageData(x, y, 1, 1);
    return pixel.data[3] !== undefined && pixel.data[3] > 0;
  };

  return {
    antsPaths: () => commits.map((entry) => entry.path),
    bounds: () => selectionBounds,
    applyMask,
    applyMaskExtent,
    clear,
    commit,
    containsPoint,
    dispose: () => {
      cachedSnapshot = null;
      mask = null;
      maskRect = null;
      commits = [];
      selectionBounds = null;
      selected = false;
    },
    hasSelection: () => selected,
    invert,
    mask: () => (selected && mask && maskRect ? { rect: maskRect, surface: mask } : null),
    replaceMask,
    restore,
    revision: () => revision,
    selectAll,
    snapshot,
  };
};
