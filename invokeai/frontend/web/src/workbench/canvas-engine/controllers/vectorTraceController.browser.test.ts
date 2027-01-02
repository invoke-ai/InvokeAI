import { documentFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { stackTopAnchor } from '@workbench/canvas-engine/document/insertionAnchors.testStub';
import { createVectorLayer } from '@workbench/canvas-engine/document/vectorLayerFactories';
import { anchorsToBezierPoints } from '@workbench/canvas-engine/math/bezierPath';
import { evaluateBezierSegment } from '@workbench/canvas-engine/math/rect';
import { createDomRasterBackend } from '@workbench/canvas-engine/render/raster';
import { describe, expect, it } from 'vitest';

import { createLayerOperationHarness } from './layerOperationHarness.testing';
import { traceVectorLayer } from './vectorTraceController';

describe('vector Trace/Fill pixels', () => {
  it('rounds the closing corner of a closed marked stroke', async () => {
    const layer = createVectorLayer({ id: 'v', name: 'Vector' });
    layer.strokeWidth = 20;
    layer.traceTaperMode = 'marked';
    layer.traceTaper = 10;
    const points = anchorsToBezierPoints([
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 100 },
      { x: 0, y: 100 },
    ]);
    points[2]!.taperMarked = true;
    layer.paths = [{ id: 'square', name: null, points, isClosed: true }];
    const h = createLayerOperationHarness(documentFrom([layer], 'v'), { backend: createDomRasterBackend() });
    try {
      expect(
        await traceVectorLayer({
          document: h.document(),
          layerId: 'v',
          id: 'trace',
          ctx: h.ctx,
          backend: h.backend,
          anchor: stackTopAnchor(h.ctx.projectId),
          isCurrent: () => true,
        })
      ).toEqual({ status: 'committed' });
      const { surface, rect } = h.installed[0]!;
      expect(surface.ctx.getImageData(-5 - rect.x, -5 - rect.y, 1, 1).data[3]).toBe(255);
    } finally {
      h.ctx.dispose();
      h.layers.dispose();
    }
  });
  it.each(['percent', 'width'] as const)(
    'uses the %s length unit between marked nodes and at unmarked ends',
    async (unit) => {
      const layer = createVectorLayer({ id: 'v', name: 'Vector' });
      layer.strokeWidth = 20;
      layer.traceTaperMode = 'marked';
      layer.traceTaper = unit === 'width' ? 30 : 100;
      layer.traceTaperLengthUnit = unit;
      layer.traceTaperMinWidth = 25;
      const points = anchorsToBezierPoints([
        { x: 0, y: 0 },
        { x: 125, y: 0 },
        { x: 165, y: 0 },
        { x: 250, y: 0 },
      ]);
      points[1]!.taperMarked = true;
      points[2]!.taperMarked = true;
      layer.paths = [{ id: 'path', name: null, points, isClosed: false }];
      const h = createLayerOperationHarness(documentFrom([layer], 'v'), { backend: createDomRasterBackend() });
      try {
        expect(
          await traceVectorLayer({
            document: h.document(),
            layerId: 'v',
            id: 'trace',
            ctx: h.ctx,
            backend: h.backend,
            anchor: stackTopAnchor(h.ctx.projectId),
            isCurrent: () => true,
          })
        ).toEqual({ status: 'committed' });
        const { surface, rect } = h.installed[0]!;
        const alpha = (x: number, y: number) => surface.ctx.getImageData(x - rect.x, y - rect.y, 1, 1).data[3];
        expect([alpha(25, 6), alpha(225, 6), alpha(125, 1), alpha(125, -2)]).toEqual([255, 255, 255, 255]);
        expect([alpha(125, 6), alpha(125, -7)]).toEqual([0, 0]);
        expect(alpha(145, 8)).toBe(unit === 'percent' ? 255 : 0);
        expect(alpha(1, 8)).toBe(255);
        expect(alpha(45, 8)).toBe(unit === 'percent' ? 0 : 255);
      } finally {
        h.ctx.dispose();
        h.layers.dispose();
      }
    }
  );
  it.each([false, true])('centers both stroke edges on a long curved spline (Taper ends: %s)', async (taper) => {
    const layer = createVectorLayer({ id: 'v', name: 'Vector' });
    layer.strokeWidth = 16;
    layer.traceTaperEnds = taper;
    layer.traceTaper = 5;
    const [start, end] = anchorsToBezierPoints([
      { x: 0, y: 0 },
      { x: 480, y: 820 },
    ]);
    const from = { ...start!, outHandle: { x: -330, y: 0 } };
    const to = { ...end!, inHandle: { x: 1400, y: 320 } };
    layer.paths = [{ id: 'curve', name: null, isClosed: false, points: [from, to] }];
    const h = createLayerOperationHarness(documentFrom([layer], 'v'), { backend: createDomRasterBackend() });
    try {
      expect(
        await traceVectorLayer({
          document: h.document(),
          layerId: 'v',
          ctx: h.ctx,
          backend: h.backend,
          id: 'trace',
          anchor: stackTopAnchor(h.ctx.projectId),
          isCurrent: () => true,
        })
      ).toEqual({ status: 'committed' });
      const { surface, rect } = h.installed[0]!;
      const pixels = surface.ctx.getImageData(0, 0, rect.width, rect.height).data;
      const deviations: { t: number; offset: number; alpha: number }[] = [];
      for (let i = 25; i <= 80; i++) {
        const t = i / 100;
        const point = evaluateBezierSegment(from, to, t);
        const next = evaluateBezierSegment(from, to, t + 0.0001);
        const dx = next.x - point.x;
        const dy = next.y - point.y;
        const magnitude = Math.hypot(dx, dy);
        for (const offset of [-10, -6, 0, 6, 10]) {
          const x = Math.floor(point.x - (dy * offset) / magnitude) - rect.x;
          const y = Math.floor(point.y + (dx * offset) / magnitude) - rect.y;
          const alpha = pixels[(y * rect.width + x) * 4 + 3]!;
          if (Math.abs(offset) === 10 ? alpha > 16 : alpha < 224) {
            deviations.push({ t, offset, alpha });
          }
        }
      }
      expect(deviations).toEqual([]);
    } finally {
      h.ctx.dispose();
      h.layers.dispose();
    }
  });
  it('fills an intersecting open path without painting its tails and retains vector geometry', async () => {
    const layer = createVectorLayer({ id: 'v', name: 'Vector' });
    layer.fillEnabled = true;
    layer.strokeEnabled = false;
    layer.fillColor = '#ff0000';
    layer.paths = [
      {
        id: 'p',
        name: null,
        isClosed: false,
        points: anchorsToBezierPoints([
          { x: -20, y: -20 },
          { x: 20, y: 20 },
          { x: -20, y: 20 },
          { x: 20, y: -20 },
        ]),
      },
    ];
    const h = createLayerOperationHarness(documentFrom([layer], 'v'), { backend: createDomRasterBackend() });
    const doc = h.document();
    try {
      expect(
        await traceVectorLayer({
          document: doc,
          layerId: 'v',
          appearance: true,

          ctx: h.ctx,
          backend: h.backend,
          id: 'output',
          anchor: stackTopAnchor(h.ctx.projectId),
          isCurrent: () => h.document() === doc,
        })
      ).toEqual({ status: 'committed' });
      const entry = h.installed[0]!;
      const rgba = (x: number, y: number) =>
        Array.from(
          entry.surface.ctx.getImageData(Math.round(x - entry.rect.x), Math.round(y - entry.rect.y), 1, 1).data
        );
      expect(rgba(0, 10)).toEqual([255, 0, 0, 255]);
      expect(rgba(0, -10)[3]).toBe(0);
      expect(h.document().stacks.vector).toBe(doc.stacks.vector);
      expect(h.document().selectedLayerId).toBe('v');
    } finally {
      h.ctx.dispose();
      h.layers.dispose();
    }
  });
  it('applies stroke opacity once at crossings, with independent fill', async () => {
    const layer = createVectorLayer({ id: 'v', name: 'Vector' });
    layer.fillEnabled = true;
    layer.fillColor = '#00ff00';
    layer.strokeColor = '#0000ff';
    layer.strokeWidth = 8;
    layer.strokeOpacity = 50;
    layer.paths = [
      {
        id: 'p',
        name: null,
        isClosed: true,
        points: anchorsToBezierPoints([
          { x: 0, y: 0 },
          { x: 100, y: 0 },
          { x: 100, y: 100 },
          { x: 0, y: 100 },
        ]),
      },
      {
        id: 'horizontal',
        name: null,
        isClosed: false,
        points: anchorsToBezierPoints([
          { x: 120, y: 50 },
          { x: 180, y: 50 },
        ]),
      },
      {
        id: 'vertical',
        name: null,
        isClosed: false,
        points: anchorsToBezierPoints([
          { x: 150, y: 20 },
          { x: 150, y: 80 },
        ]),
      },
    ];
    const h = createLayerOperationHarness(documentFrom([layer], 'v'), { backend: createDomRasterBackend() });
    const doc = h.document();
    try {
      expect(
        (
          await traceVectorLayer({
            document: doc,
            layerId: 'v',
            appearance: true,

            ctx: h.ctx,
            backend: h.backend,
            id: 'output',
            anchor: stackTopAnchor(h.ctx.projectId),
            isCurrent: () => h.document() === doc,
          })
        ).status
      ).toBe('committed');
      const entry = h.installed[0]!;
      const pixel = (x: number, y: number) =>
        Array.from(entry.surface.ctx.getImageData(x - entry.rect.x, y - entry.rect.y, 1, 1).data);
      expect(pixel(50, 50)).toEqual([0, 255, 0, 255]);
      expect(pixel(2, 50)).toEqual([0, 127, 128, 255]);
      expect(pixel(135, 50)).toEqual([0, 0, 255, 128]);
      expect(pixel(150, 50)).toEqual(pixel(135, 50));
    } finally {
      h.ctx.dispose();
      h.layers.dispose();
    }
  });

  it('preserves the width-relative taper of older projects', async () => {
    const layer = createVectorLayer({ id: 'v', name: 'Vector' });
    layer.fillEnabled = false;
    layer.traceTaperEnds = true;
    layer.strokeWidth = 20;
    layer.paths = [
      {
        id: 'line',
        name: null,
        isClosed: false,
        points: anchorsToBezierPoints([
          { x: 0, y: 0 },
          { x: 400, y: 0 },
        ]),
      },
    ];
    const tapered = createLayerOperationHarness(documentFrom([layer], 'v'), { backend: createDomRasterBackend() });
    const before = tapered.document();
    try {
      expect(
        (
          await traceVectorLayer({
            document: before,
            layerId: 'v',

            ctx: tapered.ctx,
            backend: tapered.backend,
            id: 'taper',
            anchor: stackTopAnchor(tapered.ctx.projectId),
            isCurrent: () => tapered.document() === before,
          })
        ).status
      ).toBe('committed');
      const entry = tapered.installed[0]!;
      const alpha = (x: number) => entry.surface.ctx.getImageData(x - entry.rect.x, -entry.rect.y, 1, 1).data[3]!;
      expect(alpha(200)).toBe(255);
      // Old projects use six stroke widths (120 px), not half of this 400 px path.
      expect(entry.surface.ctx.getImageData(100 - entry.rect.x, 8 - entry.rect.y, 1, 1).data[3]).toBe(255);
      expect(alpha(1)).toBeLessThan(alpha(200));
    } finally {
      tapered.ctx.dispose();
      tapered.layers.dispose();
    }
  });
});

it('uses each layer’s stroke color and width for individual path rendering', async () => {
  const paths = [
    {
      id: 'line',
      name: null,
      isClosed: false,
      points: anchorsToBezierPoints([
        { x: 0, y: 0 },
        { x: 100, y: 0 },
      ]),
    },
  ];
  const thin = { ...createVectorLayer({ id: 'thin', name: 'Thin' }), paths, strokeColor: '#ff0000', strokeWidth: 4 };
  const thick = {
    ...createVectorLayer({ id: 'thick', name: 'Thick' }),
    paths,
    strokeColor: '#0000ff',
    strokeWidth: 20,
    transform: { ...thin.transform, scaleY: 0.5 },
  };
  for (const [id, expected, edgeAlpha] of [
    ['thin', [255, 0, 0, 255], 0],
    ['thick', [0, 0, 255, 255], 255],
  ] as const) {
    const h = createLayerOperationHarness(documentFrom([thin, thick], id), {
      backend: createDomRasterBackend(),
    });
    const document = h.document();
    try {
      expect(
        await traceVectorLayer({
          document,
          layerId: id,
          pathId: 'line',
          ctx: h.ctx,
          backend: h.backend,
          id: 'raster',
          anchor: stackTopAnchor(h.ctx.projectId),
          isCurrent: () => h.document() === document,
        })
      ).toEqual({ status: 'committed' });
      const entry = h.installed[0]!;
      expect(h.document().stacks.raster[0]).toMatchObject({ transform: { scaleX: 1, scaleY: 1 } });
      const pixel = (y: number) =>
        Array.from(entry.surface.ctx.getImageData(50 - entry.rect.x, y - entry.rect.y, 1, 1).data);
      expect(pixel(0)).toEqual(expected);
      expect(pixel(4)[3]).toBe(edgeAlpha);
      const { data } = entry.surface.ctx.getImageData(50 - entry.rect.x, 0, 1, entry.rect.height);
      const occupiedRows = data.filter((alpha, index) => index % 4 === 3 && alpha > 0).length;
      expect(occupiedRows).toBe(id === 'thick' ? 20 : 4);
    } finally {
      h.ctx.dispose();
      h.layers.dispose();
    }
  }
});
