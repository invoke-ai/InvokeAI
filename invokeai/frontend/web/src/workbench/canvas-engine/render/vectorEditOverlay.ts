import type { Mat2d } from '@workbench/canvas-engine/types';
import type { VectorEditSession } from '@workbench/canvas-engine/vectorEditState';

import { applyToPoint, multiply } from '@workbench/canvas-engine/math/mat2d';
import { transformBounds } from '@workbench/canvas-engine/math/rect';
import { vectorHandleLayout } from '@workbench/canvas-engine/math/vectorHandleLayout';

import type { RasterSurface } from './raster';

export interface VectorEditOverlay {
  session: VectorEditSession;
  matrix: Mat2d;
  opacity: number;
}

/** Editable anchors/handles use screen-sized hit targets; guide curves are drawn by vectorGuides. */
export const drawVectorEditOverlay = (
  ctx: RasterSurface['ctx'],
  view: Mat2d,
  overlay: VectorEditOverlay | null
): void => {
  if (!overlay) {
    return;
  }
  const { session } = overlay;
  if (session.pathTransform) {
    return;
  }
  const matrix = multiply(view, overlay.matrix);
  const selected = new Set(session.selectedPoints.map((ref) => `${ref.pathId}:${ref.pointIndex}`));
  const active = session.selectedPoints.at(-1);
  ctx.save();
  const alpha = ctx.globalAlpha;
  ctx.globalAlpha *= overlay.opacity;
  ctx.setLineDash([]);
  ctx.lineWidth = 1;
  ctx.strokeStyle = 'rgba(90, 175, 255, 0.75)';
  for (const ref of session.selectedPoints) {
    const path = session.paths.find((path) => path.id === ref.pathId);
    const point = path?.points[ref.pointIndex];
    if (!path || !point) {
      continue;
    }
    const anchor = applyToPoint(matrix, point.anchor);
    const handles = vectorHandleLayout(path, ref.pointIndex, matrix);
    for (const p of [handles.inHandle, handles.outHandle]) {
      if (!p) {
        continue;
      }
      ctx.beginPath();
      ctx.moveTo(anchor.x, anchor.y);
      ctx.lineTo(p.x, p.y);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(p.x, p.y, 3.5, 0, Math.PI * 2);
      ctx.fillStyle = '#fff';
      ctx.fill();
      ctx.stroke();
    }
  }
  for (const path of session.paths) {
    path.points.forEach((point, pointIndex) => {
      const isSelected = selected.has(`${path.id}:${pointIndex}`);
      const isActive = active?.pathId === path.id && active.pointIndex === pointIndex;
      const p = applyToPoint(matrix, point.anchor);
      ctx.beginPath();
      const endpoint = !path.isClosed && (pointIndex === 0 || pointIndex === path.points.length - 1);
      if (endpoint || point.type === 'corner') {
        ctx.moveTo(p.x, p.y - 6);
        ctx.lineTo(p.x + 6, p.y);
        ctx.lineTo(p.x, p.y + 6);
        ctx.lineTo(p.x - 6, p.y);
        ctx.closePath();
      } else if (point.type === 'symmetric') {
        ctx.rect(p.x - 5, p.y - 5, 10, 10);
      } else {
        ctx.arc(p.x, p.y, 5, 0, Math.PI * 2);
      }
      ctx.lineWidth = 2;
      ctx.fillStyle = isActive
        ? 'rgba(90, 175, 255, 1)'
        : isSelected
          ? 'rgba(90, 175, 255, 0.55)'
          : 'rgba(255, 255, 255, 0.95)';
      ctx.strokeStyle = isActive ? '#3ed684' : isSelected ? 'rgba(255, 255, 255, 0.9)' : 'rgba(90, 175, 255, 1)';
      ctx.fill();
      ctx.stroke();
      if (point.taperMarked) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 1.75, 0, Math.PI * 2);
        ctx.fillStyle = '#102335';
        ctx.fill();
      }
    });
  }
  ctx.globalAlpha = alpha;
  if (session.selectionRect) {
    const rect = transformBounds(view, session.selectionRect);
    ctx.fillStyle = 'rgba(90, 175, 255, 0.12)';
    ctx.strokeStyle = 'rgba(90, 175, 255, 0.9)';
    ctx.lineWidth = 1;
    ctx.fillRect(rect.x, rect.y, rect.width, rect.height);
    ctx.strokeRect(rect.x, rect.y, rect.width, rect.height);
  }
  ctx.restore();
};
