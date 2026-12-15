import { describe, expect, it } from 'vitest';

import type { WarpMesh } from './warpContracts';

import {
  anchorControlIndex,
  anchorHandles,
  anchorIndex,
  dragMeshSurface,
  evaluateMesh,
  identityMesh,
  moveMeshAnchors,
  moveMeshHandle,
  removeMeshSplit,
  splitMesh,
} from './warpMesh';
import { presetMesh } from './warpPresets';

const SAMPLES = [-0.05, 0, 0.13, 0.37, 0.5, 0.71, 0.99, 1, 1.05];

const expectSameSurface = (a: WarpMesh, b: WarpMesh): void => {
  for (const u of SAMPLES) {
    for (const v of SAMPLES) {
      const pa = evaluateMesh(a, u, v);
      const pb = evaluateMesh(b, u, v);
      expect(pa.x).toBeCloseTo(pb.x, 12);
      expect(pa.y).toBeCloseTo(pb.y, 12);
    }
  }
};

const bent = presetMesh(
  { bend: 60, horizontal: 20, orientation: 'horizontal', style: 'flag', vertical: -10 },
  {
    height: 80,
    width: 200,
  }
);

describe('warp mesh', () => {
  it('evaluates the identity mesh to the frame point', () => {
    const mesh = identityMesh(3, 2);
    for (const u of SAMPLES) {
      for (const v of SAMPLES) {
        const p = evaluateMesh(mesh, u, v);
        expect(Math.abs(p.x - u)).toBeLessThanOrEqual(1e-12);
        expect(Math.abs(p.y - v)).toBeLessThanOrEqual(1e-12);
      }
    }
  });

  it('splits without changing the surface, and removing the split restores the mesh', () => {
    const split = splitMesh(splitMesh(bent, 'u', 0.3), 'v', 0.6);
    expect(split.us).toEqual([0, 0.3, 1]);
    expect(split.vs).toEqual([0, 0.6, 1]);
    expectSameSurface(split, bent);

    const restored = removeMeshSplit(removeMeshSplit(split, 'v', 1), 'u', 1);
    expect(restored.us).toEqual([0, 1]);
    restored.points.forEach((p, k) => {
      expect(p.x).toBeCloseTo(bent.points[k]!.x, 12);
      expect(p.y).toBeCloseTo(bent.points[k]!.y, 12);
    });
    expect(splitMesh(split, 'u', 0.31)).toBe(split);
    expect(removeMeshSplit(split, 'u', 0)).toBe(split);
  });

  it('moves anchors with their handles and twist points, a shared point once', () => {
    const mesh = identityMesh(2, 1);
    const moved = moveMeshAnchors(mesh, [anchorIndex(mesh, 0, 0), anchorIndex(mesh, 1, 0)], { x: 0.1, y: 0 });
    const shifted = moved.points.flatMap((p, k) => (p.x !== mesh.points[k]!.x ? [k] : []));
    expect(shifted).toEqual([0, 1, 2, 3, 4, 7, 8, 9, 10, 11]);
    shifted.forEach((k) => expect(moved.points[k]!.x).toBeCloseTo(mesh.points[k]!.x + 0.1, 12));
  });

  it('turns the opposite handle of a unison anchor to stay collinear with its own length', () => {
    const mesh = identityMesh(2, 1);
    const anchor = anchorIndex(mesh, 1, 0);
    const pivot = mesh.points[anchorControlIndex(mesh, anchor)]!;
    const [left, right] = anchorHandles(mesh, anchor).filter((k) => mesh.points[k]!.y === pivot.y);
    const moved = moveMeshHandle(mesh, right!, { x: 0, y: 0.2 });
    const r = moved.points[right!]!;
    const l = moved.points[left!]!;
    const cross = (r.x - pivot.x) * (l.y - pivot.y) - (r.y - pivot.y) * (l.x - pivot.x);
    expect(cross).toBeCloseTo(0, 12);
    expect(Math.hypot(l.x - pivot.x, l.y - pivot.y)).toBeCloseTo(1 / 6, 12);
    expect((l.x - pivot.x) * (r.x - pivot.x)).toBeLessThan(0);
  });

  it('surface drag pins the anchors and follows the pointer except next to an anchor', () => {
    const start = splitMesh(bent, 'u', 0.5);
    const delta = { x: 0.07, y: -0.04 };
    const length = Math.hypot(delta.x, delta.y);
    const follow = (uv: { x: number; y: number }, dragged: WarpMesh): number => {
      const before = evaluateMesh(start, uv.x, uv.y);
      const after = evaluateMesh(dragged, uv.x, uv.y);
      return ((after.x - before.x) * delta.x + (after.y - before.y) * delta.y) / length ** 2;
    };

    const centre = { x: 0.75, y: 0.5 };
    const dragged = dragMeshSurface(start, centre, delta);
    expect(follow(centre, dragged)).toBeGreaterThanOrEqual(0.8);
    expect(follow(centre, dragged)).toBeLessThanOrEqual(1);
    for (let anchor = 0; anchor < start.independent.length; anchor++) {
      const k = anchorControlIndex(start, anchor);
      expect(dragged.points[k]).toEqual(start.points[k]);
    }

    const nearSharedAnchor = { x: 0.52, y: 0.03 };
    const pulled = dragMeshSurface(start, nearSharedAnchor, delta);
    expect(follow(nearSharedAnchor, pulled)).toBeLessThan(0.9);
    pulled.points.forEach((p, k) => {
      expect(Math.hypot(p.x - start.points[k]!.x, p.y - start.points[k]!.y)).toBeLessThanOrEqual(4 * length);
    });
  });
});
