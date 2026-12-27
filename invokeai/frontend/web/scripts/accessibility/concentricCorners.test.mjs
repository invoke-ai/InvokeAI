import assert from 'node:assert/strict';
import test from 'node:test';

import { findPinchedCorners } from './concentricCorners.mjs';

const box = (label, [left, top, right, bottom], radius, { border = 0, isFilled = true } = {}) => ({
  borders: [border, border, border, border],
  bottom,
  isFilled,
  label,
  left,
  radii: [radius, radius, radius, radius],
  right,
  top,
});
const findingsFor = (outer, inner) => findPinchedCorners([{ inner, outer }]);

test('rejects an outer corner no rounder than the control it wraps', () => {
  const control = box('button', [4, 4, 64, 28], 5);

  assert.equal(findingsFor(box('island', [0, 0, 100, 32], 5), control).length, 1);
  assert.equal(findingsFor(box('island', [0, 0, 100, 32], 3), control).length, 1);
  assert.deepEqual(findingsFor(box('island', [0, 0, 100, 32], 8), control), []);

  const tile = [8, 6, 40, 38];
  assert.equal(findingsFor(box('row', [0, 0, 400, 56], 5), box('tile', tile, 5)).length, 1);
  assert.deepEqual(findingsFor(box('row', [0, 0, 400, 56], 5), box('tile', tile, 2)), []);
});

test('leaves flush, distant and square-cornered pairs alone', () => {
  assert.deepEqual(findingsFor(box('header', [0, 0, 100, 32], 8), box('title', [0, 0, 100, 20], 8)), []);
  assert.deepEqual(findingsFor(box('card', [0, 0, 200, 200], 5), box('button', [12, 12, 80, 36], 5)), []);
  assert.deepEqual(findingsFor(box('nav', [0, 0, 40, 400], 0), box('rail button', [4, 4, 36, 36], 5)), []);
});

test('compares pills by the curve they draw', () => {
  assert.deepEqual(findingsFor(box('track', [0, 0, 36, 20], 9999), box('thumb', [2, 2, 18, 18], 9999)), []);
});

test('rejects a fill rounder than the border it sits flush inside', () => {
  const frame = box('thumb', [0, 0, 44, 44], 5, { border: 2 });

  assert.equal(findingsFor(frame, box('skeleton', [0, 0, 44, 44], 5)).length, 1);
  assert.deepEqual(findingsFor(frame, box('focus target', [0, 0, 44, 44], 5, { isFilled: false })), []);
  assert.deepEqual(findingsFor(box('node', [0, 0, 44, 44], 8, { border: 1 }), box('header', [0, 0, 44, 20], 8)), []);
});
