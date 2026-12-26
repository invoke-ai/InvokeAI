import { describe, expect, it } from 'vitest';

import {
  composeEditBoxPrompt,
  type EditBox,
  fromEditBoxRows,
  parseEditBoxes,
  stripEditBoxPrompt,
  toEditBoxRect,
  toEditBoxRows,
} from './editBoxes';

const BOXES: EditBox[] = [
  { action: 'keep', box: [0, 0, 300, 1000], description: 'a blue sky', id: 'box_1' },
  { action: 'move', box: [500, 150, 850, 350], description: 'a knight', id: 'box_2', target: [194, 55, 544, 255] },
  { action: 'change', box: [817, 120, 950, 167], description: 'a cyberpunk dog', id: 'box_3' },
  { action: 'remove', box: [265, 40, 855, 400], description: 'an orange cat', id: 'box_4' },
];

describe('FLUX.3 edit boxes', () => {
  it('places a drag on the grid as [top, left, bottom, right], whichever corner it started from', () => {
    expect(toEditBoxRect({ x1: 300, x2: 100, y1: 50, y2: 150 }, { height: 200, width: 400 })).toEqual([
      250, 250, 750, 750,
    ]);
    // A box always keeps one grid step, which the reference requires.
    expect(toEditBoxRect({ x1: 400, x2: 400, y1: 0, y2: 0 }, { height: 200, width: 400 })).toEqual([0, 999, 1, 1000]);
  });

  it('writes the rows of the reference edit form, with the spacing of json.dumps after one space', () => {
    expect(composeEditBoxPrompt('Remove the cat <box_4>.', [BOXES[3]!])).toBe(
      'Remove the cat <box_4>. [{"id": "box_4", "from": "ref_image_0", "src_bbox": [265, 40, 855, 400], "tgt_bbox": null, "desc": "an orange cat"}]'
    );
    expect(toEditBoxRows(BOXES).map(({ from, src_bbox, tgt_bbox }) => ({ from, src_bbox, tgt_bbox }))).toEqual([
      { from: 'ref_image_0', src_bbox: [0, 0, 300, 1000], tgt_bbox: [0, 0, 300, 1000] },
      { from: 'ref_image_0', src_bbox: [500, 150, 850, 350], tgt_bbox: [194, 55, 544, 255] },
      { from: 'target', src_bbox: null, tgt_bbox: [817, 120, 950, 167] },
      { from: 'ref_image_0', src_bbox: [265, 40, 855, 400], tgt_bbox: null },
    ]);
    expect(composeEditBoxPrompt('Make it evening.', [])).toBe('Make it evening.');
  });

  it('reads a recorded table back as the boxes, and the prompt back as the instruction', () => {
    const prompt = composeEditBoxPrompt('Edit <box_1> <box_2> <box_3> <box_4>.', BOXES);
    const boxes = fromEditBoxRows(JSON.parse(JSON.stringify(toEditBoxRows(BOXES))));

    expect(boxes).toEqual(BOXES);
    expect(stripEditBoxPrompt(prompt, boxes!)).toBe('Edit <box_1> <box_2> <box_3> <box_4>.');
    // A prompt edited after the fact keeps its text.
    expect(stripEditBoxPrompt(`${prompt} more`, boxes!)).toBe(`${prompt} more`);
  });

  it.each([
    ['a box of 0-1 fractions', [{ ...BOXES[0], box: [0, 0, 1, 1] }]],
    ['a box without area', [{ ...BOXES[0], box: [100, 100, 100, 400] }]],
    ['a target on a box that does not move', [{ ...BOXES[0], target: [0, 0, 300, 1000] }]],
    ['a repeated id', [BOXES[0], BOXES[0]]],
  ])('refuses %s', (_name, value) => {
    expect(parseEditBoxes(value)).toBeNull();
  });
});
