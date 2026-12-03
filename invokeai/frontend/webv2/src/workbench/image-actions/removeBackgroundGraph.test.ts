import { describe, expect, it } from 'vitest';

import { buildRemoveBackgroundGraph, REMOVE_BACKGROUND_NODE_ID } from './removeBackgroundGraph';

const MODEL = { base: 'any', hash: 'h', key: 'birefnet-1', name: 'BiRefNet', path: '/x', type: 'birefnet' };

describe('buildRemoveBackgroundGraph', () => {
  it('runs one durable node on the chosen model, keeping only the identifier fields', () => {
    const node = buildRemoveBackgroundGraph({ boardId: 'board-1', imageName: 'photo.png', model: MODEL }).nodes[
      REMOVE_BACKGROUND_NODE_ID
    ];

    expect(node).toMatchObject({
      board: { board_id: 'board-1' },
      image: { image_name: 'photo.png' },
      is_intermediate: false,
      model: { base: 'any', hash: 'h', key: 'birefnet-1', name: 'BiRefNet', type: 'birefnet' },
      resolution: 0,
      type: 'birefnet_remove_background',
      use_cache: false,
    });
    expect(node?.model).not.toHaveProperty('path');
  });

  it('leaves the cut-out Uncategorized when no board is auto-adding', () => {
    for (const boardId of [null, 'none']) {
      expect(
        buildRemoveBackgroundGraph({ boardId, imageName: 'photo.png', model: MODEL }).nodes[REMOVE_BACKGROUND_NODE_ID]
      ).not.toHaveProperty('board');
    }
  });
});
