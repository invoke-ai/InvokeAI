import type { QueueBackendGraph } from '@features/queue/contracts';

import { toModelIdentifier } from '@features/generation/graph';

export const REMOVE_BACKGROUND_NODE_ID = 'birefnet_remove_background';

type BiRefNetModel = Parameters<typeof toModelIdentifier>[0];

/**
 * One `birefnet_remove_background` node over a gallery image: the cut-out, with soft alpha, is saved to the board at
 * the model's own resolution. `boardId` null or `'none'` leaves it Uncategorized.
 */
export const buildRemoveBackgroundGraph = ({
  boardId,
  imageName,
  model,
}: {
  boardId: string | null;
  imageName: string;
  model: BiRefNetModel;
}): QueueBackendGraph => ({
  edges: [],
  id: 'remove-background-graph',
  nodes: {
    [REMOVE_BACKGROUND_NODE_ID]: {
      id: REMOVE_BACKGROUND_NODE_ID,
      type: 'birefnet_remove_background',
      ...(boardId !== null && boardId !== 'none' ? { board: { board_id: boardId } } : {}),
      image: { image_name: imageName },
      is_intermediate: false,
      model: toModelIdentifier(model),
      resolution: 0,
      use_cache: false,
    },
  },
});
