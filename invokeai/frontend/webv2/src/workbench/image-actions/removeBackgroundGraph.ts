import type { QueueBackendGraph } from '@features/queue/contracts';

export const REMOVE_BACKGROUND_NODE_ID = 'birefnet_remove_background';

/**
 * The identifier fields of a model record; the rest of the record stays out of the graph. Built here rather than with
 * `toModelIdentifier`: importing the generation graph module ties this lazy chunk to a startup chunk and adds an
 * editor start request (performance gate).
 */
interface BiRefNetModel {
  base: string;
  hash?: string;
  key: string;
  name: string;
  type: string;
}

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
      model: {
        base: model.base,
        key: model.key,
        name: model.name,
        type: model.type,
        ...(typeof model.hash === 'string' ? { hash: model.hash } : {}),
      },
      resolution: 0,
      use_cache: false,
    },
  },
});
