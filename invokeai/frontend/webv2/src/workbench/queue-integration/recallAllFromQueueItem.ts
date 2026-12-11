import type { QueueItemReadModel } from '@features/queue/contracts';
import type { QueryClient } from '@tanstack/react-query';

import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';

import type { QueueItemRecallContext } from './executeQueueItemRecall';

/**
 * A queue item's Recall all from outside its menus (the focused row's key, the command palette). The account and project
 * are taken at the press, before the recall's module loads, so a switch meanwhile drops the recall.
 */
export const recallAllFromQueueItem = ({
  context,
  item,
  queryClient,
}: {
  context: QueueItemRecallContext & { notify: { error(title: string, description?: string): void } };
  item: QueueItemReadModel;
  queryClient: QueryClient;
}): void => {
  const owner = captureAccountScope();
  const projectId = context.queries.getSnapshot().activeProject.id;

  import('./recallQueueItem')
    .then(({ recallQueueItem }) => recallQueueItem({ context, item, kind: 'all', owner, projectId, queryClient }))
    .catch((error: unknown) => {
      if (isAccountScopeCurrent(owner)) {
        context.notify.error(context.t('widgets.queue.recallAll'), error instanceof Error ? error.message : undefined);
      }
    });
};
