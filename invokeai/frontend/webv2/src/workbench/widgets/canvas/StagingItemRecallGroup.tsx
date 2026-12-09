import type { QueueGenerationMeta, QueueItemDetailReadModel } from '@features/queue/contracts';
import type { CanvasCandidateSlot } from '@workbench/canvasStagingView';

import { buildQueueItemOrigin, extractGenerationMeta } from '@features/queue/contracts';
import { getQueueItemDetailOptions } from '@features/queue/queries';
import { useQuery } from '@tanstack/react-query';
import { QueueRecallMenuGroup } from '@workbench/queue-integration/QueueRecallMenuGroup';
import { useQueueItemRecall } from '@workbench/queue-integration/useQueueItemRecall';
import { useActiveProjectId } from '@workbench/WorkbenchContext';

/** A staged result carries no executed field values; the local submission snapshot is the source. */
const NO_META: QueueGenerationMeta = {};

const selectMeta = (detail: QueueItemDetailReadModel): QueueGenerationMeta => extractGenerationMeta(detail);

/** Read executed prompts and seed from the item's detail; randomized seeds are unavailable from authored settings. */
const useStagedCandidateMeta = (backendItemId: number | undefined): QueueGenerationMeta =>
  useQuery({
    ...getQueueItemDetailOptions(backendItemId ?? -1),
    enabled: backendItemId !== undefined,
    select: selectMeta,
  }).data ?? NO_META;

/** The staged result's recall verbs, read from the queue item that produced it. */
export const StagingItemRecallGroup = ({ slot }: { slot: CanvasCandidateSlot }) => {
  const projectId = useActiveProjectId();
  const meta = useStagedCandidateMeta(slot.candidate.sourceBackendItemId);
  const recall = useQueueItemRecall(buildQueueItemOrigin(slot.queueItemId, projectId), meta);

  return <QueueRecallMenuGroup recall={recall} />;
};
