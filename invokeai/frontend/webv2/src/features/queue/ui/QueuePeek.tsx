import type { QueueBatchRunningItem, QueueBatchSummary } from '@features/queue/core/lane';

import { HStack, Stack, Text } from '@chakra-ui/react';
import { describeQueueBatch } from '@features/queue/core/batchLabel';
import { queueBatchSectionOptions } from '@features/queue/data/batchQueries';
import { useInfiniteQuery } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';

import { getBatchTitle } from './lane/batchText';
import { ThinProgress, useRunningItemLine } from './lane/RunningItemRow';
import { useIsProcessorPaused } from './queueDataStore';
import { QueueItemThumbnail } from './QueueItemThumbnail';
import { useQueueQueryScope } from './queueScope';
import { useQueueChromeActivity } from './useQueueChromeActivity';

const RUNNING_BATCHES_SHOWN = 3;

const RunningLine = ({ isPaused, item }: { isPaused: boolean; item: QueueBatchRunningItem }) => {
  const { line, progress, ratio } = useRunningItemLine(item, isPaused);

  return (
    <HStack gap="2">
      <QueueItemThumbnail boxSize="30px" liveImage={progress?.image ?? null} rounded="sm" />
      <Stack flex="1" gap="1" minW="0">
        <Text color="fg.muted" fontSize="xs" fontVariantNumeric="tabular-nums" truncate>
          {line}
        </Text>
        <ThinProgress label={line} ratio={ratio} />
      </Stack>
    </HStack>
  );
};

const RunningBatch = ({ batch, isPaused }: { batch: QueueBatchSummary; isPaused: boolean }) => {
  const { t } = useTranslation();
  const description = describeQueueBatch(batch);
  const { done, total } = description.progress;
  const item = batch.running[0];

  return (
    <Stack gap="1.5">
      <HStack gap="2" justify="space-between">
        <Text fontSize="sm" fontWeight="medium" truncate>
          {getBatchTitle(t, description)}
        </Text>
        {total > 1 ? (
          <Text color="fg.muted" flexShrink={0} fontSize="xs" fontVariantNumeric="tabular-nums">
            {t('widgets.queue.lane.progress', { done, total })}
          </Text>
        ) : null}
      </HStack>
      {item ? <RunningLine isPaused={isPaused} item={item} /> : null}
    </Stack>
  );
};

/** The top bar's hover summary: what runs now and what follows. Mount it only while shown; it reads Now and Next. */
export const QueuePeek = () => {
  const { t } = useTranslation();
  const { activity, label } = useQueueChromeActivity();
  const scope = useQueueQueryScope();
  const isPaused = useIsProcessorPaused();
  const hasWork = activity !== 'idle' && activity !== 'offline';
  const now = useInfiniteQuery({ ...queueBatchSectionOptions('now', scope), enabled: hasWork });
  const next = useInfiniteQuery({ ...queueBatchSectionOptions('next', scope), enabled: hasWork });
  const running = hasWork ? (now.data?.pages[0]?.items ?? []) : [];
  const nextPage = hasWork ? next.data?.pages[0] : undefined;
  const nextBatch = nextPage?.items[0];
  const more = nextPage ? Math.max(0, nextPage.totals.all - 1) : 0;
  const nextTitle = nextBatch ? getBatchTitle(t, describeQueueBatch(nextBatch)) : null;
  const isFollowing = running.length > 0;

  return (
    <Stack gap="2" minW="14rem">
      <Text fontSize="sm" fontVariantNumeric="tabular-nums" fontWeight="semibold">
        {label}
      </Text>
      {activity === 'offline' ? (
        <Text color="fg.muted" fontSize="xs">
          {t('widgets.queue.lane.offline')}
        </Text>
      ) : null}
      {running.slice(0, RUNNING_BATCHES_SHOWN).map((batch) => (
        <RunningBatch key={batch.batchId} batch={batch} isPaused={isPaused} />
      ))}
      {nextTitle !== null ? (
        <Text color="fg.muted" fontSize="xs" truncate>
          {more > 0
            ? t(isFollowing ? 'widgets.queue.peek.thenMore' : 'widgets.queue.peek.nextMore', {
                count: more,
                title: nextTitle,
              })
            : t(isFollowing ? 'widgets.queue.peek.then' : 'widgets.queue.peek.next', { title: nextTitle })}
        </Text>
      ) : null}
    </Stack>
  );
};
