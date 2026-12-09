import type { QueueBatchRunningItem } from '@features/queue/core/lane';
import type { TFunction } from 'i18next';

import { HStack, Progress, Stack, Text } from '@chakra-ui/react';
import { type ItemProgress, useItemProgress } from '@features/queue/data/itemProgressStore';
import { CancelQueueItemButton } from '@features/queue/ui/CancelQueueItemButton';
import { QueueItemThumbnail } from '@features/queue/ui/QueueItemThumbnail';
import { useDeviceLabel } from '@features/queue/ui/useDeviceLabel';
import { memo } from 'react';
import { useTranslation } from 'react-i18next';

export const formatRunningProgress = (t: TFunction, progress: ItemProgress | null): string => {
  if (typeof progress?.step === 'number' && progress.totalSteps) {
    return t('widgets.queue.lane.steps', { step: progress.step, total: progress.totalSteps });
  }

  if (typeof progress?.percentage === 'number') {
    return t('widgets.queue.lane.percent', { percent: Math.round(progress.percentage * 100) });
  }

  return t('widgets.queue.lane.starting');
};

export const useRunningItemLine = (item: QueueBatchRunningItem, isPaused: boolean) => {
  const { t } = useTranslation();
  const progress = useItemProgress(item.itemId);
  const device = useDeviceLabel(progress?.device ?? item.device);
  const status = formatRunningProgress(t, progress);
  const line = [
    device ? t('widgets.queue.device.shortLabel', { index: device.index }) : null,
    isPaused ? t('widgets.queue.lane.finishing', { status }) : status,
  ]
    .filter(Boolean)
    .join(' · ');

  return { line, progress, ratio: progress?.percentage ?? 0 };
};

export const ThinProgress = ({ label, ratio }: { label: string; ratio: number }) => (
  <Progress.Root aria-label={label} colorPalette="accent" max={1} value={ratio} w="full">
    <Progress.Track bg="border.subtle" h="0.5" rounded="full">
      <Progress.Range transition="width var(--wb-motion-duration-fast) ease" />
    </Progress.Track>
  </Progress.Root>
);

export const RunningItemRow = memo(({ isPaused, item }: { isPaused: boolean; item: QueueBatchRunningItem }) => {
  const { line, progress, ratio } = useRunningItemLine(item, isPaused);

  return (
    <HStack align="center" gap="2">
      <QueueItemThumbnail boxSize="30px" liveImage={progress?.image ?? null} rounded="sm" />
      <Stack flex="1" gap="1.5" minW="0">
        <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums" truncate>
          {line}
        </Text>
        <ThinProgress label={line} ratio={ratio} />
      </Stack>
      <CancelQueueItemButton itemId={item.itemId} />
    </HStack>
  );
});
