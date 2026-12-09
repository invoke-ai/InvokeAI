/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop */
import { Text } from '@chakra-ui/react';
import {
  QUEUE_RECALL_KINDS,
  useQueueUi,
  type QueueBatchRecallState,
  type QueueBatchRecallTarget,
  type QueueRecallOption,
} from '@features/queue/ui/QueueUiContext';
import { MenuActionItem } from '@platform/ui/Menu';
import { SplitButton } from '@platform/ui/SplitButton';
import { useTranslation } from 'react-i18next';

const KIND_KEYS = {
  all: 'widgets.queue.lane.recall.all',
  clipSkip: 'widgets.queue.lane.recall.clipSkip',
  dimensions: 'widgets.queue.lane.recall.dimensions',
  prompts: 'widgets.queue.lane.recall.prompts',
  remix: 'widgets.queue.lane.recall.remix',
  seed: 'widgets.queue.lane.recall.seed',
} as const;

export const withSeedPick = (
  options: QueueBatchRecallState['options'],
  seedPickReason: string | null
): QueueBatchRecallState['options'] =>
  seedPickReason && options.seed.listed
    ? { ...options, seed: { available: false, listed: true, reason: seedPickReason } }
    : options;

const unavailableReason = (option: QueueRecallOption) => (option.available ? undefined : (option.reason ?? undefined));

export const BatchRecallButton = ({
  options,
  target,
}: {
  options: QueueBatchRecallState['options'];
  target: QueueBatchRecallTarget;
}) => {
  const { t } = useTranslation();
  const { recallBatch } = useQueueUi();
  const all = options.all;

  return (
    <SplitButton
      colorPalette="accent"
      disabled={!all.available && !all.reason && !QUEUE_RECALL_KINDS.some((kind) => options[kind].available)}
      menu={QUEUE_RECALL_KINDS.filter((kind) => options[kind].listed).map((kind) => (
        <MenuActionItem
          key={kind}
          disabled={!options[kind].available}
          label={t(KIND_KEYS[kind])}
          shortcut={
            kind === 'all' ? (
              <Text
                borderColor="border"
                borderWidth="1px"
                color="fg.muted"
                fontSize="xs"
                lineHeight="1.4"
                px="1"
                rounded="sm"
              >
                A
              </Text>
            ) : undefined
          }
          unavailableReason={unavailableReason(options[kind])}
          value={kind}
          onSelect={() => recallBatch(target, kind)}
        />
      ))}
      menuLabel={t('widgets.queue.lane.recall.options')}
      size="xs"
      unavailableReason={unavailableReason(all)}
      variant="outline"
      onClick={() => recallBatch(target, 'all')}
    >
      {t('widgets.queue.lane.recall.label')}
    </SplitButton>
  );
};
