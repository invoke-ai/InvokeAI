import type {
  QueueBatchRecallScope as QueueBatchRecallScopeComponent,
  QueueBatchRecallState,
  QueueBatchSubmission,
  QueueRecallOption,
} from '@features/queue/react';

import { SCHEDULER_OPTIONS } from '@features/generation/settings';
import { QUEUE_RECALL_KINDS } from '@features/queue/react';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { isQueueRecallReasonInherent, readQueueItemRecallInput } from './queueRecall';
import { type LocalRecallSnapshot, useLocalRecallSnapshot } from './useLocalRecallSnapshot';
import { useQueueItemRecall } from './useQueueItemRecall';

const formatScheduler = (scheduler: string): string =>
  SCHEDULER_OPTIONS.find((option) => option.value === scheduler)?.label ?? scheduler;

const toSubmission = (snapshot: LocalRecallSnapshot | null | undefined): QueueBatchSubmission | null => {
  const generate = snapshot?.generateValues;
  const values = generate ?? snapshot?.videoValues;

  if (!values) {
    return null;
  }

  const loraCount = values.loras.filter((lora) => lora.isEnabled).length;

  return {
    negativePrompt: values.negativePromptEnabled && values.negativePrompt.trim() ? values.negativePrompt : null,
    positivePrompt: values.positivePrompt,
    settings: {
      cfgScale: values.cfgScale,
      ...(generate ? { height: generate.height, scheduler: generate.scheduler, width: generate.width } : {}),
      ...(loraCount > 0 ? { loraCount } : {}),
      ...(values.model ? { model: values.model.name } : {}),
      steps: values.steps,
    },
  };
};

export const QueueBatchRecallScope: QueueBatchRecallScopeComponent = ({ children, target }) => {
  const { t } = useTranslation();
  const { isNonGenerateRun, meta } = useMemo(() => readQueueItemRecallInput(target), [target]);
  const { capabilities, isPending, reasons } = useQueueItemRecall(target.origin, meta, { isNonGenerateRun });
  const snapshot = useLocalRecallSnapshot(target.origin);
  const state = useMemo<QueueBatchRecallState>(
    () => ({
      formatScheduler,
      isPending,
      options: Object.fromEntries(
        QUEUE_RECALL_KINDS.map((kind): [string, QueueRecallOption] => {
          const reason = reasons[kind];

          return [
            kind,
            {
              available: capabilities[kind],
              listed: !isQueueRecallReasonInherent(reason),
              reason: reason ? t(reason) : null,
            },
          ];
        })
      ) as QueueBatchRecallState['options'],
      submission: toSubmission(snapshot),
    }),
    [capabilities, isPending, reasons, snapshot, t]
  );

  return children(state);
};
