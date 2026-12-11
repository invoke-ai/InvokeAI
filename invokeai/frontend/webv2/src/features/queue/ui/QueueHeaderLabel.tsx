import { HStack, Text } from '@chakra-ui/react';
import { useTranslation } from 'react-i18next';

import { useQueueWidgetActivity } from './useQueueWidgetActivity';

/** Use server-wide queue counts and tabular numerals to avoid header jitter. */
export const QueueHeaderLabel = () => {
  const { t } = useTranslation();
  const { activity, inProgress, loadingModel, pending } = useQueueWidgetActivity();
  const isGenerating = activity === 'running' || activity === 'loading-model';
  // What holds the work leads the counts, which the narrow panel may truncate.
  const blocker =
    activity === 'offline'
      ? t('widgets.queue.reconnecting')
      : activity === 'paused'
        ? t('widgets.queue.processorPaused')
        : null;

  return (
    <HStack align="baseline" gap="2" minW="0">
      <Text flexShrink={0} fontWeight="700">
        {t('widgets.labels.queue')}
      </Text>
      <Text color="fg.muted" fontSize="xs" fontVariantNumeric="tabular-nums" truncate>
        {blocker ? (
          <>
            <Text as="span" color="fg.warning">
              {blocker}
            </Text>
            {' · '}
          </>
        ) : null}
        <Text as="span" color={isGenerating ? 'accent.solid' : 'fg.muted'} fontWeight={isGenerating ? '600' : '400'}>
          {t('widgets.queue.generating', { count: inProgress })}
        </Text>
        {' · '}
        {t('widgets.queue.waiting', { count: pending })}
        {activity === 'loading-model' ? ` · ${t('widgets.queue.loadingModel', { model: loadingModel })}` : null}
      </Text>
    </HStack>
  );
};
