import { HStack, Separator, Stack, Text } from '@chakra-ui/react';
import { invocationCacheStatusOptions } from '@features/queue/data/invocationCacheQueries';
import { formatModelCacheRange, modelCacheTotalsOptions } from '@features/queue/ui/modelCacheStore';
import { useQueueUi } from '@features/queue/ui/QueueUiContext';
import { useQuery } from '@tanstack/react-query';
import { useTranslation } from 'react-i18next';

import { describeInvocationCache, InvocationCacheSection } from './InvocationCacheSection';
import { ModelCacheSection } from './ModelCacheSection';

/** Mounted only while open, so opening rereads the caches and a closed popover reads nothing. */
export const CachePanel = () => {
  const { canManageInvocationCache, canManageModelCache } = useQueueUi();

  if (!canManageInvocationCache && !canManageModelCache) {
    return <MemberCacheSummary />;
  }

  return (
    <Stack gap="3">
      {canManageModelCache ? <ModelCacheSection /> : null}
      {canManageModelCache && canManageInvocationCache ? <Separator borderColor="border.subtle" /> : null}
      {canManageInvocationCache ? <InvocationCacheSection /> : null}
    </Stack>
  );
};

const SummaryRow = ({ label, value }: { label: string; value: string }) => (
  <HStack gap="2">
    <Text flex="1" fontSize="sm" minW="0" truncate>
      {label}
    </Text>
    <Text color="fg.muted" flexShrink="0" fontSize="sm" fontVariantNumeric="tabular-nums" whiteSpace="nowrap">
      {value}
    </Text>
  </HStack>
);

const MemberCacheSummary = () => {
  const { t } = useTranslation();
  const totals = useQuery({ ...modelCacheTotalsOptions(), refetchOnMount: 'always' });
  const invocations = useQuery({ ...invocationCacheStatusOptions(), refetchOnMount: 'always' });
  const pending = (isError: boolean) =>
    t(isError ? 'widgets.queue.caches.unavailable' : 'widgets.queue.caches.loading');

  return (
    <Stack gap="1.5">
      <SummaryRow
        label={t('widgets.queue.caches.models')}
        value={
          totals.data
            ? formatModelCacheRange(totals.data.ramUsedBytes, totals.data.ramLimitBytes)
            : pending(totals.isError)
        }
      />
      <SummaryRow
        label={t('widgets.queue.caches.invocationCache')}
        value={invocations.data ? describeInvocationCache(invocations.data, t) : pending(invocations.isError)}
      />
    </Stack>
  );
};
