import type { CacheNotice } from '@features/queue/ui/modelCacheStore';
import type { TFunction } from 'i18next';

import { Box, Stack, Switch } from '@chakra-ui/react';
import {
  invocationCacheStatusOptions,
  runInvocationCacheCommand,
  type InvocationCacheStatus,
} from '@features/queue/data/invocationCacheQueries';
import { formatCount } from '@platform/i18n/languages';
import { queryClient } from '@platform/query/client';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { useQuery } from '@tanstack/react-query';
import { useCallback, useId, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { Hint, NoticeRegion, SectionHeader } from './cacheParts';

type InvocationCacheCommand = 'clear' | 'disable' | 'enable';

const reusePercent = ({ hits, misses }: InvocationCacheStatus): number | null =>
  hits + misses > 0 ? Math.round((hits / (hits + misses)) * 100) : null;

/** "On · 76% reused": the members' one-line reading. */
export const describeInvocationCache = (status: InvocationCacheStatus, t: TFunction): string => {
  const percent = reusePercent(status);

  return !status.enabled || status.maxSize === 0
    ? t('widgets.queue.caches.off')
    : percent === null
      ? t('widgets.queue.caches.on')
      : t('widgets.queue.caches.onReused', { percent });
};

/** Node outputs kept so an unchanged node is not run again; distinct from the model cache. */
export const InvocationCacheSection = () => {
  const { t } = useTranslation();
  const query = useQuery({ ...invocationCacheStatusOptions(), refetchOnMount: 'always' });
  const [busy, setBusy] = useState<InvocationCacheCommand | null>(null);
  const [notice, setNotice] = useState<CacheNotice | null>(null);
  const noCapacityId = useId();
  const status = query.data ?? null;
  // With no capacity the server ignores every command, so none is offered; only its configuration can turn it on.
  const hasNoCapacity = status?.maxSize === 0;
  const canCommand = !query.isError && status !== null && !hasNoCapacity && busy === null;
  const percent = status ? reusePercent(status) : null;

  const cleared = status?.size ?? 0;
  const run = useCallback(
    async (command: InvocationCacheCommand) => {
      setBusy(command);
      setNotice(null);

      try {
        if ((await runInvocationCacheCommand(queryClient, command)) && command === 'clear') {
          setNotice({
            lines: [t('widgets.queue.caches.invocationCleared', { count: cleared, results: formatCount(cleared) })],
            tone: 'info',
          });
        }
      } catch (error) {
        setNotice({ lines: [getApiErrorMessage(error, t('widgets.queue.caches.couldNotChange'))], tone: 'error' });
      } finally {
        setBusy(null);
      }
    },
    [cleared, t]
  );
  const clear = useCallback(() => void run('clear'), [run]);
  const setEnabled = useCallback(
    ({ checked }: { checked: boolean }) => void run(checked ? 'enable' : 'disable'),
    [run]
  );

  return (
    <Box>
      <Stack gap="1">
        <SectionHeader title={t('widgets.queue.caches.invocationCache')}>
          <Button
            aria-describedby={hasNoCapacity ? noCapacityId : undefined}
            aria-label={t('widgets.queue.caches.clearInvocations')}
            disabled={!canCommand}
            loading={busy === 'clear'}
            size="xs"
            variant="outline"
            onClick={clear}
          >
            {t('widgets.queue.caches.clear')}
          </Button>
          <Switch.Root
            checked={status !== null && status.enabled && !hasNoCapacity}
            disabled={!canCommand}
            size="sm"
            onCheckedChange={setEnabled}
          >
            <Switch.HiddenInput
              aria-describedby={hasNoCapacity ? noCapacityId : undefined}
              aria-label={t('widgets.queue.caches.useInvocationCache')}
            />
            <Switch.Control>
              <Switch.Thumb />
            </Switch.Control>
          </Switch.Root>
        </SectionHeader>
        {query.isError ? (
          <Hint tone="error">{getApiErrorMessage(query.error, t('widgets.queue.caches.unavailable'))}</Hint>
        ) : !status ? (
          <Hint>{t('widgets.queue.caches.loading')}</Hint>
        ) : hasNoCapacity ? (
          <Hint>
            <span id={noCapacityId}>{t('widgets.queue.caches.noCapacity')}</span>
          </Hint>
        ) : (
          <>
            <Box fontSize="sm" fontVariantNumeric="tabular-nums">
              {t('widgets.queue.caches.kept', {
                count: status.maxSize,
                max: formatCount(status.maxSize),
                size: formatCount(status.size),
              })}
            </Box>
            <Hint>
              <Box as="span" fontVariantNumeric="tabular-nums">
                {!status.enabled
                  ? t('widgets.queue.caches.offHint')
                  : percent === null
                    ? t('widgets.queue.caches.noLookups')
                    : t('widgets.queue.caches.reused', {
                        hits: formatCount(status.hits),
                        misses: formatCount(status.misses),
                        percent,
                      })}
              </Box>
            </Hint>
          </>
        )}
      </Stack>
      <NoticeRegion notice={notice} />
    </Box>
  );
};
