import type { StarterInstallSource } from '@features/models';
import type { AccountScope } from '@platform/state/accountLifecycle';

import { Flex, Stack, Text } from '@chakra-ui/react';
import { previewStarterModelInstalls } from '@features/models';
import { formatBytes } from '@platform/i18n/languages';
import { isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { useQuery } from '@tanstack/react-query';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

export default function WorkflowInstallPreview({
  finalFocusEl,
  onClose,
  onConfirm,
  owner,
  requests,
}: {
  finalFocusEl: () => HTMLElement | null;
  onClose: () => void;
  onConfirm: (sources: Set<string>) => Promise<void>;
  owner: AccountScope;
  requests: StarterInstallSource[];
}) {
  const { t } = useTranslation();
  const sources = requests.map((request) => request.source);
  const preview = useQuery({
    enabled: sources.length > 0,
    gcTime: 0,
    queryKey: ['starter-install-preview', owner.epoch, sources],
    queryFn: ({ signal }) =>
      previewStarterModelInstalls(sources, AbortSignal.any([owner.signal, signal, AbortSignal.timeout(20_000)])),
    refetchOnWindowFocus: false,
    retry: false,
  });
  const data = preview.data;
  const known = data?.downloads.reduce((total, model) => total + model.known_bytes, 0) ?? 0;
  const partial = data?.downloads.some((model) => model.has_unknown_files);
  const blocked = typeof data?.available_bytes === 'number' && known > data.available_bytes;
  const error = preview.error;
  const unavailable =
    error instanceof ApiError
      ? error.status === 404 || error.status >= 500
      : error instanceof TypeError || error?.name === 'TimeoutError';
  const canSkipEstimate = unavailable && !blocked && !data;
  const confirm = useCallback(async () => {
    if (!blocked && !preview.isFetching && isAccountScopeCurrent(owner)) {
      if (data && !preview.isError) {
        await onConfirm(new Set(data.downloads.map((model) => model.source)));
      } else if (canSkipEstimate) {
        await onConfirm(new Set(requests.map((request) => request.source)));
      }
    }
  }, [blocked, canSkipEstimate, data, onConfirm, owner, preview.isError, preview.isFetching, requests]);
  const { refetch } = preview;
  const checkAgain = useCallback(() => void refetch(), [refetch]);

  const body = useMemo(
    () => (
      <Stack gap="3" aria-live="polite">
        {preview.isFetching ? (
          <Text>{t('workflowLibrary.installPreview.checking')}</Text>
        ) : preview.isError ? (
          <Text>
            {t(
              canSkipEstimate ? 'workflowLibrary.installPreview.unavailable' : 'workflowLibrary.installPreview.failed'
            )}
          </Text>
        ) : data && data.downloads.length > 0 ? (
          <>
            <Flex justify="space-between" gap="4">
              <Text>{t('workflowLibrary.installPreview.download')}</Text>
              <Text fontWeight="semibold">
                {partial && known === 0
                  ? t('workflowLibrary.installPreview.unknown')
                  : partial
                    ? t('workflowLibrary.installPreview.atLeast', { size: formatBytes(known) })
                    : formatBytes(known)}
              </Text>
            </Flex>
            <Flex justify="space-between" gap="4">
              <Text>{t('workflowLibrary.installPreview.available')}</Text>
              <Text fontWeight="semibold">
                {data.available_bytes === null
                  ? t('workflowLibrary.installPreview.unknown')
                  : formatBytes(data.available_bytes)}
              </Text>
            </Flex>
            {partial ? <Text color="fg.muted">{t('workflowLibrary.installPreview.partial')}</Text> : null}
            {blocked ? <Text color="fg.error">{t('workflowLibrary.installPreview.insufficient')}</Text> : null}
          </>
        ) : (
          <Text>{t('workflowLibrary.installPreview.noDownloads')}</Text>
        )}
        {!preview.isFetching && (blocked || preview.isError) ? (
          <Button alignSelf="start" size="sm" variant="outline" onClick={checkAgain}>
            {t('workflowLibrary.installPreview.checkAgain')}
          </Button>
        ) : null}
      </Stack>
    ),
    [blocked, canSkipEstimate, checkAgain, data, known, partial, preview.isError, preview.isFetching, t]
  );

  return (
    <ConfirmDialog
      body={body}
      confirmLabel={t(
        canSkipEstimate ? 'workflowLibrary.installPreview.continue' : 'workflowLibrary.installPreview.confirm'
      )}
      finalFocusEl={finalFocusEl}
      isConfirmDisabled={
        preview.isFetching || blocked || (!canSkipEstimate && (!data?.downloads.length || preview.isError))
      }
      isDestructive={false}
      isOpen
      title={t('workflowLibrary.installPreview.title')}
      onClose={onClose}
      onConfirm={confirm}
    />
  );
}
