import { queryClient } from '@platform/query/client';
import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { getApiErrorMessage } from '@platform/transport/http';
import { useQuery } from '@tanstack/react-query';

import { getStarterModels } from './api';
import { refreshStarters, useStartersSelector } from './startersStore';

// A device preview never replaces the account's all-device recommendation used by Home.
export const useStarterPreview = (device: string | null) => {
  const { response, revision, error, isCurrent } = useStartersSelector((snapshot) => snapshot);
  const owner = captureAccountScope();
  const preview = useQuery(
    {
      enabled: device !== null && isCurrent,
      gcTime: 0,
      queryKey: ['models', 'starterPreview', owner.epoch, revision, device],
      queryFn: async ({ signal }) => {
        const result = await getStarterModels(AbortSignal.any([signal, owner.signal]), device);
        assertAccountScopeCurrent(owner);
        return result;
      },
    },
    queryClient
  );
  return device === null || error !== null
    ? { response, error, refresh: refreshStarters }
    : {
        response: preview.data ?? null,
        error: preview.error ? getApiErrorMessage(preview.error, '') : null,
        refresh: preview.refetch,
      };
};
