import type { TFunction } from 'i18next';

import { Alert, List, Stack, Text } from '@chakra-ui/react';
import {
  getSingleUserWork,
  transferSingleUserWork,
  type SingleUserWork,
  type SingleUserWorkTransfer,
} from '@features/identity/data/api';
import { useIdentityNotify } from '@features/identity/ui/useIdentityNotify';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { Dialog } from '@platform/ui/Dialog';
import { createActionToast } from '@platform/ui/toaster';
import { queryOptions, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

/** Admin-only: the query must never run for another account (the backend refuses it with 403 anyway). */
const singleUserWorkQuery = queryOptions({
  queryFn: ({ signal }) => getSingleUserWork(signal),
  queryKey: ['identity', 'singleUserWork'],
});

const KIND_LABEL_KEYS: Record<keyof SingleUserWork, string> = {
  projects: 'users.singleUserWork.kinds.projects',
  boards: 'users.singleUserWork.kinds.boards',
  images: 'users.singleUserWork.kinds.images',
  videos: 'users.singleUserWork.kinds.videos',
  workflows: 'users.singleUserWork.kinds.workflows',
  style_presets: 'users.singleUserWork.kinds.style_presets',
  system_prompts: 'users.singleUserWork.kinds.system_prompts',
  wildcards: 'users.singleUserWork.kinds.wildcards',
  fonts: 'users.singleUserWork.kinds.fonts',
  queue_items: 'users.singleUserWork.kinds.queue_items',
  project_workspaces: 'users.singleUserWork.kinds.project_workspaces',
  client_state: 'users.singleUserWork.kinds.client_state',
};

const SKIPPED_KEYS: Record<keyof SingleUserWorkTransfer['skipped'], string> = {
  wildcards: 'users.singleUserWork.skipped.wildcards',
  fonts: 'users.singleUserWork.skipped.fonts',
  project_workspaces: 'users.singleUserWork.skipped.project_workspaces',
  client_state: 'users.singleUserWork.skipped.client_state',
};

const pendingKinds = (work: SingleUserWork): (keyof SingleUserWork)[] =>
  (Object.keys(KIND_LABEL_KEYS) as (keyof SingleUserWork)[]).filter((kind) => (work[kind] ?? 0) > 0);

/** Above the account directory while the internal `system` account owns work an administrator can take. */
export const SingleUserWorkBanner = () => {
  const { t } = useTranslation();
  const notify = useIdentityNotify();
  const queryClient = useQueryClient();
  const { data } = useQuery(singleUserWorkQuery);
  const [isConfirming, setIsConfirming] = useState(false);

  const openConfirm = useCallback(() => setIsConfirming(true), []);
  const closeConfirm = useCallback(() => setIsConfirming(false), []);
  const confirmTransfer = useCallback(async () => {
    try {
      const { skipped } = await transferSingleUserWork();
      const conflicts = (Object.keys(SKIPPED_KEYS) as (keyof typeof SKIPPED_KEYS)[])
        .filter((kind) => (skipped[kind] ?? 0) > 0)
        .map((kind) => t(SKIPPED_KEYS[kind], { count: skipped[kind] }));
      notify.success(t('users.singleUserWork.transferred'), conflicts.join(' ') || undefined);
    } catch (error) {
      notify.error(
        t('users.singleUserWork.couldNotTransfer'),
        getApiErrorMessage(error, t('users.backendRejectedRequest'))
      );
    }
    // Any list this account reads may have gained rows: projects, boards, gallery, wildcards, fonts, templates, queue.
    await queryClient.invalidateQueries();
  }, [notify, queryClient, t]);

  const kinds = useMemo(() => (data ? pendingKinds(data) : []), [data]);
  const summary = useMemo(
    () => (
      // One description (the dialog names it in `aria-describedby`): the intro, the counts and the warning.
      <Dialog.Description asChild color="fg" fontSize="md" lineHeight="inherit">
        <Stack gap="2">
          <Text>{t('users.singleUserWork.confirmBody')}</Text>
          <List.Root ps="5">
            {kinds.map((kind) => (
              <List.Item key={kind}>{t(KIND_LABEL_KEYS[kind], { count: data?.[kind] ?? 0 })}</List.Item>
            ))}
          </List.Root>
          <Text fontWeight="600">{t('users.singleUserWork.cannotUndo')}</Text>
        </Stack>
      </Dialog.Description>
    ),
    [data, kinds, t]
  );

  if (kinds.length === 0) {
    return null;
  }

  return (
    <>
      <Alert.Root
        borderRadius="md"
        role="region"
        aria-label={t('users.singleUserWork.title')}
        status="info"
        variant="surface"
      >
        <Alert.Indicator />
        <Alert.Content gap="1.5">
          <Alert.Title fontSize="md" fontWeight="600">
            {t('users.singleUserWork.title')}
          </Alert.Title>
          <Alert.Description fontSize="md">{t('users.singleUserWork.description')}</Alert.Description>
        </Alert.Content>
        <Button alignSelf="center" flexShrink={0} variant="solid" onClick={openConfirm}>
          {t('users.singleUserWork.transfer')}
        </Button>
      </Alert.Root>
      <ConfirmDialog
        body={summary}
        confirmLabel={t('users.singleUserWork.transfer')}
        isDestructive={false}
        isOpen={isConfirming}
        title={t('users.singleUserWork.confirmTitle')}
        onClose={closeConfirm}
        onConfirm={confirmTransfer}
      />
    </>
  );
};

/**
 * After an administrator signs in, points out work they can take on the Users page. A toast: sign-in lands on the
 * Launchpad, outside any project, where the workbench's notification center is not mounted.
 */
export const announceSingleUserWork = async (t: TFunction, openUsersPage: () => void): Promise<void> => {
  const scope = captureAccountScope();
  try {
    if (pendingKinds(await getSingleUserWork(scope.signal)).length === 0) {
      return;
    }
  } catch {
    return; // Only a hint; the Users page shows the same state.
  }
  createActionToast({
    actions: [{ label: t('users.singleUserWork.openUsers'), onClick: openUsersPage }],
    description: t('users.singleUserWork.notice'),
    duration: Number.POSITIVE_INFINITY,
    signal: scope.signal,
    title: t('users.singleUserWork.title'),
    type: 'info',
  });
};
