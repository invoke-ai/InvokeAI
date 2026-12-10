import { Alert, List, Stack, Text } from '@chakra-ui/react';
import { transferSingleUserWork, type SingleUserWorkTransfer } from '@features/identity/data/api';
import { useIdentityNotify } from '@features/identity/ui/useIdentityNotify';
import { ApiError, getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { Dialog } from '@platform/ui/Dialog';
import { hashKey, useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { KIND_LABEL_KEYS, pendingKinds, singleUserWorkQuery } from './singleUserWorkNotice';

const SKIPPED_KEYS: Record<keyof SingleUserWorkTransfer['skipped'], string> = {
  wildcards: 'users.singleUserWork.skipped.wildcards',
  fonts: 'users.singleUserWork.skipped.fonts',
};

const SINGLE_USER_WORK_HASH = hashKey(singleUserWorkQuery.queryKey);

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
      const { moved, skipped } = await transferSingleUserWork();
      const conflicts = (Object.keys(SKIPPED_KEYS) as (keyof typeof SKIPPED_KEYS)[])
        .filter((kind) => (skipped[kind] ?? 0) > 0)
        .map((kind) => t(SKIPPED_KEYS[kind], { count: skipped[kind] }))
        .join(' ');
      if (pendingKinds(moved).length === 0) {
        // Another administrator took it meanwhile.
        notify.info(t('users.singleUserWork.nothingLeft'), conflicts || undefined);
      } else {
        notify.success(t('users.singleUserWork.transferred'), conflicts || undefined);
      }
    } catch (error) {
      notify.error(
        t('users.singleUserWork.couldNotTransfer'),
        // 409: a job from single-user mode is running, or the work changed meanwhile.
        error instanceof ApiError && error.status === 409
          ? t('users.singleUserWork.conflict')
          : getApiErrorMessage(error, t('users.backendRejectedRequest'))
      );
    }
    // Any list this account reads may have gained rows: projects, boards, gallery, wildcards, fonts, templates, queue.
    // The dialog waits only for the banner's own state.
    void queryClient.invalidateQueries({ predicate: (query) => query.queryHash !== SINGLE_USER_WORK_HASH });
    await queryClient.invalidateQueries({ queryKey: singleUserWorkQuery.queryKey });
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
          <Text color="fg.muted">{t('users.singleUserWork.returnLater')}</Text>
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
