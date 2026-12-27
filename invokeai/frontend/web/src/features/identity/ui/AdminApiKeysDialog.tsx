import type { ApiKeyAccess } from '@features/identity/data/apiKeyRequests';

import { Alert, Center, Portal, Spinner, Stack, Switch, Text } from '@chakra-ui/react';
import {
  adminApiKeyAccountKey,
  adminApiKeyListQuery,
  adminApiKeyPermissionQuery,
  canManageAccountApiKeys,
  createAdminApiKeyAccess,
  removeAdminApiKeyHistory,
  revokeAdminApiKey,
  setAdminApiKeyPermission,
  type ApiKeyMetadata,
} from '@features/identity/data/adminApiKeys';
import { getAuthSession, subscribeAuthSession } from '@features/identity/session';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useScopedAction } from '@platform/react/useScopedAction';
import { isAccountScopeCurrent, type AccountScope } from '@platform/state/accountLifecycle';
import { Button, CloseButton } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { Dialog } from '@platform/ui/Dialog';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { apiKeyErrorHint } from './apiKeyErrorHint';
import {
  ApiKeyHistory,
  canApplyHistoryAction,
  type HistoryAction,
  type HistoryFailure,
  type HistoryTarget,
} from './ApiKeyHistory';

export interface AdminApiKeysTarget {
  userId: string;
  label: string;
  owner: AccountScope;
  trigger: HTMLButtonElement;
}

const SWITCH_CHECKED_STYLES = { bg: 'accent.solid' };

export const AdminApiKeysDialog = ({ target, onDismiss }: { target: AdminApiKeysTarget; onDismiss: () => void }) => {
  const client = useQueryClient();
  const [access, setAccess] = useState<ApiKeyAccess | null>(null);
  const [authorizationHint, setAuthorizationHint] = useState<ReturnType<typeof apiKeyErrorHint>>(null);

  // Own the request lifetime in a registration, not a render initializer: StrictMode may replay setup and cleanup.
  useMountEffect(() => {
    const { owner } = target;
    const isEligible = () => {
      const session = getAuthSession();
      return (
        isAccountScopeCurrent(owner) &&
        canManageAccountApiKeys(session) &&
        session.accountEpoch === owner.epoch &&
        session.user?.user_id === owner.accountId
      );
    };
    if (!isEligible()) {
      onDismiss();
      return;
    }
    const current = createAdminApiKeyAccess(owner, client, (error) => setAuthorizationHint(apiKeyErrorHint(error)));
    const cancel = () => {
      current.dispose();
      setAccess(null);
      onDismiss();
    };
    const reconcile = () => {
      if (!isEligible()) {
        cancel();
      }
    };
    const unsubscribe = subscribeAuthSession(reconcile);
    owner.signal.addEventListener('abort', cancel);
    setAccess(current);
    return () => {
      unsubscribe();
      owner.signal.removeEventListener('abort', cancel);
      current.dispose();
    };
  });

  return access ? (
    <AdminApiKeysContent access={access} authorizationHint={authorizationHint} target={target} onDismiss={onDismiss} />
  ) : null;
};

const AdminApiKeysContent = ({
  access,
  authorizationHint,
  target,
  onDismiss,
}: {
  access: ApiKeyAccess;
  authorizationHint: ReturnType<typeof apiKeyErrorHint>;
  target: AdminApiKeysTarget;
  onDismiss: () => void;
}) => {
  const { t } = useTranslation();
  const { userId, label, owner, trigger } = target;
  const queryClient = useQueryClient();
  const { isBusy, run } = useScopedAction();
  const [isOpen, setIsOpen] = useState(true);
  const [isConfirming, setIsConfirming] = useState(false);
  const [changeFailed, setChangeFailed] = useState(false);
  const [changeHint, setChangeHint] = useState<ReturnType<typeof apiKeyErrorHint>>(null);
  const [actionFailure, setActionFailure] = useState<HistoryFailure | null>(null);
  const [historyTarget, setHistoryTarget] = useState<HistoryTarget | null>(null);
  useMountEffect(() => {
    const clearConfirmations = () => {
      setIsConfirming(false);
      setHistoryTarget(null);
    };
    access.signal.addEventListener('abort', clearConfirmations);
    return () => access.signal.removeEventListener('abort', clearConfirmations);
  });
  const permission = useQuery({ ...adminApiKeyPermissionQuery(userId, owner, access), refetchOnMount: 'always' });
  const history = useQuery({ ...adminApiKeyListQuery(userId, owner, access), refetchOnMount: 'always' });
  const permissionInput = useRef<HTMLInputElement>(null);
  const historyHeading = useRef<HTMLHeadingElement>(null);
  const historyTrigger = useRef<HTMLButtonElement | null>(null);
  const hasConfirmation = !authorizationHint && (isConfirming || historyTarget !== null);
  const canActOnHistory =
    !access.signal.aborted && history.isSuccess && !history.isFetching && !isBusy && !isConfirming;
  const currentHistoryKey = history.data?.find((key) => key.key_id === historyTarget?.key.key_id);
  const canConfirmHistoryAction =
    canActOnHistory &&
    historyTarget !== null &&
    currentHistoryKey !== undefined &&
    canApplyHistoryAction(currentHistoryKey, historyTarget.action);
  const allowed = permission.data?.user_id === userId ? permission.data.allowed : undefined;
  const canChange =
    !access.signal.aborted &&
    permission.isSuccess &&
    !permission.isFetching &&
    allowed !== undefined &&
    !isBusy &&
    historyTarget === null;

  const close = useCallback(() => {
    if (access.signal.aborted || (!isBusy && !hasConfirmation)) {
      setIsOpen(false);
    }
  }, [access, isBusy, hasConfirmation]);
  const handleOpenChange = useCallback(
    ({ open }: { open: boolean }) => {
      if (!open) {
        close();
      }
    },
    [close]
  );
  const finalFocusEl = useCallback(() => (trigger.isConnected ? trigger : null), [trigger]);
  const retry = useCallback(() => void permission.refetch(), [permission]);
  const closeConfirm = useCallback(() => setIsConfirming(false), []);
  const retryHistory = useCallback(() => void history.refetch(), [history]);
  const closeHistoryAction = useCallback(() => setHistoryTarget(null), []);
  const finalHistoryFocus = useCallback(() => {
    const button = historyTrigger.current;
    return button?.isConnected && !button.disabled ? button : historyHeading.current;
  }, []);
  const openHistoryAction = useCallback(
    (key: ApiKeyMetadata, action: HistoryAction, button: HTMLButtonElement) => {
      if (!canActOnHistory || hasConfirmation || key.user_id !== userId || !canApplyHistoryAction(key, action)) {
        return;
      }
      historyTrigger.current = button;
      setHistoryTarget({ key, action });
    },
    [canActOnHistory, hasConfirmation, userId]
  );
  const confirmHistoryAction = useCallback(async () => {
    if (
      access.signal.aborted ||
      !canConfirmHistoryAction ||
      !currentHistoryKey ||
      !historyTarget ||
      !isAccountScopeCurrent(owner)
    ) {
      return;
    }
    const { action } = historyTarget;
    setActionFailure(null);
    await run(
      async () => {
        try {
          if (action === 'remove') {
            await removeAdminApiKeyHistory(owner, userId, currentHistoryKey.key_id, access);
          } else {
            await revokeAdminApiKey(owner, userId, currentHistoryKey.key_id, access);
          }
        } finally {
          // A lost response may have committed; reconcile unless authorization was refused.
          if (!access.signal.aborted && isAccountScopeCurrent(owner)) {
            await queryClient.invalidateQueries({ queryKey: adminApiKeyAccountKey(owner, userId) });
          }
        }
      },
      (_message, error) => {
        if (!access.signal.aborted) {
          setActionFailure({ action, hint: apiKeyErrorHint(error) });
        }
      }
    );
  }, [access, canConfirmHistoryAction, currentHistoryKey, historyTarget, owner, queryClient, run, userId]);

  const changePermission = useCallback(
    async (nextAllowed: boolean) => {
      if (access.signal.aborted || !canChange || allowed === nextAllowed || !isAccountScopeCurrent(owner)) {
        return;
      }
      setChangeFailed(false);
      setChangeHint(null);
      await run(
        async () => {
          try {
            await setAdminApiKeyPermission(owner, userId, nextAllowed, access);
          } finally {
            // Reconcile uncertain outcomes only while the dialog remains authorized.
            if (!access.signal.aborted && isAccountScopeCurrent(owner)) {
              await queryClient.invalidateQueries({ queryKey: adminApiKeyAccountKey(owner, userId) });
            }
          }
        },
        (_message, error) => {
          if (!access.signal.aborted) {
            setChangeFailed(true);
            setChangeHint(apiKeyErrorHint(error));
          }
        }
      );
    },
    [access, allowed, canChange, owner, queryClient, run, userId]
  );
  const handleCheckedChange = useCallback(
    ({ checked }: { checked: boolean }) => {
      if (!canChange || checked === allowed || isConfirming) {
        return;
      }
      if (checked) {
        void changePermission(true);
      } else {
        setIsConfirming(true);
      }
    },
    [allowed, canChange, changePermission, isConfirming]
  );
  // Keep the native checkbox synchronized when the controlled permission
  // remains unchanged after cancellation or a rejected request.
  const restoreConfirmedPermission = useCallback(
    (event: React.FormEvent<HTMLLabelElement>) => {
      if (event.target instanceof HTMLInputElement && allowed !== undefined) {
        event.target.checked = allowed;
      }
    },
    [allowed]
  );

  const confirmWithdrawal = useCallback(() => changePermission(false), [changePermission]);
  // The permission control can disappear or be disabled while its confirmation closes.
  const finalWithdrawalFocus = useCallback(() => {
    const input = permissionInput.current;
    return input?.isConnected && !input.disabled ? input : historyHeading.current;
  }, []);

  return (
    <Dialog.Root
      closeOnEscape={!!authorizationHint || (!isBusy && !hasConfirmation)}
      closeOnInteractOutside={!!authorizationHint || (!isBusy && !hasConfirmation)}
      finalFocusEl={finalFocusEl}
      open={isOpen}
      scrollBehavior="inside"
      size="lg"
      onExitComplete={onDismiss}
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <Dialog.Header borderBottomWidth="1px" borderColor="border.subtle">
              <Stack gap="0.5">
                <Dialog.Title>{t('users.apiKeys.title')}</Dialog.Title>
                <Dialog.Description overflowWrap="anywhere">{label}</Dialog.Description>
              </Stack>
            </Dialog.Header>
            <Dialog.Body>
              {authorizationHint ? (
                <Text color="fg.error" role="alert">
                  {t(authorizationHint)}
                </Text>
              ) : (
                <Stack gap="3">
                  {changeFailed ? (
                    <Alert.Root status="error" variant="surface">
                      <Alert.Indicator />
                      <Alert.Content>
                        <Alert.Description>{t('users.apiKeys.changeFailed')}</Alert.Description>
                        {changeHint ? <Text fontSize="sm">{t(changeHint)}</Text> : null}
                      </Alert.Content>
                    </Alert.Root>
                  ) : null}
                  {permission.isError || (permission.isSuccess && allowed === undefined) ? (
                    <Stack align="start" gap="2">
                      <Text color="fg.error" role="alert">
                        {t('users.apiKeys.loadFailed')}
                      </Text>
                      <Button disabled={permission.isFetching || isBusy} variant="outline" onClick={retry}>
                        {t('common.retry')}
                      </Button>
                    </Stack>
                  ) : allowed === undefined ? (
                    <Center gap="2" minH="16" role="status">
                      <Spinner size="md" />
                      <Text color="fg.muted">{t('users.apiKeys.loading')}</Text>
                    </Center>
                  ) : (
                    <Switch.Root
                      alignItems="center"
                      aria-label={t('users.apiKeys.allow')}
                      checked={allowed}
                      disabled={!canChange}
                      display="flex"
                      justifyContent="space-between"
                      w="full"
                      onCheckedChange={handleCheckedChange}
                      onChange={restoreConfirmedPermission}
                    >
                      <Stack gap="0.5">
                        <Switch.Label fontSize="lg" fontWeight="500">
                          {t('users.apiKeys.allow')}
                        </Switch.Label>
                        <Text color="fg.muted" fontSize="md">
                          {t('users.apiKeys.help')}
                        </Text>
                      </Stack>
                      <Switch.HiddenInput ref={permissionInput} />
                      <Switch.Control _checked={SWITCH_CHECKED_STYLES}>
                        <Switch.Thumb />
                      </Switch.Control>
                    </Switch.Root>
                  )}
                  <ApiKeyHistory
                    disabled={isBusy || hasConfirmation}
                    failed={history.isError}
                    fetching={history.isFetching}
                    headingRef={historyHeading}
                    keys={history.data}
                    actionFailure={actionFailure}
                    onRetry={retryHistory}
                    onAction={openHistoryAction}
                  />
                </Stack>
              )}
            </Dialog.Body>
            <Dialog.Footer>
              <Button disabled={!authorizationHint && (isBusy || hasConfirmation)} variant="ghost" onClick={close}>
                {t('common.close')}
              </Button>
            </Dialog.Footer>
            <Dialog.CloseTrigger asChild>
              <CloseButton disabled={!authorizationHint && (isBusy || hasConfirmation)} />
            </Dialog.CloseTrigger>
            {!authorizationHint ? (
              <>
                <ConfirmDialog
                  body={t('users.apiKeys.withdrawBody', { name: label })}
                  confirmLabel={t('users.apiKeys.withdraw')}
                  finalFocusEl={finalWithdrawalFocus}
                  isConfirmDisabled={!canChange || allowed !== true}
                  isOpen={isConfirming}
                  title={t('users.apiKeys.withdrawTitle')}
                  onClose={closeConfirm}
                  onConfirm={confirmWithdrawal}
                />
                <ConfirmDialog
                  body={t(
                    historyTarget?.action === 'remove' ? 'users.apiKeys.removeHistoryBody' : 'users.apiKeys.revokeBody',
                    {
                      name: historyTarget ? `${historyTarget.key.name} (${historyTarget.key.key_prefix})` : '',
                      account: label,
                    }
                  )}
                  confirmLabel={t(
                    historyTarget?.action === 'remove' ? 'users.apiKeys.removeHistory' : 'users.apiKeys.revoke'
                  )}
                  finalFocusEl={finalHistoryFocus}
                  isConfirmDisabled={!canConfirmHistoryAction}
                  isOpen={historyTarget !== null}
                  title={t(
                    historyTarget?.action === 'remove'
                      ? 'users.apiKeys.removeHistoryTitle'
                      : 'users.apiKeys.revokeTitle'
                  )}
                  onClose={closeHistoryAction}
                  onConfirm={confirmHistoryAction}
                />
              </>
            ) : null}
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
