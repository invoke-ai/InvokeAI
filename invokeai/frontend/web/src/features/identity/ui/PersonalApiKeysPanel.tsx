import type { ApiKeyAccess, ApiKeyMetadata } from '@features/identity/data/apiKeyRequests';
import type { ApiKeyCreateRequest } from '@features/identity/data/personalApiKeys';

import { Alert, Box, Center, Spinner, Stack, Text } from '@chakra-ui/react';
import { canAccessPersonalApiKeys } from '@features/identity/capabilities';
import {
  createPersonalApiKey,
  createPersonalApiKeyAccess,
  personalApiKeyListQuery,
  personalApiKeyOwnerKey,
  personalApiKeyPermissionQuery,
  removePersonalApiKeyHistory,
  revokePersonalApiKey,
} from '@features/identity/data/personalApiKeys';
import { getAuthSession, useAuthSession } from '@features/identity/session';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useScopedAction } from '@platform/react/useScopedAction';
import { isAccountScopeCurrent, type AccountScope } from '@platform/state/accountLifecycle';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { ApiKeyCreateForm } from './ApiKeyCreateForm';
import { apiKeyErrorHint } from './apiKeyErrorHint';
import {
  ApiKeyHistory,
  canApplyHistoryAction,
  type HistoryAction,
  type HistoryFailure,
  type HistoryTarget,
} from './ApiKeyHistory';
import { ApiKeySecretDisclosure } from './ApiKeySecretDisclosure';

export const PersonalApiKeysPanel = ({ owner, dialogSignal }: { owner: AccountScope; dialogSignal: AbortSignal }) => {
  const { t } = useTranslation();
  const client = useQueryClient();
  const [access, setAccess] = useState<ApiKeyAccess | null>(null);
  const [refused, setRefused] = useState<number | null>(null);
  const active = useRef<ApiKeyAccess | null>(null);
  const isEligible = useCallback(() => {
    const session = getAuthSession();
    return (
      !dialogSignal.aborted &&
      isAccountScopeCurrent(owner) &&
      canAccessPersonalApiKeys(session) &&
      session.accountEpoch === owner.epoch &&
      session.user?.user_id === owner.accountId
    );
  }, [dialogSignal, owner]);
  const retire = useCallback(() => {
    active.current?.dispose();
    active.current = null;
  }, []);
  const start = useCallback(() => {
    if (!isEligible() || (active.current && !active.current.signal.aborted)) {
      return;
    }
    retire();
    const next = createPersonalApiKeyAccess(owner, client, (error) => setRefused(error.status));
    active.current = next;
    setRefused(null);
    setAccess(next);
  }, [client, isEligible, owner, retire]);

  // Register a fresh request lifetime on each mount, including StrictMode's setup/cleanup replay.
  useMountEffect(() => {
    const cancel = () => {
      retire();
      setAccess(null);
    };
    dialogSignal.addEventListener('abort', cancel);
    owner.signal.addEventListener('abort', cancel);
    start();
    return () => {
      dialogSignal.removeEventListener('abort', cancel);
      owner.signal.removeEventListener('abort', cancel);
      retire();
    };
  });

  if (refused !== null) {
    return (
      <Stack align="start" gap="2">
        <Text color="fg.error" role="alert">
          {t(refused === 401 ? 'users.apiKeys.errorSession' : 'users.apiKeys.errorForbidden')}
        </Text>
        {refused === 403 ? (
          <Button variant="outline" onClick={start}>
            {t('users.apiKeys.recheck')}
          </Button>
        ) : null}
      </Stack>
    );
  }
  if (!access) {
    return (
      <Center gap="2" minH="16" role="status">
        <Spinner size="md" />
        <Text color="fg.muted">{t('users.apiKeys.personalLoading')}</Text>
      </Center>
    );
  }
  return <PersonalApiKeysContent access={access} />;
};

const hasActiveCredential = (keys: ApiKeyMetadata[] | undefined, credential: ApiKeyMetadata): boolean =>
  keys?.some(
    (key) => key.key_id === credential.key_id && key.key_prefix === credential.key_prefix && key.status === 'active'
  ) === true;

const PersonalApiKeysContent = ({ access }: { access: ApiKeyAccess }) => {
  const { t } = useTranslation();
  const session = useAuthSession();
  const client = useQueryClient();
  const { isBusy, run } = useScopedAction();
  const [secret, setSecret] = useState<{ value: string; access: Pick<ApiKeyAccess, 'owner' | 'signal'> } | null>(null);
  const disclosure = useRef<{ controller: AbortController; metadata: ApiKeyMetadata } | null>(null);
  const disclosureRegion = useRef<HTMLDivElement>(null);
  const [createFailed, setCreateFailed] = useState(false);
  const [createHint, setCreateHint] = useState<ReturnType<typeof apiKeyErrorHint>>(null);
  const [actionFailure, setActionFailure] = useState<HistoryFailure | null>(null);
  const [historyTarget, setHistoryTarget] = useState<HistoryTarget | null>(null);
  const historyHeading = useRef<HTMLHeadingElement>(null);
  const historyTrigger = useRef<HTMLButtonElement | null>(null);
  const permissionGeneration = useRef(0);
  const permissionOptions = personalApiKeyPermissionQuery(access);
  const permission = useQuery({ ...permissionOptions, refetchOnMount: 'always' });
  const historyOptions = personalApiKeyListQuery(access);
  const history = useQuery({ ...historyOptions, refetchOnMount: 'always' });
  const allowed = permission.isSuccess && permission.data.allowed;
  const maxLifetimeDays = session.apiKeys?.maxLifetimeDays ?? 0;
  const canCreate =
    !access.signal.aborted &&
    allowed &&
    !permission.isFetching &&
    history.isSuccess &&
    !history.isFetching &&
    !isBusy &&
    historyTarget === null &&
    secret === null;
  const canActOnHistory =
    !access.signal.aborted && history.isSuccess && !history.isFetching && !isBusy && secret === null;
  const currentHistoryKey = history.data?.find((item) => item.key_id === historyTarget?.key.key_id);
  const canConfirmHistoryAction =
    canActOnHistory &&
    historyTarget !== null &&
    currentHistoryKey !== undefined &&
    canApplyHistoryAction(currentHistoryKey, historyTarget.action);

  const clearDisclosure = useCallback(() => {
    const region = disclosureRegion.current;
    const restoreFocus = region?.contains(region.ownerDocument.activeElement);
    const current = disclosure.current;
    disclosure.current = null;
    current?.controller.abort();
    setSecret(null);
    if (restoreFocus && !access.signal.aborted && !access.owner.signal.aborted) {
      historyHeading.current?.focus();
    }
  }, [access]);

  // Query owns permission; a denied or failed read retires any disclosure and fences in-flight issuance, even if
  // another read restores permission before the issuance response arrives.
  useMountEffect(() => {
    const queryKey = permissionOptions.queryKey;
    const historyKey = historyOptions.queryKey;
    const invalidateDisclosure = () => {
      permissionGeneration.current += 1;
      clearDisclosure();
    };
    const unsubscribe = client.getQueryCache().subscribe((event) => {
      if (
        event.query.queryKey.length === queryKey.length &&
        queryKey.every((part, index) => event.query.queryKey[index] === part) &&
        (event.type === 'removed' || event.type === 'updated')
      ) {
        if (
          event.type === 'removed' ||
          event.query.state.status !== 'success' ||
          client.getQueryData(queryKey)?.allowed !== true
        ) {
          invalidateDisclosure();
        }
      }
      const current = disclosure.current;
      if (
        current &&
        event.type === 'updated' &&
        event.action.type === 'success' &&
        event.query.queryKey.length === historyKey.length &&
        historyKey.every((part, index) => event.query.queryKey[index] === part) &&
        !hasActiveCredential(client.getQueryData(historyKey), current.metadata)
      ) {
        // A successful history observation may retire a credential without changing creation permission.
        clearDisclosure();
      }
    });
    access.signal.addEventListener('abort', invalidateDisclosure);
    access.owner.signal.addEventListener('abort', invalidateDisclosure);
    return () => {
      unsubscribe();
      access.signal.removeEventListener('abort', invalidateDisclosure);
      access.owner.signal.removeEventListener('abort', invalidateDisclosure);
      disclosure.current?.controller.abort();
      disclosure.current = null;
    };
  });

  const reconcile = useCallback(async () => {
    if (!access.signal.aborted && isAccountScopeCurrent(access.owner)) {
      await client.invalidateQueries({ queryKey: personalApiKeyOwnerKey(access.owner) });
    }
  }, [access, client]);
  const create = useCallback(
    async (input: ApiKeyCreateRequest) => {
      const currentPermission = personalApiKeyPermissionQuery(access);
      if (
        !canCreate ||
        access.signal.aborted ||
        !isAccountScopeCurrent(access.owner) ||
        client.getQueryState(currentPermission.queryKey)?.status !== 'success' ||
        client.getQueryData(currentPermission.queryKey)?.allowed !== true
      ) {
        return false;
      }
      const generation = permissionGeneration.current;
      setCreateFailed(false);
      setCreateHint(null);
      return await run(
        async () => {
          const created = await createPersonalApiKey(access, input).finally(reconcile);
          if (access.signal.aborted || !isAccountScopeCurrent(access.owner)) {
            throw new Error('API-key access ended.');
          }
          const options = personalApiKeyPermissionQuery(access);
          const list = personalApiKeyListQuery(access);
          const confirmedPermission = client.getQueryState(options.queryKey);
          const confirmedHistory = client.getQueryState(list.queryKey);
          if (
            generation !== permissionGeneration.current ||
            confirmedPermission?.status !== 'success' ||
            confirmedPermission.fetchStatus !== 'idle' ||
            confirmedPermission.isInvalidated ||
            client.getQueryData(options.queryKey)?.allowed !== true ||
            confirmedHistory?.status !== 'success' ||
            confirmedHistory.fetchStatus !== 'idle' ||
            confirmedHistory.isInvalidated ||
            !hasActiveCredential(client.getQueryData(list.queryKey), created.metadata)
          ) {
            throw new Error('API-key disclosure no longer authorized.');
          }
          const controller = new AbortController();
          disclosure.current?.controller.abort();
          disclosure.current = { controller, metadata: created.metadata };
          setSecret({
            value: created.secret,
            access: { owner: access.owner, signal: AbortSignal.any([access.signal, controller.signal]) },
          });
        },
        (_message, error) => {
          if (!access.signal.aborted) {
            setCreateFailed(true);
            setCreateHint(apiKeyErrorHint(error));
          }
        }
      );
    },
    [access, canCreate, client, reconcile, run]
  );
  const dismissSecret = useCallback(() => {
    clearDisclosure();
    historyHeading.current?.focus();
  }, [clearDisclosure]);
  const retryPermission = useCallback(() => permission.refetch(), [permission]);
  const retryHistory = useCallback(() => void history.refetch(), [history]);
  const openHistoryAction = useCallback(
    (key: ApiKeyMetadata, action: HistoryAction, button: HTMLButtonElement) => {
      if (
        !canActOnHistory ||
        historyTarget !== null ||
        key.user_id !== access.owner.accountId ||
        !canApplyHistoryAction(key, action)
      ) {
        return;
      }
      historyTrigger.current = button;
      setHistoryTarget({ key, action });
    },
    [access, canActOnHistory, historyTarget]
  );
  const closeHistoryAction = useCallback(() => setHistoryTarget(null), []);
  const finalHistoryFocus = useCallback(() => {
    const button = historyTrigger.current;
    return button?.isConnected && !button.disabled ? button : historyHeading.current;
  }, []);
  const confirmHistoryAction = useCallback(async () => {
    if (
      !canConfirmHistoryAction ||
      !currentHistoryKey ||
      !historyTarget ||
      access.signal.aborted ||
      !isAccountScopeCurrent(access.owner)
    ) {
      return;
    }
    const { action } = historyTarget;
    setActionFailure(null);
    await run(
      () =>
        (action === 'remove'
          ? removePersonalApiKeyHistory(access, currentHistoryKey.key_id)
          : revokePersonalApiKey(access, currentHistoryKey.key_id)
        ).finally(reconcile),
      (_message, error) => {
        if (!access.signal.aborted) {
          setActionFailure({ action, hint: apiKeyErrorHint(error) });
        }
      }
    );
  }, [access, canConfirmHistoryAction, currentHistoryKey, historyTarget, reconcile, run]);

  return (
    <Stack gap="3">
      {createFailed ? (
        <Alert.Root status="error" variant="surface">
          <Alert.Indicator />
          <Alert.Content>
            <Alert.Description>{t('users.apiKeys.createUncertain')}</Alert.Description>
            {createHint ? <Text fontSize="md">{t(createHint)}</Text> : null}
          </Alert.Content>
        </Alert.Root>
      ) : null}
      {permission.isError ? (
        <Stack align="start" gap="2">
          <Text color="fg.error" role="alert">
            {t('users.apiKeys.loadFailed')}
          </Text>
          <Button disabled={permission.isFetching || isBusy} variant="outline" onClick={retryPermission}>
            {t('common.retry')}
          </Button>
        </Stack>
      ) : permission.isSuccess ? (
        allowed ? (
          secret !== null ? (
            <Box ref={disclosureRegion}>
              <ApiKeySecretDisclosure access={secret.access} secret={secret.value} onDismiss={dismissSecret} />
            </Box>
          ) : (
            <ApiKeyCreateForm disabled={!canCreate} maxLifetimeDays={maxLifetimeDays} onCreate={create} />
          )
        ) : (
          <Text role="status">{t('users.apiKeys.creationNotAllowed')}</Text>
        )
      ) : (
        <Center gap="2" minH="16" role="status">
          <Spinner size="md" />
          <Text color="fg.muted">{t('users.apiKeys.loading')}</Text>
        </Center>
      )}
      <ApiKeyHistory
        disabled={isBusy || secret !== null || historyTarget !== null}
        failed={history.isError}
        fetching={history.isFetching}
        headingRef={historyHeading}
        keys={history.data}
        actionFailure={actionFailure}
        onRetry={retryHistory}
        onAction={openHistoryAction}
      />
      <ConfirmDialog
        body={t(
          historyTarget?.action === 'remove' ? 'users.apiKeys.removeHistoryBody' : 'users.apiKeys.personalRevokeBody',
          {
            name: historyTarget ? `${historyTarget.key.name} (${historyTarget.key.key_prefix})` : '',
          }
        )}
        confirmLabel={t(historyTarget?.action === 'remove' ? 'users.apiKeys.removeHistory' : 'users.apiKeys.revoke')}
        finalFocusEl={finalHistoryFocus}
        isConfirmDisabled={!canConfirmHistoryAction}
        isOpen={historyTarget !== null}
        title={t(historyTarget?.action === 'remove' ? 'users.apiKeys.removeHistoryTitle' : 'users.apiKeys.revokeTitle')}
        onClose={closeHistoryAction}
        onConfirm={confirmHistoryAction}
      />
    </Stack>
  );
};
