import type { UserDTO } from '@features/identity/data/api';

import { Box, Code, HStack, Spinner, Stack, Text } from '@chakra-ui/react';
import { useCapabilities } from '@features/identity/capabilities';
import { getUserLabel } from '@features/identity/core/schemas';
import {
  revokeWorkerToken,
  workerTokenAccountsQueryOptions,
  workerTokenKeys,
  workerTokensEnabledQueryOptions,
  workerTokensQueryOptions,
  type WorkerTokenDTO,
} from '@features/identity/data/workerTokens';
import { useAuthSession } from '@features/identity/session';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { normalizeServerTimestamp } from '@platform/time/serverTimestamp';
import { ApiError, getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { LoadError } from '@platform/ui/LoadError';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { PlusIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useState, type MouseEvent, type ReactNode, type RefObject } from 'react';
import { useTranslation } from 'react-i18next';

import { CreateWorkerTokenDialog } from './CreateWorkerTokenDialog';

/** Admin-only: the tokens other machines use to connect to this Invoke. */
export const WorkerTokensSettings = ({ onOpenUsers }: { onOpenUsers: () => void }) => {
  const { t } = useTranslation();
  const session = useAuthSession();
  const { canManageAppConfig } = useCapabilities();

  if (!canManageAppConfig) {
    return null;
  }

  if (!session.multiuserEnabled) {
    return (
      <Text color="fg.muted" fontSize="md">
        {t('workerTokens.singleUser')}
      </Text>
    );
  }

  return <WorkerTokensManager key={session.user?.user_id} onOpenUsers={onOpenUsers} />;
};

const WorkerTokensManager = ({ onOpenUsers }: { onOpenUsers: () => void }) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const owner = captureAccountScope();
  const enabled = useQuery(workerTokensEnabledQueryOptions(owner));
  const isEnabled = enabled.data === true;
  const tokens = useQuery({ ...workerTokensQueryOptions(owner), enabled: isEnabled });
  const accounts = useQuery({ ...workerTokenAccountsQueryOptions(owner), enabled: isEnabled });

  // A retry of a read with no data clears its error while it runs; the alert and its focused button must stay.
  const failed = [enabled, tokens, accounts].filter(
    (query) => query.isError || (query.isFetching && query.data === undefined && query.errorUpdateCount > 0)
  );
  const retry = useCallback(
    () =>
      queryClient.refetchQueries({
        predicate: (query) => query.state.errorUpdateCount > 0,
        queryKey: workerTokenKeys.forAccount(captureAccountScope()),
        type: 'active',
      }),
    [queryClient]
  );
  const rootRef = useRef<HTMLDivElement>(null);
  const createButtonRef = useRef<HTMLButtonElement>(null);
  const focusSection = useCallback(() => (createButtonRef.current ?? rootRef.current)?.focus(), []);
  const loadError = failed.length ? (
    <LoadError
      detail={failed[0].error ? getApiErrorMessage(failed[0].error, '') : null}
      isRetrying={failed.some((query) => query.isFetching)}
      layout="inline"
      message={t('workerTokens.couldNotLoad')}
      size="md"
      onFocusLost={focusSection}
      onRetry={retry}
    />
  ) : null;

  let content: ReactNode;

  if (enabled.data === false) {
    content = (
      <Stack align="start" gap="1.5">
        <Text color="fg.muted" fontSize="md">
          {t('workerTokens.disabled')}
        </Text>
        <Code fontSize="md">remote_workers_enabled: true</Code>
      </Stack>
    );
  } else if (!tokens.data || !accounts.data) {
    content = loadError ?? <Spinner aria-label={t('common.loading')} size="lg" />;
  } else {
    content = (
      <Stack gap="3">
        {loadError}
        <WorkerTokenList
          createButtonRef={createButtonRef}
          tokens={tokens.data}
          users={accounts.data}
          onOpenUsers={onOpenUsers}
        />
      </Stack>
    );
  }

  // The wrapper outlives every state, so focus has somewhere to go when a retry removes its button.
  return (
    <Box ref={rootRef} outline="none" tabIndex={-1}>
      {content}
    </Box>
  );
};

const WorkerTokenList = ({
  createButtonRef,
  onOpenUsers,
  tokens,
  users,
}: {
  createButtonRef: RefObject<HTMLButtonElement | null>;
  onOpenUsers: () => void;
  tokens: readonly WorkerTokenDTO[];
  users: readonly UserDTO[];
}) => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const revokeOpenerRef = useRef<HTMLButtonElement | null>(null);
  const isRevokedRef = useRef(false);
  const [isCreateOpen, setIsCreateOpen] = useState(false);
  const [revokeTarget, setRevokeTarget] = useState<WorkerTokenDTO | null>(null);
  const [revokeError, setRevokeError] = useState<string | null>(null);

  const usersById = useMemo(() => new Map(users.map((user) => [user.user_id, user])), [users]);
  // The backend refuses administrators: a queued job would carry their admin reach.
  const eligibleAccounts = useMemo(() => users.filter((user) => user.is_active && !user.is_admin), [users]);

  const refreshTokens = useCallback(
    () => queryClient.invalidateQueries({ queryKey: workerTokenKeys.tokens(captureAccountScope()) }),
    [queryClient]
  );
  const openCreate = useCallback(() => {
    setRevokeError(null);
    setIsCreateOpen(true);
  }, []);
  const closeCreate = useCallback(() => setIsCreateOpen(false), []);
  // Closed before leaving: the Launchpad keeps its pages mounted, and the dialog would greet the way back.
  const openUsers = useCallback(() => {
    setIsCreateOpen(false);
    onOpenUsers();
  }, [onOpenUsers]);
  const openRevoke = useCallback((token: WorkerTokenDTO, opener: HTMLButtonElement) => {
    revokeOpenerRef.current = opener;
    isRevokedRef.current = false;
    setRevokeError(null);
    setRevokeTarget(token);
  }, []);
  const closeRevoke = useCallback(() => setRevokeTarget(null), []);
  const focusCreateButton = useCallback(() => createButtonRef.current, [createButtonRef]);
  // Back to the row's button, unless the row is going away.
  const getRevokeFinalFocus = useCallback(() => {
    const opener = isRevokedRef.current ? null : revokeOpenerRef.current;

    return opener?.isConnected ? opener : createButtonRef.current;
  }, [createButtonRef]);

  const confirmRevoke = useCallback(async () => {
    if (!revokeTarget) {
      return;
    }

    try {
      await revokeWorkerToken(revokeTarget.id);
      isRevokedRef.current = true;
    } catch (error) {
      if (error instanceof ApiError && error.status === 404) {
        isRevokedRef.current = true;
      } else {
        setRevokeError(`${t('workerTokens.couldNotRevoke')} ${getApiErrorMessage(error, '')}`.trim());
      }
    }
    // Also after a failure: the token may already be gone.
    await refreshTokens();
  }, [refreshTokens, revokeTarget, t]);

  return (
    <Stack align="start" gap="3">
      {tokens.length ? (
        <Box
          as="ul"
          aria-label={t('workerTokens.listLabel')}
          borderColor="border.subtle"
          borderWidth="1px"
          listStyleType="none"
          rounded="lg"
          w="full"
        >
          {tokens.map((token) => {
            const user = token.user_id === null ? undefined : usersById.get(token.user_id);

            return (
              <WorkerTokenRow
                key={token.id}
                accountLabel={
                  token.user_id === null ? t('workerTokens.noAccount') : user ? getUserLabel(user) : token.user_id
                }
                blockedReason={
                  user?.is_active === false
                    ? t('workerTokens.accountDeactivated')
                    : user?.is_admin
                      ? t('workerTokens.accountIsAdmin')
                      : null
                }
                token={token}
                onRevoke={openRevoke}
              />
            );
          })}
        </Box>
      ) : (
        <Text color="fg.muted" fontSize="md">
          {t('workerTokens.empty')}
        </Text>
      )}
      {revokeError ? (
        <Text color="fg.error" fontSize="md" role="alert">
          {revokeError}
        </Text>
      ) : null}
      <Button ref={createButtonRef} size="lg" variant="outline" onClick={openCreate}>
        <PlusIcon />
        {t('workerTokens.create')}
      </Button>
      <CreateWorkerTokenDialog
        accounts={eligibleAccounts}
        finalFocusEl={focusCreateButton}
        isOpen={isCreateOpen}
        onClose={closeCreate}
        onCreated={refreshTokens}
        onOpenUsers={openUsers}
      />
      <ConfirmDialog
        body={t('workerTokens.revokeBody', { name: revokeTarget?.name ?? '' })}
        confirmLabel={t('workerTokens.revoke')}
        finalFocusEl={getRevokeFinalFocus}
        isOpen={revokeTarget !== null}
        title={t('workerTokens.revokeTitle')}
        onClose={closeRevoke}
        onConfirm={confirmRevoke}
      />
    </Stack>
  );
};

const formatTimestamp = (value: string): string => {
  const date = new Date(normalizeServerTimestamp(value));

  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
};

const WorkerTokenRow = ({
  accountLabel,
  blockedReason,
  onRevoke,
  token,
}: {
  accountLabel: string;
  /** Why the server refuses this token at the moment. */
  blockedReason: string | null;
  onRevoke: (token: WorkerTokenDTO, opener: HTMLButtonElement) => void;
  token: WorkerTokenDTO;
}) => {
  const { t } = useTranslation();
  const handleRevoke = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => onRevoke(token, event.currentTarget),
    [onRevoke, token]
  );

  return (
    <HStack as="li" borderColor="border.subtle" gap="3" px="3" py="2" _notFirst={ROW_DIVIDER}>
      <Stack flex="1" gap="0.5" minW="0" overflowWrap="anywhere">
        <Text color="fg" fontSize="md" fontWeight="600">
          {token.name}
        </Text>
        <Text color="fg.muted" fontSize="md">
          {token.purpose === 'remote_invoke' ? t('workerTokens.typeRemoteInvoke') : t('workerTokens.typeLeanWorker')}
          {' · '}
          {accountLabel}
        </Text>
        {blockedReason ? (
          <Text color="fg.error" fontSize="md">
            {blockedReason}
          </Text>
        ) : null}
        <Text color="fg.muted" fontSize="xs">
          {t('workerTokens.createdAt', { date: formatTimestamp(token.created_at) })}
          {' · '}
          {token.last_used_at
            ? t('workerTokens.lastUsedAt', { date: formatTimestamp(token.last_used_at) })
            : t('workerTokens.neverUsed')}
        </Text>
      </Stack>
      <Button
        aria-label={t('workerTokens.revokeNamed', { name: token.name })}
        flexShrink={0}
        size="sm"
        variant="ghost"
        onClick={handleRevoke}
      >
        {t('workerTokens.revoke')}
      </Button>
    </HStack>
  );
};

const ROW_DIVIDER = { borderTopWidth: '1px' };
