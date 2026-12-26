import type { ApiKeyMetadata } from '@features/identity/data/apiKeyRequests';
import type { MouseEvent, RefObject } from 'react';

import { Alert, Badge, Box, Center, Heading, HStack, Spinner, Stack, Text } from '@chakra-ui/react';
import { Button, IconButton } from '@platform/ui/Button';
import { Trash2Icon } from 'lucide-react';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { apiKeyErrorHint } from './apiKeyErrorHint';

const PAGE_SIZE = 10;

export type HistoryAction = 'revoke' | 'remove';
export type HistoryTarget = { key: ApiKeyMetadata; action: HistoryAction };
export type HistoryFailure = { action: HistoryAction; hint: ReturnType<typeof apiKeyErrorHint> };

export const canApplyHistoryAction = (key: ApiKeyMetadata, action: HistoryAction): boolean =>
  action === 'revoke' ? key.status !== 'revoked' : key.status !== 'active';

const formatTimestamp = (value: string | null, fallback: string): string => {
  if (!value) {
    return fallback;
  }
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? fallback : date.toLocaleString();
};

/** Move focus before a history action is removed or becomes natively disabled. */
const useHistoryActionRef = (headingRef: RefObject<HTMLHeadingElement | null>, disabled: boolean) => {
  const current = useRef<HTMLButtonElement>(null);
  const ref = useCallback(
    (button: HTMLButtonElement | null) => {
      const previous = current.current;
      if (button === null && previous && previous.ownerDocument.activeElement === previous) {
        const heading = headingRef.current;
        if (heading?.isConnected) {
          heading.focus();
        }
      }
      current.current = button;
    },
    [headingRef]
  );
  // React detaches the active ref before applying the disabled state or removing the action.
  return disabled ? undefined : ref;
};

const KeyEntry = ({
  item,
  disabled,
  headingRef,
  onAction,
}: {
  item: ApiKeyMetadata;
  disabled: boolean;
  headingRef: RefObject<HTMLHeadingElement | null>;
  onAction: (key: ApiKeyMetadata, action: HistoryAction, button: HTMLButtonElement) => void;
}) => {
  const { t } = useTranslation();
  const actionRef = useHistoryActionRef(headingRef, disabled);
  const removeRef = useHistoryActionRef(headingRef, disabled);
  const revoke = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => onAction(item, 'revoke', event.currentTarget),
    [item, onAction]
  );
  const remove = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => onAction(item, 'remove', event.currentTarget),
    [item, onAction]
  );
  const name = `${item.name} (${item.key_prefix})`;
  const statusLabels = {
    active: t('users.apiKeys.status.active'),
    expired: t('users.apiKeys.status.expired'),
    invalidated: t('users.apiKeys.status.invalidated'),
    revoked: t('users.apiKeys.status.revoked'),
  };
  return (
    <Stack borderColor="border.subtle" borderWidth="1px" gap="2" p="3" rounded="md">
      <HStack align="start" justify="space-between" wrap="wrap">
        <Stack flex="1" gap="0.5" minW="0">
          <Text fontWeight="600" overflowWrap="anywhere">
            {item.name}
          </Text>
          <Text color="fg.muted" fontFamily="mono" fontSize="sm" overflowWrap="anywhere">
            {item.key_prefix}
          </Text>
        </Stack>
        <HStack gap="1">
          <Badge colorPalette={item.status === 'active' ? 'green' : 'gray'} variant="surface">
            {statusLabels[item.status]}
          </Badge>
          {canApplyHistoryAction(item, 'remove') ? (
            <IconButton
              ref={removeRef}
              aria-label={t('users.apiKeys.removeHistoryNamed', { name })}
              color="fg.muted"
              disabled={disabled}
              size="sm"
              tooltip={t('users.apiKeys.removeHistory')}
              variant="ghost"
              onClick={remove}
            >
              <Trash2Icon />
            </IconButton>
          ) : null}
        </HStack>
      </HStack>
      <Box as="dl" fontSize="sm" m="0">
        <Text as="dt" color="fg.muted">
          {t('users.apiKeys.created')}
        </Text>
        <Text as="dd" m="0">
          {formatTimestamp(item.created_at, '—')}
        </Text>
        <Text as="dt" color="fg.muted">
          {t('users.apiKeys.expires')}
        </Text>
        <Text as="dd" m="0">
          {formatTimestamp(item.expires_at, '—')}
        </Text>
        <Text as="dt" color="fg.muted">
          {t('users.apiKeys.lastUsed')}
        </Text>
        <Text as="dd" m="0">
          {formatTimestamp(item.last_used_at, t('users.never'))}
        </Text>
        {item.revoked_at !== null ? (
          <>
            <Text as="dt" color="fg.muted">
              {t('users.apiKeys.revokedAt')}
            </Text>
            <Text as="dd" m="0">
              {formatTimestamp(item.revoked_at, '—')}
            </Text>
          </>
        ) : null}
      </Box>
      {canApplyHistoryAction(item, 'revoke') ? (
        <Button
          ref={actionRef}
          alignSelf="end"
          aria-label={t('users.apiKeys.revokeNamed', { name })}
          colorPalette="red"
          disabled={disabled}
          variant="outline"
          onClick={revoke}
        >
          {t('users.apiKeys.revoke')}
        </Button>
      ) : null}
    </Stack>
  );
};

/** The server returns at most 100 retained metadata records; paginate that single snapshot locally. */
export const ApiKeyHistory = ({
  disabled,
  failed,
  fetching,
  headingRef,
  keys,
  actionFailure,
  onRetry,
  onAction,
}: {
  disabled: boolean;
  failed: boolean;
  fetching: boolean;
  headingRef: RefObject<HTMLHeadingElement | null>;
  keys: ApiKeyMetadata[] | undefined;
  actionFailure: HistoryFailure | null;
  onRetry: () => void;
  onAction: (key: ApiKeyMetadata, action: HistoryAction, button: HTMLButtonElement) => void;
}) => {
  const { t } = useTranslation();
  const [pageIndex, setPageIndex] = useState(0);
  const pageCount = Math.max(1, Math.ceil((keys?.length ?? 0) / PAGE_SIZE));
  const page = Math.min(pageIndex, pageCount - 1);
  const actionsDisabled = disabled || fetching;
  const previousDisabled = actionsDisabled || page === 0;
  const nextDisabled = actionsDisabled || page === pageCount - 1;
  const retryRef = useHistoryActionRef(headingRef, actionsDisabled);
  const previousRef = useHistoryActionRef(headingRef, previousDisabled);
  const nextRef = useHistoryActionRef(headingRef, nextDisabled);
  const previous = useCallback(() => {
    const targetPage = Math.max(0, page - 1);
    // The focused pagination button becomes disabled at the boundary.
    if (targetPage === 0) {
      headingRef.current?.focus();
    }
    setPageIndex(targetPage);
  }, [headingRef, page]);
  const next = useCallback(() => {
    const targetPage = Math.min(pageCount - 1, page + 1);
    if (targetPage === pageCount - 1) {
      headingRef.current?.focus();
    }
    setPageIndex(targetPage);
  }, [headingRef, page, pageCount]);
  return (
    <Stack borderColor="border.subtle" borderTopWidth="1px" gap="3" pt="3">
      <Heading ref={headingRef} fontSize="lg" tabIndex={-1}>
        {t('users.apiKeys.history')}
      </Heading>
      {actionFailure ? (
        <Alert.Root status="error" variant="surface">
          <Alert.Indicator />
          <Alert.Content>
            <Alert.Description>
              {t(
                actionFailure.action === 'remove' ? 'users.apiKeys.removeHistoryFailed' : 'users.apiKeys.revokeFailed'
              )}
            </Alert.Description>
            {actionFailure.hint ? <Text fontSize="sm">{t(actionFailure.hint)}</Text> : null}
          </Alert.Content>
        </Alert.Root>
      ) : null}
      {failed ? (
        <Stack align="start" gap="2">
          <Text color="fg.error" role="alert">
            {t('users.apiKeys.historyFailed')}
          </Text>
          <Button ref={retryRef} disabled={actionsDisabled} variant="outline" onClick={onRetry}>
            {t('common.retry')}
          </Button>
        </Stack>
      ) : keys === undefined ? (
        <Center gap="2" minH="16" role="status">
          <Spinner size="md" />
          <Text color="fg.muted">{t('users.apiKeys.historyLoading')}</Text>
        </Center>
      ) : keys.length === 0 ? (
        <Text color="fg.muted">{t('users.apiKeys.empty')}</Text>
      ) : (
        <>
          {keys.slice(page * PAGE_SIZE, (page + 1) * PAGE_SIZE).map((key) => (
            <KeyEntry
              key={key.key_id}
              item={key}
              disabled={actionsDisabled}
              headingRef={headingRef}
              onAction={onAction}
            />
          ))}
          {pageCount > 1 ? (
            <HStack justify="space-between" wrap="wrap">
              <Button ref={previousRef} disabled={previousDisabled} variant="outline" onClick={previous}>
                {t('users.apiKeys.previous')}
              </Button>
              <Text color="fg.muted" fontSize="sm" role="status">
                {t('users.apiKeys.page', { page: page + 1, total: pageCount })}
              </Text>
              <Button ref={nextRef} disabled={nextDisabled} variant="outline" onClick={next}>
                {t('users.apiKeys.next')}
              </Button>
            </HStack>
          ) : null}
        </>
      )}
    </Stack>
  );
};
