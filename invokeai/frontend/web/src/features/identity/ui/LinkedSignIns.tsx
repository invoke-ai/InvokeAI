import type { TFunction } from 'i18next';

import { chakra, HStack, Input, Stack, Text } from '@chakra-ui/react';
import { linkUserIdentity, unlinkUserIdentity, type UserIdentityDTO } from '@features/identity/data/api';
import { IDENTITIES_QUERY_KEY, ownIdentitiesQuery, userIdentitiesQuery } from '@features/identity/data/identityQueries';
import { useIdentityNotify } from '@features/identity/ui/useIdentityNotify';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, IconButton } from '@platform/ui/Button';
import { ConfirmDialog } from '@platform/ui/ConfirmDialog';
import { Field, FieldLabel } from '@platform/ui/Field';
import { Tooltip } from '@platform/ui/Tooltip';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Link2OffIcon } from 'lucide-react';
import { useCallback, useState, type ChangeEvent, type FormEvent } from 'react';
import { useTranslation } from 'react-i18next';

/** Spaces and tabs only, as the server trims a proxy ID: any other space is part of it. */
const trimSubject = (subject: string): string => subject.replace(/^[ \t]+|[ \t]+$/g, '');

const formatLastSignIn = (value: string | null | undefined, neverLabel: string): string => {
  const date = value ? new Date(value) : null;

  return date === null || Number.isNaN(date.getTime()) ? neverLabel : date.toLocaleString();
};

/** An OpenID Connect identity's provider is its issuer URL; its host says which provider that is. */
const describeProvider = (t: TFunction, provider: string): string | null => {
  if (provider === 'proxy') {
    return null;
  }

  try {
    const { host, protocol } = new URL(provider);

    return protocol === 'https:' || protocol === 'http:' ? t('users.signIns.providerHost', { host }) : provider;
  } catch {
    return provider;
  }
};

const IdentityRow = ({
  identity,
  onUnlink,
}: {
  identity: UserIdentityDTO;
  onUnlink?: (identity: UserIdentityDTO) => void;
}) => {
  const { t } = useTranslation();
  const handleUnlink = useCallback(() => onUnlink?.(identity), [identity, onUnlink]);
  // The built-in proxy provider is not worth naming; any other provider is.
  const details = [
    describeProvider(t, identity.provider),
    identity.email ?? null,
    `${t('users.lastSignIn')}: ${formatLastSignIn(identity.last_login_at, t('users.never'))}`,
  ].filter((part) => part !== null);

  return (
    <HStack justify="space-between" role="listitem">
      <Stack gap="0">
        <Text fontSize="md" fontWeight="600">
          {identity.subject}
        </Text>
        <Text color="fg.muted" fontSize="xs">
          {details.join(' · ')}
        </Text>
      </Stack>
      {onUnlink ? (
        <Tooltip content={t('users.signIns.unlinkNamed', { name: identity.subject })} showArrow>
          <IconButton
            aria-label={t('users.signIns.unlinkNamed', { name: identity.subject })}
            color="fg.muted"
            size="sm"
            variant="ghost"
            onClick={handleUnlink}
          >
            <Link2OffIcon />
          </IconButton>
        </Tooltip>
      ) : null}
    </HStack>
  );
};

const LoadFailed = ({ onRetry }: { onRetry: () => void }) => {
  const { t } = useTranslation();

  return (
    <Stack align="flex-start" gap="2">
      <FieldLabel>{t('users.signIns.title')}</FieldLabel>
      <Text color="fg.error" fontSize="md" role="alert">
        {t('users.signIns.couldNotLoad')}
      </Text>
      <Button size="sm" variant="outline" onClick={onRetry}>
        {t('common.retry')}
      </Button>
    </Stack>
  );
};

/** The person's own linked sign-ins, read-only: only an administrator changes them. Absent when there is nothing to say. */
export const OwnSignIns = ({ externalSignInEnabled, userId }: { externalSignInEnabled: boolean; userId: string }) => {
  const { t } = useTranslation();
  const { data, isError, refetch } = useQuery(ownIdentitiesQuery(userId));
  const retry = useCallback(() => void refetch(), [refetch]);

  if (isError) {
    return <LoadFailed onRetry={retry} />;
  }

  if (data === undefined || (!externalSignInEnabled && data.length === 0)) {
    return null;
  }

  return (
    <Stack gap="2">
      <FieldLabel>{t('users.signIns.title')}</FieldLabel>
      {data.length === 0 ? (
        <Text color="fg.muted" fontSize="md">
          {t('users.signIns.none')}
        </Text>
      ) : (
        <Stack gap="2" role="list">
          {data.map((identity) => (
            <IdentityRow key={identity.identity_id} identity={identity} />
          ))}
        </Stack>
      )}
      <Text color="fg.muted" fontSize="md">
        {t('users.signIns.ownHelp')}
      </Text>
    </Stack>
  );
};

/** Administrator view of an account's linked sign-ins: unlink (ends the account's sessions) and link an ID by hand. */
export const ManagedSignIns = ({
  externalSignInEnabled,
  proxyAuthEnabled,
  userId,
}: {
  externalSignInEnabled: boolean;
  /** Only a proxy names accounts by an ID an administrator can type; single sign-on links by signing in. */
  proxyAuthEnabled: boolean;
  userId: string;
}) => {
  const { t } = useTranslation();
  const notify = useIdentityNotify();
  const queryClient = useQueryClient();
  const { data, isError, refetch } = useQuery(userIdentitiesQuery(userId));
  const retry = useCallback(() => void refetch(), [refetch]);
  const [subject, setSubject] = useState('');
  const [isLinking, setIsLinking] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [unlinkTarget, setUnlinkTarget] = useState<UserIdentityDTO | null>(null);

  const handleSubjectChange = useCallback((event: ChangeEvent<HTMLInputElement>) => {
    setSubject(event.target.value);
    setError(null);
  }, []);
  const closeUnlink = useCallback(() => setUnlinkTarget(null), []);
  // Own lists and the account's sessions change with it, so every identity list refetches.
  const refresh = useCallback(() => queryClient.invalidateQueries({ queryKey: IDENTITIES_QUERY_KEY }), [queryClient]);

  const link = useCallback(async () => {
    setIsLinking(true);
    setError(null);

    try {
      await linkUserIdentity(userId, trimSubject(subject));
      setSubject('');
      setError(null);
      await refresh();
    } catch (linkError) {
      // The server's text explains itself: 400 (system account, empty ID), 404, and 409 naming the account that holds the ID.
      setError(getApiErrorMessage(linkError, t('users.signIns.couldNotLink')));
    } finally {
      setIsLinking(false);
    }
  }, [refresh, subject, t, userId]);
  const handleLink = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();

      if (trimSubject(subject) !== '') {
        void link();
      }
    },
    [link, subject]
  );

  const confirmUnlink = useCallback(async () => {
    if (!unlinkTarget) {
      return;
    }

    try {
      await unlinkUserIdentity(userId, unlinkTarget.identity_id);
      setError(null);
      notify.success(t('users.signIns.unlinked'));
    } catch (unlinkError) {
      notify.error(
        t('users.signIns.couldNotUnlink'),
        getApiErrorMessage(unlinkError, t('users.backendRejectedRequest'))
      );
    }

    await refresh();
  }, [notify, refresh, t, unlinkTarget, userId]);

  if (isError) {
    return <LoadFailed onRetry={retry} />;
  }

  if (data === undefined || (!externalSignInEnabled && data.length === 0)) {
    return null;
  }

  return (
    <Stack gap="3">
      <FieldLabel>{t('users.signIns.title')}</FieldLabel>
      {data.length === 0 ? (
        <Text color="fg.muted" fontSize="md">
          {t('users.signIns.none')}
        </Text>
      ) : (
        <Stack gap="2" role="list">
          {data.map((identity) => (
            <IdentityRow key={identity.identity_id} identity={identity} onUnlink={setUnlinkTarget} />
          ))}
        </Stack>
      )}
      {proxyAuthEnabled ? (
        <chakra.form onSubmit={handleLink}>
          <Field error={error} helpText={t('users.signIns.linkHelp')} label={t('users.signIns.linkLabel')}>
            <HStack gap="2">
              <Input autoComplete="off" flex="1" value={subject} onChange={handleSubjectChange} />
              <Button disabled={trimSubject(subject) === ''} loading={isLinking} type="submit" variant="outline">
                {t('users.signIns.link')}
              </Button>
            </HStack>
          </Field>
        </chakra.form>
      ) : null}
      <ConfirmDialog
        body={t('users.signIns.unlinkBody', { name: unlinkTarget?.subject ?? '' })}
        confirmLabel={t('users.signIns.unlink')}
        isOpen={unlinkTarget !== null}
        title={t('users.signIns.unlinkTitle')}
        onClose={closeUnlink}
        onConfirm={confirmUnlink}
      />
    </Stack>
  );
};
