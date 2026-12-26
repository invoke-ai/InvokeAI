import type { ApiKeyAccess } from '@features/identity/data/apiKeyRequests';

import { Alert, Heading, HStack, Stack, Text, Textarea } from '@chakra-ui/react';
import { canCopyText, copyText } from '@platform/browser/clipboard';
import { Button } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { useCallback, useRef, useState, useSyncExternalStore } from 'react';
import { useTranslation } from 'react-i18next';

type CopyState = 'idle' | 'pending' | 'copied' | 'failed';

/** Mount once per issued credential. The dialog owner must discard its secret on dismissal or access loss. */
export const ApiKeySecretDisclosure = ({
  access,
  secret,
  onDismiss,
}: {
  access: Pick<ApiKeyAccess, 'owner' | 'signal'>;
  secret: string;
  onDismiss: () => void;
}) => {
  const { t } = useTranslation();
  const [copyState, setCopyState] = useState<CopyState>('idle');
  const [dismissed, setDismissed] = useState(false);
  const dismissedRef = useRef(false);
  const copying = useRef(false);
  const input = useRef<HTMLTextAreaElement>(null);
  const isAborted = useCallback(() => access.signal.aborted || access.owner.signal.aborted, [access]);
  const subscribe = useCallback(
    (listener: () => void) => {
      access.signal.addEventListener('abort', listener);
      access.owner.signal.addEventListener('abort', listener);
      return () => {
        access.signal.removeEventListener('abort', listener);
        access.owner.signal.removeEventListener('abort', listener);
      };
    },
    [access]
  );
  const aborted = useSyncExternalStore(subscribe, isAborted);
  const isVisible = useCallback(
    () => !isAborted() && !dismissedRef.current && input.current?.isConnected === true,
    [isAborted]
  );
  const focusHeading = useCallback((heading: HTMLHeadingElement | null) => heading?.focus(), []);
  const copy = useCallback(async () => {
    if (!isVisible() || copying.current || !canCopyText()) {
      return;
    }
    copying.current = true;
    setCopyState('pending');
    try {
      await copyText(secret);
      if (isVisible()) {
        setCopyState('copied');
      }
    } catch {
      if (isVisible()) {
        setCopyState('failed');
      }
    } finally {
      copying.current = false;
    }
  }, [isVisible, secret]);
  const dismiss = useCallback(() => {
    if (dismissedRef.current) {
      return;
    }
    dismissedRef.current = true;
    setDismissed(true);
    onDismiss();
  }, [onDismiss]);

  if (aborted || dismissed) {
    return null;
  }

  const canCopy = canCopyText();
  return (
    <Stack borderColor="border.subtle" borderWidth="1px" gap="3" p="3" rounded="md">
      <Heading ref={focusHeading} fontSize="lg" tabIndex={-1}>
        {t('users.apiKeys.secretTitle')}
      </Heading>
      <Alert.Root status="warning">
        <Alert.Indicator />
        <Alert.Title fontSize="md">{t('users.apiKeys.secretWarning')}</Alert.Title>
      </Alert.Root>
      <Field label={t('users.apiKeys.secretLabel')}>
        <Textarea
          ref={input}
          autoCapitalize="off"
          autoComplete="off"
          fontFamily="mono"
          readOnly
          resize="vertical"
          spellCheck={false}
          value={secret}
        />
      </Field>
      <Text color="fg.muted" fontSize="md">
        {t('users.apiKeys.secretManualCopy')}
      </Text>
      <HStack wrap="wrap">
        <Button
          disabled={copyState === 'pending'}
          type="button"
          unavailableReason={canCopy ? undefined : t('common.copyUnavailable')}
          variant="outline"
          onClick={copy}
        >
          {t('users.apiKeys.secretCopy')}
        </Button>
        <Button type="button" onClick={dismiss}>
          {t('users.apiKeys.secretDismiss')}
        </Button>
      </HStack>
      <Text aria-live="polite" color={copyState === 'failed' ? 'fg.error' : 'fg.muted'} fontSize="md" role="status">
        {copyState === 'copied'
          ? t('users.apiKeys.secretCopied')
          : copyState === 'failed'
            ? t('users.apiKeys.secretCopyFailed')
            : ''}
      </Text>
    </Stack>
  );
};
