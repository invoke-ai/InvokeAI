import type { AccountScope } from '@platform/state/accountLifecycle';

import { Center, Portal, Spinner, Text } from '@chakra-ui/react';
import { canAccessPersonalApiKeys } from '@features/identity/capabilities';
import { getAuthSession, subscribeAuthSession } from '@features/identity/session';
import { createDeferredModule } from '@platform/react/deferredModule';
import { useMountEffect } from '@platform/react/useMountEffect';
import { isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { Button, CloseButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

const LoadingPanel = () => {
  const { t } = useTranslation();
  return (
    <Center gap="2" minH="16" role="status">
      <Spinner size="md" />
      <Text color="fg.muted">{t('users.apiKeys.personalLoading')}</Text>
    </Center>
  );
};
const PANEL_FALLBACK = <LoadingPanel />;

export const PersonalApiKeysDialog = ({
  owner,
  finalFocusEl,
  onDismiss,
}: {
  owner: AccountScope;
  finalFocusEl: () => HTMLElement | null;
  onDismiss: () => void;
}) => {
  const { t } = useTranslation();
  // Defer factory initialization until the dialog mounts, after shared chunks have initialized.
  const [panel] = useState(() => createDeferredModule(() => import('./PersonalApiKeysPanel')));
  const [open, setOpen] = useState(true);
  const [controller] = useState(() => new AbortController());
  const close = useCallback(() => {
    controller.abort();
    setOpen(false);
  }, [controller]);
  // The dialog owns access even while its deferred panel is still loading.
  useMountEffect(() => {
    const reconcile = () => {
      const session = getAuthSession();
      if (
        !isAccountScopeCurrent(owner) ||
        !canAccessPersonalApiKeys(session) ||
        session.accountEpoch !== owner.epoch ||
        session.user?.user_id !== owner.accountId
      ) {
        close();
      }
    };
    const unsubscribe = subscribeAuthSession(reconcile);
    owner.signal.addEventListener('abort', close);
    reconcile();
    return () => {
      unsubscribe();
      owner.signal.removeEventListener('abort', close);
    };
  });
  const handleOpenChange = useCallback(
    ({ open }: Dialog.OpenChangeDetails) => {
      if (!open) {
        close();
      }
    },
    [close]
  );
  const renderPanel = useCallback(
    (module: Awaited<ReturnType<typeof panel.load>>) => (
      <module.PersonalApiKeysPanel dialogSignal={controller.signal} owner={owner} />
    ),
    [controller, owner]
  );
  const renderError = useCallback(
    () => (
      <Text color="fg.error" role="alert">
        {t('users.apiKeys.personalLoadFailed')}
      </Text>
    ),
    [t]
  );

  return (
    <Dialog.Root
      finalFocusEl={finalFocusEl}
      open={open}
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
              <Dialog.Title>{t('users.apiKeys.personalTitle')}</Dialog.Title>
              <Dialog.Description>{t('users.apiKeys.personalHelp')}</Dialog.Description>
            </Dialog.Header>
            <Dialog.Body>
              {open ? (
                <panel.Deferred fallback={PANEL_FALLBACK} render={renderPanel} renderError={renderError} />
              ) : null}
            </Dialog.Body>
            <Dialog.Footer>
              <Button variant="ghost" onClick={close}>
                {t('common.close')}
              </Button>
            </Dialog.Footer>
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
