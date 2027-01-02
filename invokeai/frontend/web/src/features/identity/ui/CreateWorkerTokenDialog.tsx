import type { UserDTO } from '@features/identity/data/api';

import { createListCollection, Input, Portal, Stack, Text, Textarea, VisuallyHidden } from '@chakra-ui/react';
import { getUserLabel } from '@features/identity/core/schemas';
import { createWorkerToken } from '@features/identity/data/workerTokens';
import { canCopyText, copyText } from '@platform/browser/clipboard';
import { useZodForm } from '@platform/react/useZodForm';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, CloseButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { Field } from '@platform/ui/Field';
import { Select } from '@platform/ui/Select';
import { CheckIcon, CopyIcon } from 'lucide-react';
import {
  useCallback,
  useId,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type FocusEvent,
  type FormEvent,
  type Ref,
} from 'react';
import { useTranslation } from 'react-i18next';
import { z } from 'zod';

/** While creating, or while the token is on screen, a stray click or Escape must not throw it away. */
type Stage = 'form' | 'creating' | 'created';

export const CreateWorkerTokenDialog = ({
  accounts,
  finalFocusEl,
  isOpen,
  onClose,
  onCreated,
  onOpenUsers,
}: {
  accounts: readonly UserDTO[];
  finalFocusEl: () => HTMLElement | null;
  isOpen: boolean;
  onClose: () => void;
  onCreated: () => unknown;
  onOpenUsers: () => void;
}) => {
  const [stage, setStage] = useState<Stage>('form');
  const handleOpenChange = useCallback(
    (event: { open: boolean }) => {
      if (!event.open) {
        onClose();
      }
    },
    [onClose]
  );
  const resetStage = useCallback(() => setStage('form'), []);
  const nameRef = useRef<HTMLInputElement>(null);
  const focusName = useCallback(() => nameRef.current, []);

  return (
    <Dialog.Root
      closeOnEscape={stage === 'form'}
      closeOnInteractOutside={stage === 'form'}
      finalFocusEl={finalFocusEl}
      initialFocusEl={focusName}
      lazyMount
      open={isOpen}
      size="sm"
      unmountOnExit
      onExitComplete={resetStage}
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <CreateWorkerToken
              accounts={accounts}
              nameRef={nameRef}
              onClose={onClose}
              onCreated={onCreated}
              onOpenUsers={onOpenUsers}
              onStageChange={setStage}
            />
            <Dialog.CloseTrigger asChild>
              <CloseButton disabled={stage === 'creating'} />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};

/**
 * Holds the created token in component state only, gone when the dialog closes. Browser Back on the Launchpad leaves it
 * in the hidden page, on purpose: an accidental Back must not lose it.
 */
const CreateWorkerToken = ({
  accounts,
  nameRef,
  onClose,
  onCreated,
  onOpenUsers,
  onStageChange,
}: {
  accounts: readonly UserDTO[];
  nameRef: Ref<HTMLInputElement>;
  onClose: () => void;
  onCreated: () => unknown;
  onOpenUsers: () => void;
  onStageChange: (stage: Stage) => void;
}) => {
  const { t } = useTranslation();
  const [token, setToken] = useState<string | null>(null);
  const submitRef = useRef<HTMLButtonElement>(null);
  const warningId = useId();
  const triggerProps = useMemo(() => ({ 'aria-describedby': warningId }), [warningId]);
  const schema = useMemo(
    () =>
      z.object({
        name: z.string().trim().min(1, t('workerTokens.nameRequired')).max(100, t('workerTokens.nameTooLong')),
        userId: z.string().min(1, t('workerTokens.accountRequired')),
      }),
    [t]
  );
  const form = useZodForm(schema, INITIAL_VALUES);
  const collection = useMemo(
    () =>
      createListCollection({
        items: accounts.map((user) => ({ label: getUserLabel(user), value: user.user_id })),
      }),
    [accounts]
  );

  const placeholder = useMemo(() => ({ placeholder: t('workerTokens.chooseAccount') }), [t]);

  const handleNameChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('name', event.target.value),
    [form]
  );
  const handleAccountChange = useCallback(
    (event: { value: string[] }) => form.setValue('userId', event.value[0] ?? ''),
    [form]
  );
  const handleSubmit = useCallback(
    (event: FormEvent) => {
      event.preventDefault();

      if (form.isSubmitting) {
        return;
      }

      let failed = false;
      const submitted = form.handleSubmit(async ({ name, userId }) => {
        onStageChange('creating');
        try {
          const created = await createWorkerToken({ name, purpose: 'remote_invoke', user_id: userId });
          setToken(created.token);
          onStageChange('created');
          void onCreated();
        } catch (error) {
          failed = true;
          onStageChange('form');
          throw new Error(getApiErrorMessage(error, t('workerTokens.couldNotCreate')));
        }
      });
      // The busy button lost focus; it takes it back once it is enabled again.
      void submitted.then(() => {
        if (failed) {
          requestAnimationFrame(() => submitRef.current?.focus());
        }
      });
    },
    [form, onCreated, onStageChange, t]
  );
  const selected = useMemo(() => (form.values.userId ? [form.values.userId] : []), [form.values.userId]);

  if (token !== null) {
    return <CreatedToken token={token} onClose={onClose} />;
  }

  if (accounts.length === 0) {
    return (
      <>
        <Dialog.Header>
          <Dialog.Title>{t('workerTokens.create')}</Dialog.Title>
        </Dialog.Header>
        <Dialog.Body>
          <Text color="fg" fontSize="md">
            {t('workerTokens.noEligibleAccount')}
          </Text>
        </Dialog.Body>
        <Dialog.Footer>
          <Button variant="ghost" onClick={onClose}>
            {t('common.cancel')}
          </Button>
          <Button variant="solid" onClick={onOpenUsers}>
            {t('workerTokens.openUsers')}
          </Button>
        </Dialog.Footer>
      </>
    );
  }

  return (
    <form noValidate onSubmit={handleSubmit}>
      <Dialog.Header>
        <Dialog.Title>{t('workerTokens.create')}</Dialog.Title>
      </Dialog.Header>
      <Dialog.Body>
        <Stack gap="4">
          {form.formError ? (
            <Text color="fg.error" fontSize="md" role="alert">
              {form.formError}
            </Text>
          ) : null}
          <Field error={form.errors.name} helpText={t('workerTokens.nameHelp')} label={t('workerTokens.name')}>
            <Input
              ref={nameRef}
              autoComplete="off"
              maxLength={100}
              value={form.values.name}
              onChange={handleNameChange}
            />
          </Field>
          <Field error={form.errors.userId} label={t('workerTokens.account')}>
            <Select
              collection={collection}
              portalled={false}
              triggerProps={triggerProps}
              value={selected}
              valueTextProps={placeholder}
              onValueChange={handleAccountChange}
            />
          </Field>
          <Text color="fg.muted" fontSize="md" id={warningId}>
            {t('workerTokens.accountWarning')}
          </Text>
        </Stack>
      </Dialog.Body>
      <Dialog.Footer>
        <Button disabled={form.isSubmitting} variant="ghost" onClick={onClose}>
          {t('common.cancel')}
        </Button>
        <Button ref={submitRef} loading={form.isSubmitting} type="submit" variant="solid">
          {t('workerTokens.create')}
        </Button>
      </Dialog.Footer>
    </form>
  );
};

const INITIAL_VALUES = { name: '', userId: '' };

const selectAll = (event: FocusEvent<HTMLTextAreaElement>) => event.currentTarget.select();
/** The token view replaces the focused form, so focus has to be moved to it. */
const focusOnMount = (node: HTMLTextAreaElement | null) => node?.focus();

const CreatedToken = ({ onClose, token }: { onClose: () => void; token: string }) => {
  const { t } = useTranslation();
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'failed'>('idle');
  const shownOnceId = useId();
  const byHandId = useId();
  const copy = useCallback(() => {
    copyText(token).then(
      () => setCopyState('copied'),
      () => setCopyState('failed')
    );
  }, [token]);

  return (
    <>
      <Dialog.Header>
        <Dialog.Title>{t('workerTokens.createdTitle')}</Dialog.Title>
      </Dialog.Header>
      <Dialog.Body>
        <Stack align="start" gap="3">
          <Dialog.Description color="fg" fontSize="md">
            <span id={shownOnceId}>{t('workerTokens.shownOnce')}</span>
          </Dialog.Description>
          <Field label={t('workerTokens.token')} w="full">
            <Textarea
              ref={focusOnMount}
              aria-describedby={canCopyText() ? shownOnceId : `${shownOnceId} ${byHandId}`}
              fontFamily="mono"
              readOnly
              resize="none"
              rows={2}
              value={token}
              onFocus={selectAll}
            />
          </Field>
          {canCopyText() ? null : (
            <Text color="fg.muted" fontSize="md" id={byHandId}>
              {t('workerTokens.copyByHand')}
            </Text>
          )}
          <Button
            unavailableReason={canCopyText() ? undefined : t('workerTokens.copyNeedsSecureContext')}
            variant="outline"
            onClick={copy}
          >
            {copyState === 'copied' ? <CheckIcon /> : <CopyIcon />}
            {copyState === 'copied' ? t('workerTokens.copied') : t('workerTokens.copy')}
          </Button>
          {copyState === 'failed' ? (
            <Text color="fg.error" fontSize="md" role="alert">
              {t('workerTokens.copyFailed')}
            </Text>
          ) : null}
          <VisuallyHidden role="status">{copyState === 'copied' ? t('workerTokens.copied') : ''}</VisuallyHidden>
        </Stack>
      </Dialog.Body>
      <Dialog.Footer>
        <Button variant="solid" onClick={onClose}>
          {t('workerTokens.done')}
        </Button>
      </Dialog.Footer>
    </>
  );
};
