import { HStack, Input, Portal, Stack, Switch, Text } from '@chakra-ui/react';
import {
  createUserFormSchema,
  getUserLabel,
  PASSWORD_RULES_HINT,
  type UserFormValues,
} from '@features/identity/core/schemas';
import { createUser, generatePassword, type UserDTO, type UserUpdateRequest } from '@features/identity/data/api';
import { updateManagedUser, useAuthSession } from '@features/identity/session';
import { AuthFormAlert } from '@features/identity/ui/AuthScreen';
import { ManagedSignIns } from '@features/identity/ui/LinkedSignIns';
import { PasswordInput, PasswordStrengthMeter } from '@features/identity/ui/PasswordInput';
import { useIdentityNotify } from '@features/identity/ui/useIdentityNotify';
import { useZodForm } from '@platform/react/useZodForm';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, CloseButton, Field } from '@platform/ui';
import { Dialog } from '@platform/ui/Dialog';
import { WandSparklesIcon } from 'lucide-react';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

export type UserFormTarget = { mode: 'create' } | { mode: 'edit'; user: UserDTO };

const getTargetKey = (target: UserFormTarget): string => (target.mode === 'edit' ? target.user.user_id : 'create');

const SWITCH_CHECKED_STYLES = { bg: 'accent.solid' };

/** Keep the dialog root mounted; key its form by target to reset state on each opening. */
export const UserFormDialog = ({
  onClose,
  onSaved,
  target,
}: {
  onClose: () => void;
  onSaved: () => void;
  target: UserFormTarget | null;
}) => {
  const { t } = useTranslation();
  const handleOpenChange = useCallback(
    (event: { open: boolean }) => {
      if (!event.open) {
        onClose();
      }
    },
    [onClose]
  );

  return (
    <Dialog.Root
      lazyMount
      open={target !== null}
      scrollBehavior="inside"
      size="sm"
      unmountOnExit
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            {target ? (
              <>
                <Dialog.Header borderBottomWidth="1px" borderColor="border.subtle">
                  <Stack gap="0.5">
                    <Dialog.Title>{target.mode === 'create' ? t('users.addUser') : t('users.editUser')}</Dialog.Title>
                    {target.mode === 'edit' ? (
                      <Dialog.Description>{getUserLabel(target.user)}</Dialog.Description>
                    ) : null}
                  </Stack>
                </Dialog.Header>
                <UserForm key={getTargetKey(target)} target={target} onClose={onClose} onSaved={onSaved} />
              </>
            ) : null}
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};

const UserForm = ({
  onClose,
  onSaved,
  target,
}: {
  onClose: () => void;
  onSaved: () => void;
  target: UserFormTarget;
}) => {
  const { t } = useTranslation();
  const session = useAuthSession();
  const notify = useIdentityNotify();
  const [isGenerating, setIsGenerating] = useState(false);
  const isCreate = target.mode === 'create';
  const editedUser = target.mode === 'edit' ? target.user : null;
  const isSelf = editedUser !== null && editedUser.user_id === session.user?.user_id;
  const externalSignInEnabled = session.proxyAuthEnabled || session.oidc !== null;
  // Only the proxy can sign in an account without a password: an OIDC identity is linked with the account's password,
  // and administrators cannot type one in.
  const passwordOptional = session.proxyAuthEnabled;

  const schema = useMemo(
    () => createUserFormSchema(session.strictPasswordChecking, isCreate, passwordOptional),
    [passwordOptional, isCreate, session.strictPasswordChecking]
  );
  const initialValues: UserFormValues = useMemo(
    () => ({
      email: editedUser?.email ?? '',
      isAdmin: editedUser?.is_admin ?? false,
      password: '',
      username: editedUser?.username ?? '',
    }),
    [editedUser]
  );
  const form = useZodForm(schema, initialValues);

  const fillGeneratedPassword = useCallback(async () => {
    setIsGenerating(true);

    try {
      form.setValue('password', await generatePassword());
      notify.info(t('users.passwordGenerated'), t('users.passwordGeneratedDescription'));
    } catch (error) {
      notify.error(t('users.couldNotGeneratePassword'), getApiErrorMessage(error, t('users.backendRejectedRequest')));
    } finally {
      setIsGenerating(false);
    }
  }, [form, notify, t]);

  const submit = useCallback(
    () =>
      form.handleSubmit(async (values) => {
        try {
          if (isCreate) {
            await createUser({
              email: values.email || null,
              is_admin: values.isAdmin,
              password: values.password === '' ? undefined : values.password,
              username: values.username || null,
            });
          } else if (editedUser) {
            const changes: UserUpdateRequest = {};

            if (values.username !== (editedUser.username ?? '')) {
              changes.username = values.username || null;
            }

            if (values.email !== (editedUser.email ?? '')) {
              changes.email = values.email || null;
            }

            if (values.password !== '') {
              changes.password = values.password;
            }

            if (values.isAdmin !== editedUser.is_admin) {
              changes.is_admin = values.isAdmin;
            }

            if (Object.keys(changes).length === 0) {
              onClose();
              return;
            }

            await updateManagedUser(editedUser.user_id, changes);
          }
        } catch (error) {
          throw new Error(getApiErrorMessage(error, isCreate ? t('users.couldNotCreate') : t('users.couldNotUpdate')));
        }

        notify.success(isCreate ? t('users.created') : t('users.updated'));
        onSaved();
        onClose();
      }),
    [editedUser, form, isCreate, notify, onClose, onSaved, t]
  );

  const handleUsernameChange = useCallback(
    (event: { target: { value: string } }) => form.setValue('username', event.target.value),
    [form]
  );
  const handleEmailChange = useCallback(
    (event: { target: { value: string } }) => form.setValue('email', event.target.value),
    [form]
  );
  const handlePasswordChange = useCallback(
    (event: { target: { value: string } }) => form.setValue('password', event.target.value),
    [form]
  );
  const handleGeneratedPasswordClick = useCallback(() => void fillGeneratedPassword(), [fillGeneratedPassword]);
  const handleAdminCheckedChange = useCallback(
    (event: { checked: boolean }) => form.setValue('isAdmin', event.checked),
    [form]
  );
  const handleSubmitClick = useCallback(() => void submit(), [submit]);

  return (
    <>
      <Dialog.Body>
        <Stack gap="4">
          {form.formError ? <AuthFormAlert message={form.formError} tone="error" /> : null}
          <Field error={form.errors.username} label={t('users.username')}>
            <Input
              aria-invalid={form.errors.username ? true : undefined}
              autoComplete="off"
              autoFocus
              value={form.values.username}
              onChange={handleUsernameChange}
            />
          </Field>
          <Field
            error={form.errors.email}
            helpText={isCreate ? undefined : t('users.emailChangeHelp')}
            label={t('users.emailOptional')}
          >
            <Input
              aria-invalid={form.errors.email ? true : undefined}
              autoComplete="off"
              placeholder="user@example.com"
              value={form.values.email}
              onChange={handleEmailChange}
            />
          </Field>
          <Field
            error={form.errors.password}
            helpText={
              isCreate
                ? passwordOptional
                  ? t('users.passwordOptionalHelp')
                  : session.strictPasswordChecking
                    ? PASSWORD_RULES_HINT
                    : undefined
                : editedUser?.has_password === false
                  ? t('users.leaveBlankNoPassword')
                  : t('users.leaveBlankPassword')
            }
            label={isCreate ? t('users.password') : t('users.newPassword')}
          >
            <Stack gap="1.5">
              <HStack gap="2">
                <PasswordInput
                  aria-invalid={form.errors.password ? true : undefined}
                  autoComplete="new-password"
                  flex="1"
                  value={form.values.password}
                  onChange={handlePasswordChange}
                />
                <Button loading={isGenerating} variant="outline" onClick={handleGeneratedPasswordClick}>
                  <WandSparklesIcon />
                  {t('users.generate')}
                </Button>
              </HStack>
              <PasswordStrengthMeter password={form.values.password} />
            </Stack>
          </Field>
          <Switch.Root
            alignItems="center"
            checked={form.values.isAdmin}
            disabled={isSelf}
            display="flex"
            justifyContent="space-between"
            w="full"
            onCheckedChange={handleAdminCheckedChange}
          >
            <Stack gap="0.5">
              <Switch.Label color="fg" fontSize="lg" fontWeight="500" m="0">
                {t('users.administrator')}
              </Switch.Label>
              <Text color="fg.muted" fontSize="md">
                {isSelf ? t('users.cannotChangeSelfRole') : t('users.administratorHelp')}
              </Text>
            </Stack>
            <Switch.HiddenInput />
            <Switch.Control _checked={SWITCH_CHECKED_STYLES}>
              <Switch.Thumb />
            </Switch.Control>
          </Switch.Root>
          {editedUser ? (
            <ManagedSignIns
              externalSignInEnabled={externalSignInEnabled}
              proxyAuthEnabled={session.proxyAuthEnabled}
              userId={editedUser.user_id}
            />
          ) : null}
        </Stack>
      </Dialog.Body>
      <Dialog.Footer>
        <Button variant="ghost" onClick={onClose}>
          {t('common.cancel')}
        </Button>
        <Button loading={form.isSubmitting} variant="solid" onClick={handleSubmitClick}>
          {isCreate ? t('users.createUser') : t('users.saveChanges')}
        </Button>
      </Dialog.Footer>
    </>
  );
};
