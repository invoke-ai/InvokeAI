import { Alert, chakra, Flex, Icon, Input, Link, Stack, Text } from '@chakra-ui/react';
import {
  createSetupSchema,
  PASSWORD_RULES_HINT,
  type SetupFormValues,
  usableUsername,
} from '@features/identity/core/schemas';
import {
  completeAdminSetup,
  getAuthSession,
  isLoginAttemptSupersededError,
  useAuthSession,
} from '@features/identity/session';
import { useZodForm } from '@platform/react/useZodForm';
import { DOCS_URL } from '@platform/runtime/appMetadata';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, Field } from '@platform/ui';
import { Navigate, useNavigate } from '@tanstack/react-router';
import { ExternalLinkIcon, LockKeyholeIcon } from 'lucide-react';
import { useCallback, useId, useMemo, type ChangeEvent, type FormEvent, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { AuthFormAlert, AuthScreen } from './AuthScreen';
import { PasswordInput, PasswordStrengthMeter } from './PasswordInput';

const INITIAL_VALUES: SetupFormValues = { confirmPassword: '', email: '', password: '', username: '' };
const EARLIER_WORK_GUIDE_URL = `${DOCS_URL}configuration/multi-user-mode/admin-guide/#earlier-work-from-single-user-mode`;
const SIGN_IN_FAQ_URL = `${DOCS_URL}configuration/multi-user-mode/sign-in-faq/`;

export const SetupScreen = () => {
  const { t } = useTranslation();
  const session = useAuthSession();
  const schema = useMemo(() => createSetupSchema(session.strictPasswordChecking), [session.strictPasswordChecking]);
  const identity = session.setupIdentity;
  // The email names the proxy's account: the administrator is that person, so it is not editable.
  const emailLocked = identity?.by_email === true;
  const form = useZodForm(
    schema,
    identity === null
      ? INITIAL_VALUES
      : {
          ...INITIAL_VALUES,
          username: usableUsername(identity.name),
          email: identity.email ?? (identity.by_email ? identity.subject : ''),
        }
  );
  const earlierWorkDescriptionId = useId();
  const navigate = useNavigate();

  const submit = useCallback(
    () =>
      form.handleSubmit(async (values) => {
        try {
          await completeAdminSetup({ email: values.email || null, username: values.username || null }, values.password);
        } catch (error) {
          if (isLoginAttemptSupersededError(error)) {
            return;
          }

          throw new Error(getApiErrorMessage(error, t('auth.couldNotCreateAdmin')));
        }
        const { user } = getAuthSession();
        if (user !== null) {
          // Setup leaves the work with `system` while one of its jobs runs: the notice points to the Users page.
          void import('./singleUserWorkNotice')
            .then(({ announceSingleUserWork }) =>
              announceSingleUserWork(t, user.user_id, () => void navigate({ to: '/users' }))
            )
            .catch(() => undefined);
        }
      }),
    [form, navigate, t]
  );
  const handleSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      void submit();
    },
    [submit]
  );
  const handleUsernameChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('username', event.target.value),
    [form]
  );
  const handleEmailChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('email', event.target.value),
    [form]
  );
  const handlePasswordChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('password', event.target.value),
    [form]
  );
  const handleConfirmPasswordChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('confirmPassword', event.target.value),
    [form]
  );

  // Leave once signed in, whether by this form or by following another tab that completed setup.
  if (session.multiuserEnabled && session.user !== null) {
    return <Navigate replace to="/" />;
  }

  return (
    <AuthScreen footer={t('auth.setupFooter')} subtitle={t('auth.setupSubtitle')} title={t('auth.setupTitle')}>
      <chakra.form display="flex" flexDirection="column" gap="4" onSubmit={handleSubmit}>
        {form.formError ? <AuthFormAlert message={form.formError} tone="error" /> : null}
        <LocalAccountNote />
        <Field error={form.errors.username} label={t('users.username')}>
          <Input
            aria-invalid={form.errors.username ? true : undefined}
            autoComplete="username"
            autoFocus
            placeholder={t('auth.administrator')}
            size="lg"
            value={form.values.username}
            onChange={handleUsernameChange}
          />
        </Field>
        <Field
          disabled={emailLocked}
          error={form.errors.email}
          helpText={emailLocked ? t('auth.external.setupEmailLocked') : t('auth.setupEmailHelp')}
          label={emailLocked ? t('users.email') : t('users.emailOptional')}
        >
          <Input
            aria-invalid={form.errors.email ? true : undefined}
            autoComplete="email"
            placeholder="admin@example.com"
            size="lg"
            value={form.values.email}
            onChange={handleEmailChange}
          />
        </Field>
        <Field
          error={form.errors.password}
          helpText={session.strictPasswordChecking ? PASSWORD_RULES_HINT : undefined}
          label={t('auth.password')}
        >
          <Stack gap="1.5">
            <PasswordInput
              aria-invalid={form.errors.password ? true : undefined}
              autoComplete="new-password"
              size="lg"
              value={form.values.password}
              onChange={handlePasswordChange}
            />
            <PasswordStrengthMeter password={form.values.password} />
          </Stack>
        </Field>
        <Field error={form.errors.confirmPassword} label={t('auth.confirmPassword')}>
          <PasswordInput
            aria-invalid={form.errors.confirmPassword ? true : undefined}
            autoComplete="new-password"
            size="lg"
            value={form.values.confirmPassword}
            onChange={handleConfirmPasswordChange}
          />
        </Field>
        {identity !== null ? (
          <AuthFormAlert
            message={
              emailLocked
                ? t('auth.external.setupByEmail')
                : t('auth.external.setupLinked', { identity: identity.subject })
            }
            tone="info"
          />
        ) : null}
        {/* Above the submit, which it describes, so keyboard and screen-reader users hear it on reaching the button. */}
        {session.hasSingleUserWork ? <EarlierWorkNotice descriptionId={earlierWorkDescriptionId} /> : null}
        <Button
          aria-describedby={session.hasSingleUserWork ? earlierWorkDescriptionId : undefined}
          loading={form.isSubmitting}
          size="lg"
          type="submit"
          variant="solid"
        >
          {t('auth.createAdminAccount')}
        </Button>
      </chakra.form>
    </AuthScreen>
  );
};

const EarlierWorkNotice = ({ descriptionId }: { descriptionId: string }) => {
  const { t } = useTranslation();

  return (
    <Alert.Root borderRadius="md" role="note" status="info" variant="surface">
      <Alert.Indicator />
      <Alert.Content gap="1.5">
        <Alert.Title fontSize="md" fontWeight="600">
          {t('auth.setupEarlierWorkTitle')}
        </Alert.Title>
        <Alert.Description fontSize="md" id={descriptionId}>
          {t('auth.setupEarlierWorkDescription')}
        </Alert.Description>
        <GuideLink href={EARLIER_WORK_GUIDE_URL}>{t('auth.setupEarlierWorkGuide')}</GuideLink>
      </Alert.Content>
    </Alert.Root>
  );
};

const LocalAccountNote = () => {
  const { t } = useTranslation();

  return (
    <Flex align="flex-start" color="fg.muted" gap="2">
      <Icon as={LockKeyholeIcon} aria-hidden boxSize="4" flexShrink={0} mt="0.5" />
      <Text fontSize="md">
        {t('auth.setupLocalAccount')} <GuideLink href={SIGN_IN_FAQ_URL}>{t('auth.setupLocalAccountGuide')}</GuideLink>
      </Text>
    </Flex>
  );
};

// Inline, so a wrapped label keeps the icon after its last word.
const GuideLink = ({ children, href }: { children: ReactNode; href: string }) => (
  <Link
    alignSelf="flex-start"
    display="inline"
    fontSize="md"
    fontWeight="600"
    href={href}
    rel="noreferrer"
    target="_blank"
    variant="underline"
  >
    {children}
    <Icon as={ExternalLinkIcon} boxSize="3" ms="1" verticalAlign="-1px" />
  </Link>
);
