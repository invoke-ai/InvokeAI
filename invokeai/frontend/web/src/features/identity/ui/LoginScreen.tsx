import type { ExternalIdentityInfo, ExternalRefusal } from '@features/identity/core/externalSignIn';
import type { TFunction } from 'i18next';

import { chakra, Checkbox, HStack, Input, Separator, Stack, Text } from '@chakra-ui/react';
import { linkSchema, loginSchema } from '@features/identity/core/schemas';
import {
  beginOidcSignIn,
  continueWithExternalSignIn,
  getAuthSession,
  isLoginAttemptSupersededError,
  linkExternalAccount,
  loginWithCredentials,
  useAuthSession,
} from '@features/identity/session';
import { useZodForm } from '@platform/react/useZodForm';
import { getApiErrorCode, getApiErrorMessage } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { Navigate, useNavigate, useSearch } from '@tanstack/react-router';
import { useCallback, useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import { flushSync } from 'react-dom';
import { useTranslation } from 'react-i18next';

import { AuthFormAlert, AuthScreen } from './AuthScreen';
import { PasswordInput } from './PasswordInput';

/**
 * Name, login name where it says something else, email and the ID the administrator links by; the ID is dropped only
 * where it is the email.
 */
const describeIdentity = (t: TFunction, identity: ExternalIdentityInfo): string =>
  [
    identity.name,
    identity.loginName === undefined || identity.loginName === identity.name
      ? null
      : t('auth.external.identityLoginName', { name: identity.loginName }),
    identity.email,
    identity.subject === identity.email ? null : t('auth.external.identityId', { id: identity.subject }),
  ]
    .filter((part) => part !== null && part !== '')
    .join(' · ');

/** What an external sign-in or link request was refused for, in words for the person it concerns. */
const describeExternalCode = (
  t: TFunction,
  code: string | null,
  fallback: string,
  { canLink = false, fromOidc = false }: { canLink?: boolean; fromOidc?: boolean } = {}
): string => {
  switch (code) {
    case 'not_linked':
      return t('auth.external.notLinked');
    case 'no_account':
      return t('auth.external.noAccount');
    case 'email_missing':
      return t('auth.external.emailMissing');
    case 'no_identifier':
      return fromOidc ? t('auth.external.noIdentifierOidc') : t('auth.external.noIdentifier');
    case 'email_unverified':
      return t('auth.external.emailUnverified');
    case 'email_conflict':
      return canLink ? t('auth.external.emailConflictLinkable') : t('auth.external.emailConflict');
    case 'username_conflict':
      return t('auth.external.usernameConflict');
    case 'inactive':
      return t('auth.external.inactive');
    case 'identity_mismatch':
      return t('auth.external.identityMismatch');
    case 'unavailable':
      return fromOidc ? t('auth.oidc.errors.unavailable') : t('auth.external.unavailable');
    case 'cross_site':
      return t('auth.external.crossSite');
    case 'no_identity':
      // After the single sign-on callback the ticket is gone: it lives minutes and works once.
      return fromOidc ? t('auth.oidc.ticketExpired') : t('auth.external.noIdentity');
    case 'exchange_failed':
      return t('auth.oidc.exchangeFailed');
    case 'denied':
      return t('auth.oidc.errors.denied');
    case 'expired':
      return t('auth.oidc.errors.expired');
    case 'state_mismatch':
      return t('auth.oidc.errors.state_mismatch');
    case 'token_exchange_failed':
      return t('auth.oidc.errors.token_exchange_failed');
    case 'invalid_id_token':
      return t('auth.oidc.errors.invalid_id_token');
    case 'invalid_credentials':
      return t('auth.external.invalidCredentials');
    case 'already_linked':
      return t('auth.external.alreadyLinked');
    case 'not_linkable':
      return t('auth.external.notLinkable');
    default:
      return fallback;
  }
};

const explainExternalError = (t: TFunction, error: unknown, fallback: string, fromOidc = false): string =>
  describeExternalCode(t, getApiErrorCode(error), getApiErrorMessage(error, fallback), { fromOidc });

/**
 * Sign-in screen, shown only when the backend runs in multi-user mode. After an expired session, signing back in as the
 * same account returns to where it was; any other account starts at Home.
 */
export const LoginScreen = () => {
  const { t } = useTranslation();
  const session = useAuthSession();
  const returnTo = useSearch({ select: (search: { returnTo?: string }) => search.returnTo, strict: false });
  // Captured as the screen opens: a successful sign-in clears the session's record of who expired.
  const [returnFor] = useState(() => (returnTo === undefined ? null : session.expiredUserId));
  const retryButton = (variant: 'outline' | 'solid') =>
    session.externalRefusal?.viaOidc === true ? (
      <SsoButton expiredUserId={returnFor} label={t('auth.external.retry')} returnTo={returnTo} variant={variant} />
    ) : (
      <ContinueButton label={t('auth.external.retry')} variant={variant} />
    );
  const form = useZodForm(loginSchema, { identifier: '', password: '', rememberMe: false });
  const navigate = useNavigate();

  const submit = useCallback(
    () =>
      form.handleSubmit(async (values) => {
        try {
          await loginWithCredentials(values.identifier, values.password, values.rememberMe);
        } catch (error) {
          // A newer identity transition supersedes this submit; stale completion must neither navigate nor report an
          // error.
          if (isLoginAttemptSupersededError(error)) {
            return;
          }

          throw new Error(explainExternalError(t, error, getApiErrorMessage(error, t('auth.signInFailed'))));
        }
        const { user } = getAuthSession();
        if (user?.is_admin === true) {
          // Loaded on demand: the sign-in screen is in the initial bundle, and only an administrator gets the notice.
          void import('./singleUserWorkNotice')
            .then(({ announceSingleUserWork }) =>
              announceSingleUserWork(t, user.user_id, () => void navigate({ to: '/users' }))
            )
            .catch(() => undefined); // Only a hint; the Users page shows the same state.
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

  const handleIdentifierChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('identifier', event.target.value),
    [form]
  );

  const handlePasswordChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('password', event.target.value),
    [form]
  );

  const handleRememberMeChange = useCallback(
    (event: Checkbox.CheckedChangeDetails) => form.setValue('rememberMe', event.checked === true),
    [form]
  );

  // Leave once signed in, whether by this form or by following a sign-in in another tab.
  if (session.multiuserEnabled && session.user !== null) {
    if (session.postSignInPath !== null) {
      return <Navigate href={session.postSignInPath} replace to="." />;
    }

    return returnTo !== undefined && returnFor !== null && session.user.user_id === returnFor ? (
      <Navigate href={returnTo} replace to="." />
    ) : (
      <Navigate replace to="/" />
    );
  }

  if (session.signingOut) {
    return (
      <AuthScreen subtitle={t('auth.signingOut')} title={t('auth.welcomeTitle')}>
        <Text aria-live="polite" color="fg.muted" fontSize="md" role="status" textAlign="center">
          {t('auth.signingOut')}
        </Text>
      </AuthScreen>
    );
  }

  const refusal = session.externalRefusal;
  const externalSignInOffered = session.proxyAuthEnabled || session.oidc !== null;

  // The proxy named an account that cannot sign in and cannot be linked: no password form can change that.
  if (refusal !== null && refusal.identity !== null && !refusal.canLink) {
    return (
      <AuthScreen subtitle={t('auth.signInSubtitle')} title={t('auth.welcomeTitle')}>
        <ExternalRefusalNotice refusal={refusal} />
        {retryButton('solid')}
      </AuthScreen>
    );
  }

  if (refusal !== null && refusal.identity !== null) {
    return (
      <AuthScreen subtitle={t('auth.signInSubtitle')} title={t('auth.welcomeTitle')}>
        <ExternalRefusalNotice refusal={refusal} />
        <ExternalLinkForm code={refusal.code} fromOidc={refusal.viaOidc === true} />
        {retryButton('outline')}
      </AuthScreen>
    );
  }

  return (
    <AuthScreen
      footer={t('auth.forgotPasswordHint')}
      subtitle={t('auth.signInSubtitle')}
      title={t('auth.welcomeTitle')}
    >
      {refusal !== null ? (
        <AuthFormAlert
          message={describeExternalCode(t, refusal.code, '', { fromOidc: refusal.viaOidc === true })}
          tone="error"
        />
      ) : null}
      {externalSignInOffered ? (
        <Stack gap="3">
          {session.proxyAuthEnabled && session.externalSignInPaused ? (
            <Text color="fg.muted" fontSize="md">
              {t('auth.external.signedOut')}
            </Text>
          ) : null}
          {session.proxyAuthEnabled ? <ContinueButton label={t('auth.external.continue')} /> : null}
          {session.oidc !== null ? (
            <SsoButton
              expiredUserId={returnFor}
              label={
                session.oidc.displayName === null
                  ? t('auth.oidc.continueGeneric')
                  : t('auth.oidc.continueWith', { name: session.oidc.displayName })
              }
              returnTo={returnTo}
              variant="solid"
            />
          ) : null}
          <HStack gap="3">
            <Separator flex="1" />
            <Text color="fg.muted" fontSize="md">
              {t('auth.external.orPassword')}
            </Text>
            <Separator flex="1" />
          </HStack>
        </Stack>
      ) : null}
      <chakra.form display="flex" flexDirection="column" gap="4" onSubmit={handleSubmit}>
        {session.sessionExpired ? <AuthFormAlert message={t('auth.sessionExpired')} tone="warning" /> : null}
        {form.formError ? <AuthFormAlert message={form.formError} tone="error" /> : null}
        <Field error={form.errors.identifier} label={t('auth.usernameOrEmail')}>
          <Input
            aria-invalid={form.errors.identifier ? true : undefined}
            autoComplete="username"
            autoFocus
            size="lg"
            value={form.values.identifier}
            onChange={handleIdentifierChange}
          />
        </Field>
        <Field error={form.errors.password} label={t('auth.password')}>
          <PasswordInput
            aria-invalid={form.errors.password ? true : undefined}
            autoComplete="current-password"
            placeholder={t('auth.yourPassword')}
            size="lg"
            value={form.values.password}
            onChange={handlePasswordChange}
          />
        </Field>
        <Checkbox.Root checked={form.values.rememberMe} onCheckedChange={handleRememberMeChange}>
          <Checkbox.HiddenInput />
          <Checkbox.Control />
          <Checkbox.Label color="fg.muted" fontWeight="400">
            {t('auth.keepSignedIn')}
          </Checkbox.Label>
        </Checkbox.Root>
        <Button
          loading={form.isSubmitting}
          size="lg"
          type="submit"
          variant={externalSignInOffered ? 'outline' : 'solid'}
        >
          {t('auth.signIn')}
        </Button>
      </chakra.form>
    </AuthScreen>
  );
};

/** Focused when it appears: this branch has no form whose first field would take focus. */
const ExternalRefusalNotice = ({ refusal }: { refusal: ExternalRefusal }) => {
  const { t } = useTranslation();

  return (
    <Stack gap="3">
      <AuthFormAlert
        focusOnMount={refusal.canLink === false}
        message={describeExternalCode(t, refusal.code, '', {
          canLink: refusal.canLink,
          fromOidc: refusal.viaOidc === true,
        })}
        tone="error"
      />
      {refusal.identity !== null ? (
        <Text color="fg.muted" fontSize="md">
          {t('auth.external.identity', { identity: describeIdentity(t, refusal.identity) })}
        </Text>
      ) : null}
    </Stack>
  );
};

/**
 * Leaves for the single sign-on provider. Where the person was is saved first, since the page is gone until the
 * callback brings them back.
 */
const SsoButton = ({
  expiredUserId,
  label,
  returnTo,
  variant,
}: {
  expiredUserId: string | null;
  label: string;
  returnTo: string | undefined;
  variant: 'outline' | 'solid';
}) => {
  const handleClick = useCallback(
    () => beginOidcSignIn({ expiredUserId, returnTo: expiredUserId === null ? undefined : returnTo }),
    [expiredUserId, returnTo]
  );

  return (
    <Button size="lg" variant={variant} onClick={handleClick}>
      {label}
    </Button>
  );
};

/**
 * Runs the exchange again, e.g. after signing out or after the administrator fixed the account. Failures are kept in
 * the session and shown by the screen, so this control stays mounted, busy while the exchange runs.
 */
const ContinueButton = ({ label, variant = 'solid' }: { label: string; variant?: 'outline' | 'solid' }) => {
  const [isBusy, setIsBusy] = useState(false);
  const buttonRef = useRef<HTMLButtonElement>(null);

  const handleClick = useCallback(() => {
    setIsBusy(true);
    const settle = (): void => {
      // A busy button is disabled and a disabled button loses focus: take it back, unless focus went elsewhere.
      const focusLost = document.activeElement === null || document.activeElement === document.body;

      flushSync(() => setIsBusy(false));

      if (focusLost) {
        buttonRef.current?.focus();
      }
    };

    continueWithExternalSignIn().then(settle, settle);
  }, []);

  return (
    <Button ref={buttonRef} loading={isBusy} size="lg" variant={variant} onClick={handleClick}>
      {label}
    </Button>
  );
};

/** With the proxy's identity present a password sign-in as another account is refused, so the password links it. */
const ExternalLinkForm = ({ code, fromOidc }: { code: ExternalRefusal['code']; fromOidc: boolean }) => {
  const { t } = useTranslation();
  const form = useZodForm(linkSchema, { identifier: '', password: '' });

  const handleSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      void form.handleSubmit(async (values) => {
        try {
          await linkExternalAccount(values.identifier, values.password);
        } catch (error) {
          if (isLoginAttemptSupersededError(error)) {
            return;
          }

          throw new Error(explainExternalError(t, error, t('auth.external.linkFailed'), fromOidc));
        }
      });
    },
    [form, fromOidc, t]
  );
  const handleIdentifierChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('identifier', event.target.value),
    [form]
  );
  const handlePasswordChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => form.setValue('password', event.target.value),
    [form]
  );

  return (
    <chakra.form display="flex" flexDirection="column" gap="4" onSubmit={handleSubmit}>
      <Text color="fg.muted" fontSize="md">
        {t('auth.external.linkIntro')} {code === 'not_linked' ? t('auth.external.noAccountYet') : null}
      </Text>
      {form.formError ? <AuthFormAlert message={form.formError} tone="error" /> : null}
      <Field error={form.errors.identifier} label={t('auth.usernameOrEmail')}>
        <Input
          aria-invalid={form.errors.identifier ? true : undefined}
          autoComplete="username"
          autoFocus
          size="lg"
          value={form.values.identifier}
          onChange={handleIdentifierChange}
        />
      </Field>
      <Field error={form.errors.password} label={t('auth.password')}>
        <PasswordInput
          aria-invalid={form.errors.password ? true : undefined}
          autoComplete="current-password"
          placeholder={t('auth.yourPassword')}
          size="lg"
          value={form.values.password}
          onChange={handlePasswordChange}
        />
      </Field>
      <Button loading={form.isSubmitting} size="lg" type="submit" variant="solid">
        {t('auth.external.linkAndSignIn')}
      </Button>
    </chakra.form>
  );
};
