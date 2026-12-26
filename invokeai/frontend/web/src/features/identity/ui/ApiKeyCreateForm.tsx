import type { ApiKeyCreateRequest } from '@features/identity/data/personalApiKeys';
import type { ChangeEvent, FormEvent } from 'react';

import { chakra, Input } from '@chakra-ui/react';
import { isApiKeyLifetimeValid, normalizeApiKeyName } from '@features/identity/core/apiKeyCreation';
import { Button } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { AuthFormAlert } from './AuthScreen';

export const ApiKeyCreateForm = ({
  disabled,
  maxLifetimeDays,
  onCreate,
}: {
  disabled: boolean;
  maxLifetimeDays: number;
  // The owner handles issuance and disclosure; the form receives only the outcome, never the secret.
  onCreate: (input: ApiKeyCreateRequest) => Promise<boolean>;
}) => {
  const { t } = useTranslation();
  const [name, setName] = useState('');
  const [lifetime, setLifetime] = useState(() => String(Math.min(30, maxLifetimeDays)));
  const [nameInvalid, setNameInvalid] = useState(false);
  const [lifetimeInvalid, setLifetimeInvalid] = useState(false);
  const [unexpectedFailure, setUnexpectedFailure] = useState(false);
  const [pending, setPending] = useState(false);
  const submitting = useRef(false);
  const nameInput = useRef<HTMLInputElement>(null);
  const lifetimeInput = useRef<HTMLInputElement>(null);
  const unavailable = disabled || !isApiKeyLifetimeValid(1, maxLifetimeDays);

  const handleNameChange = useCallback((event: ChangeEvent<HTMLInputElement>) => {
    setName(event.target.value);
    setNameInvalid(false);
  }, []);
  const handleLifetimeChange = useCallback((event: ChangeEvent<HTMLInputElement>) => {
    setLifetime(event.target.value);
    setLifetimeInvalid(false);
  }, []);
  const submit = useCallback(
    async (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      if (unavailable || submitting.current) {
        return;
      }
      const normalizedName = normalizeApiKeyName(name);
      const days = Number(lifetime);
      const validLifetime = /^\d+$/.test(lifetime) && isApiKeyLifetimeValid(days, maxLifetimeDays);
      setNameInvalid(normalizedName === null);
      setLifetimeInvalid(!validLifetime);
      if (normalizedName === null) {
        nameInput.current?.focus();
        return;
      }
      if (!validLifetime) {
        lifetimeInput.current?.focus();
        return;
      }
      submitting.current = true;
      setPending(true);
      setUnexpectedFailure(false);
      try {
        if (await onCreate({ name: normalizedName, lifetime_days: days })) {
          setName('');
        }
      } catch {
        // Even an unexpected callback failure must not surface raw credential diagnostics.
        setUnexpectedFailure(true);
      } finally {
        submitting.current = false;
        setPending(false);
      }
    },
    [lifetime, maxLifetimeDays, name, onCreate, unavailable]
  );

  return (
    <chakra.form aria-busy={pending} display="flex" flexDirection="column" gap="3" noValidate onSubmit={submit}>
      {unexpectedFailure ? <AuthFormAlert message={t('users.apiKeys.createUncertain')} tone="error" /> : null}
      <Field
        disabled={unavailable}
        error={nameInvalid ? t('users.apiKeys.createNameInvalid') : null}
        label={t('users.apiKeys.createName')}
        required
      >
        <Input autoComplete="off" readOnly={pending} ref={nameInput} value={name} onChange={handleNameChange} />
      </Field>
      <Field
        disabled={unavailable}
        error={lifetimeInvalid ? t('users.apiKeys.createLifetimeInvalid', { max: maxLifetimeDays }) : null}
        helpText={t('users.apiKeys.createLifetimeHelp', { max: maxLifetimeDays })}
        label={t('users.apiKeys.createLifetime')}
        required
      >
        <Input
          autoComplete="off"
          inputMode="numeric"
          readOnly={pending}
          ref={lifetimeInput}
          value={lifetime}
          onChange={handleLifetimeChange}
        />
      </Field>
      <Button
        alignSelf="start"
        disabled={unavailable || pending}
        loading={pending}
        loadingText={t('users.apiKeys.creating')}
        type="submit"
        variant="solid"
      >
        {t('users.apiKeys.create')}
      </Button>
    </chakra.form>
  );
};
