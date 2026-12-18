import { z } from 'zod';

/** Strict passwords mirror backend strength checks; relaxed mode accepts any nonempty password. */

export type PasswordStrength = 'weak' | 'moderate' | 'strong';

export const getPasswordStrength = (password: string): PasswordStrength => {
  if (password.length < 8) {
    return 'weak';
  }

  const hasUpper = /[A-Z]/.test(password);
  const hasLower = /[a-z]/.test(password);
  const hasDigit = /\d/.test(password);

  return hasUpper && hasLower && hasDigit ? 'strong' : 'moderate';
};

export const PASSWORD_RULES_HINT = 'At least 8 characters, with an uppercase letter, a lowercase letter, and a digit.';

/**
 * Deliberately lenient: the backend accepts special-use domains (`@localhost`, `.local`) for development setups, so the
 * form only catches obvious mistakes and leaves real validation to the server. An email is optional, so empty passes.
 */
const optionalEmailSchema = z
  .string()
  .trim()
  .refine((value) => {
    if (value === '') {
      return true;
    }

    const atIndex = value.indexOf('@');

    return atIndex > 0 && atIndex < value.length - 1;
  }, 'Enter a valid email address.');

/**
 * Mirrors the server's username rule on its normal form (NFKC, repeated spaces collapsed): 1-64 code points and no `@`,
 * since an identifier with an `@` is an email. The raw input is what gets sent; the server normalizes. Empty is allowed.
 */
const MAX_USERNAME_LENGTH = 64;

const normalizeUsername = (value: string): string => value.normalize('NFKC').replace(/\s+/g, ' ').trim();

const optionalUsernameSchema = z
  .string()
  .trim()
  .refine(
    (value) => [...normalizeUsername(value)].length <= MAX_USERNAME_LENGTH,
    `A username can have at most ${MAX_USERNAME_LENGTH} characters.`
  )
  .refine(
    (value) => !normalizeUsername(value).includes('@'),
    "A username can't contain @. Enter an address as the email instead."
  );

/** A name an identity provider reports, as a username to prefill: itself when it passes the username rule, else none. */
export const usableUsername = (name: string | null): string =>
  name !== null && name.trim() !== '' && optionalUsernameSchema.safeParse(name).success ? normalizeUsername(name) : '';

const NEEDS_IDENTIFIER_MESSAGE = 'Enter a username, an email, or both.';

const hasUsernameOrEmail = (values: { email: string; username: string }): boolean =>
  values.username.trim() !== '' || values.email.trim() !== '';

const createPasswordSchema = (strict: boolean) =>
  strict
    ? z
        .string()
        .min(8, 'Password must be at least 8 characters long.')
        .refine((value) => getPasswordStrength(value) === 'strong', PASSWORD_RULES_HINT)
    : z.string().min(1, 'Enter a password.');

/** Optional-password variant: empty string means "leave unchanged". */
const createOptionalPasswordSchema = (strict: boolean) =>
  z.string().refine((value) => value === '' || !strict || getPasswordStrength(value) === 'strong', PASSWORD_RULES_HINT);

export const loginSchema = z.object({
  identifier: z.string().trim().min(1, 'Enter your username or email.'),
  password: z.string().min(1, 'Enter your password.'),
  rememberMe: z.boolean(),
});

export type LoginFormValues = z.infer<typeof loginSchema>;

/** Linking an external sign-in asks for an account's credentials; "keep me signed in" does not apply. */
export const linkSchema = loginSchema.omit({ rememberMe: true });

export const createSetupSchema = (strict: boolean) =>
  z
    .object({
      confirmPassword: z.string(),
      email: optionalEmailSchema,
      password: createPasswordSchema(strict),
      username: optionalUsernameSchema,
    })
    .refine(hasUsernameOrEmail, { message: NEEDS_IDENTIFIER_MESSAGE, path: ['username'] })
    .refine((values) => values.password === values.confirmPassword, {
      message: 'Passwords do not match.',
      path: ['confirmPassword'],
    });

export type SetupFormValues = z.infer<ReturnType<typeof createSetupSchema>>;

/** `current` is the account as saved: changing its username or email, like a new password, needs the current password. */
export const createProfileSchema = (strict: boolean, current: { email: string; username: string }) =>
  z
    .object({
      confirmPassword: z.string(),
      currentPassword: z.string(),
      email: optionalEmailSchema,
      newPassword: createOptionalPasswordSchema(strict),
      username: optionalUsernameSchema,
    })
    .refine(hasUsernameOrEmail, { message: NEEDS_IDENTIFIER_MESSAGE, path: ['username'] })
    .refine((values) => values.newPassword === '' || values.currentPassword !== '', {
      message: 'Enter your current password to set a new one.',
      path: ['currentPassword'],
    })
    .refine(
      (values) =>
        values.currentPassword !== '' || (values.username === current.username && values.email === current.email),
      { message: 'Enter your current password to change your username or email.', path: ['currentPassword'] }
    )
    .refine((values) => values.newPassword === '' || values.newPassword === values.confirmPassword, {
      message: 'Passwords do not match.',
      path: ['confirmPassword'],
    });

export type ProfileFormValues = z.infer<ReturnType<typeof createProfileSchema>>;

/**
 * Creating requires a password unless external sign-in can stand in for it (`passwordOptional`); editing treats an empty
 * one as unchanged. Both need a username or an email.
 */
export const createUserFormSchema = (strict: boolean, requireCredentials: boolean, passwordOptional = false) =>
  z
    .object({
      email: optionalEmailSchema,
      isAdmin: z.boolean(),
      password:
        requireCredentials && !passwordOptional ? createPasswordSchema(strict) : createOptionalPasswordSchema(strict),
      username: optionalUsernameSchema,
    })
    .refine(hasUsernameOrEmail, { message: NEEDS_IDENTIFIER_MESSAGE, path: ['username'] });

export type UserFormValues = z.infer<ReturnType<typeof createUserFormSchema>>;

/** What an account is shown as: its username, or its email for an account without one. */
export const getUserLabel = (user: { email: string | null; username: string | null }): string =>
  user.username?.trim() || user.email?.trim() || '';
