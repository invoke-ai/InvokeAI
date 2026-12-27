import { ApiError, getApiErrorMessage } from '@platform/transport/http';
import { describe, expect, it } from 'vitest';

import {
  createProfileSchema,
  createSetupSchema,
  createUserFormSchema,
  getPasswordStrength,
  getUserLabel,
  loginSchema,
  usableUsername,
} from './schemas';

describe('password strength', () => {
  it('mirrors the backend rules', () => {
    expect(getPasswordStrength('short')).toBe('weak');
    expect(getPasswordStrength('alllowercase')).toBe('moderate');
    expect(getPasswordStrength('NoDigitsHere')).toBe('moderate');
    expect(getPasswordStrength('Str0ngEnough')).toBe('strong');
  });
});

describe('login schema', () => {
  it('requires an identifier and a password', () => {
    expect(loginSchema.safeParse({ identifier: '', password: 'x', rememberMe: false }).success).toBe(false);
    expect(loginSchema.safeParse({ identifier: '  ', password: 'x', rememberMe: false }).success).toBe(false);
    expect(loginSchema.safeParse({ identifier: 'ada', password: '', rememberMe: false }).success).toBe(false);
    expect(loginSchema.safeParse({ identifier: 'ada', password: 'pw', rememberMe: true }).success).toBe(true);
  });

  it('does not judge whether the identifier is an email', () => {
    expect(loginSchema.safeParse({ identifier: 'not-an-email', password: 'pw', rememberMe: false }).success).toBe(true);
    expect(loginSchema.safeParse({ identifier: 'admin@localhost', password: 'pw', rememberMe: false }).success).toBe(
      true
    );
    expect(loginSchema.safeParse({ identifier: 'dev@invoke.local', password: 'pw', rememberMe: false }).success).toBe(
      true
    );
  });
});

describe('setup schema', () => {
  const base = { confirmPassword: 'simple', email: 'a@b.com', password: 'simple', username: 'ada' };

  it('enforces strength only in strict mode', () => {
    expect(createSetupSchema(false).safeParse(base).success).toBe(true);
    expect(createSetupSchema(true).safeParse(base).success).toBe(false);
    expect(
      createSetupSchema(true).safeParse({ ...base, confirmPassword: 'Str0ngEnough', password: 'Str0ngEnough' }).success
    ).toBe(true);
  });

  it('rejects mismatched confirmation', () => {
    expect(createSetupSchema(false).safeParse({ ...base, confirmPassword: 'other' }).success).toBe(false);
  });

  it.each([
    { email: '', name: 'only a username', ok: true, username: 'ada' },
    { email: 'a@b.com', name: 'only an email', ok: true, username: '' },
    { email: 'a@b.com', name: 'both', ok: true, username: 'ada' },
    { email: '', name: 'neither', ok: false, username: '' },
    { email: '  ', name: 'only blanks', ok: false, username: '  ' },
  ])('with $name: accepted is $ok', ({ email, ok, username }) => {
    expect(createSetupSchema(false).safeParse({ ...base, email, username }).success).toBe(ok);
  });

  it('puts the missing-name error on the username field', () => {
    const result = createSetupSchema(false).safeParse({ ...base, email: '', username: '' });

    expect(result.error?.issues.map((issue) => issue.path)).toEqual([['username']]);
  });

  it('trims what it accepts', () => {
    const result = createSetupSchema(false).safeParse({ ...base, email: ' a@b.com ', username: '  ada ' });

    expect(result.data).toMatchObject({ email: 'a@b.com', username: 'ada' });
  });

  it('refuses an @ in the username, and says why only then', () => {
    const result = createSetupSchema(false).safeParse({ ...base, username: 'ada@home' });

    expect(result.success).toBe(false);
    expect(result.error?.issues).toEqual([
      expect.objectContaining({ message: expect.stringContaining('@'), path: ['username'] }),
    ]);
    expect(createSetupSchema(false).safeParse({ ...base, username: 'ada home' }).success).toBe(true);
  });

  it('counts a username in code points after normalizing, and sees a fullwidth @', () => {
    const schema = createSetupSchema(false);

    // An emoji is two UTF-16 units but one character; spaces collapse and fullwidth letters fold before counting.
    expect(schema.safeParse({ ...base, username: '😀'.repeat(64) }).success).toBe(true);
    expect(schema.safeParse({ ...base, username: '😀'.repeat(65) }).success).toBe(false);
    expect(schema.safeParse({ ...base, username: `a${' '.repeat(80)}b` }).success).toBe(true);
    expect(schema.safeParse({ ...base, username: 'Ａ'.repeat(64) }).success).toBe(true);
    expect(schema.safeParse({ ...base, username: 'ada＠home' }).success).toBe(false);
  });

  it('counts after NFKC in both directions', () => {
    const schema = createSetupSchema(false);

    // A ligature expands: 33 of them are 66 characters once normalized. A combining accent folds: 64 of them are
    // 128 code points as typed but 64 normalized.
    expect(schema.safeParse({ ...base, username: 'ﬀ'.repeat(33) }).success).toBe(false);
    expect(schema.safeParse({ ...base, username: 'e\u0301'.repeat(64) }).success).toBe(true);
  });

  it('refuses a username over 64 characters', () => {
    expect(createSetupSchema(false).safeParse({ ...base, username: 'a'.repeat(64) }).success).toBe(true);
    expect(createSetupSchema(false).safeParse({ ...base, username: 'a'.repeat(65) }).success).toBe(false);
  });

  it('refuses a malformed email but accepts special-use domains', () => {
    expect(createSetupSchema(false).safeParse({ ...base, email: 'nope' }).success).toBe(false);
    expect(createSetupSchema(false).safeParse({ ...base, email: 'admin@localhost' }).success).toBe(true);
    expect(createSetupSchema(false).safeParse({ ...base, email: 'dev@invoke.local' }).success).toBe(true);
  });
});

describe('profile schema', () => {
  const saved = { email: '', username: 'Me' };
  const base = { confirmPassword: '', currentPassword: '', ...saved, newPassword: '' };

  it('treats an empty new password as no change', () => {
    expect(createProfileSchema(true, saved).safeParse(base).success).toBe(true);
  });

  it('requires the current password and confirmation when changing', () => {
    const schema = createProfileSchema(false, saved);

    expect(schema.safeParse({ ...base, confirmPassword: 'newpw', newPassword: 'newpw' }).success).toBe(false);
    expect(
      schema.safeParse({ ...base, confirmPassword: 'nope', currentPassword: 'old', newPassword: 'newpw' }).success
    ).toBe(false);
    expect(
      schema.safeParse({ ...base, confirmPassword: 'newpw', currentPassword: 'old', newPassword: 'newpw' }).success
    ).toBe(true);
  });

  it('asks for the current password to change the username or email, clearing included', () => {
    const schema = createProfileSchema(false, { email: 'me@example.com', username: 'Me' });
    const unchanged = { ...base, email: 'me@example.com', username: 'Me' };

    expect(schema.safeParse(unchanged).success).toBe(true);
    for (const change of [{ username: 'Me2' }, { email: 'new@example.com' }, { email: '' }]) {
      const result = schema.safeParse({ ...unchanged, ...change });
      expect(result.error?.issues.map((issue) => issue.path)).toEqual([['currentPassword']]);
      expect(schema.safeParse({ ...unchanged, ...change, currentPassword: 'old' }).success).toBe(true);
    }
  });

  it('keeps a username or an email', () => {
    const schema = createProfileSchema(false, saved);

    expect(schema.safeParse({ ...base, currentPassword: 'old', email: 'me@example.com', username: '' }).success).toBe(
      true
    );
    expect(schema.safeParse({ ...base, currentPassword: 'old', email: '', username: '' }).success).toBe(false);
    expect(schema.safeParse({ ...base, username: 'me@example.com' }).success).toBe(false);
  });
});

describe('user form schema', () => {
  it('requires a password, and a username or an email, when creating', () => {
    const schema = createUserFormSchema(true, true);
    const base = { email: 'a@b.com', isAdmin: false, password: 'Str0ngEnough', username: '' };

    expect(schema.safeParse({ ...base, email: '' }).success).toBe(false);
    expect(schema.safeParse({ ...base, password: 'weak' }).success).toBe(false);
    expect(schema.safeParse(base).success).toBe(true);
    expect(schema.safeParse({ ...base, email: '', username: 'ada' }).success).toBe(true);
    expect(schema.safeParse({ ...base, username: 'a@b.com' }).success).toBe(false);
  });

  it('allows an empty password when editing, but not an account without a username and an email', () => {
    const schema = createUserFormSchema(true, false);

    expect(schema.safeParse({ email: '', isAdmin: false, password: '', username: 'New Name' }).success).toBe(true);
    expect(schema.safeParse({ email: 'a@b.com', isAdmin: false, password: '', username: '' }).success).toBe(true);
    expect(schema.safeParse({ email: '', isAdmin: false, password: '', username: '' }).success).toBe(false);
    expect(schema.safeParse({ email: 'a@b.com', isAdmin: false, password: 'weak', username: '' }).success).toBe(false);
  });

  it('allows creating an account without a password when external sign-in can stand in', () => {
    const schema = createUserFormSchema(true, true, true);

    expect(schema.safeParse({ email: 'a@b.com', isAdmin: false, password: '', username: '' }).success).toBe(true);
    expect(schema.safeParse({ email: 'a@b.com', isAdmin: false, password: 'weak', username: '' }).success).toBe(false);
  });
});

describe('getApiErrorMessage', () => {
  it('unwraps FastAPI detail strings', () => {
    expect(
      getApiErrorMessage(new ApiError('{"detail":"Incorrect username, email or password"}', 401), 'fallback')
    ).toBe('Incorrect username, email or password');
  });

  it('unwraps messages from structured FastAPI details', () => {
    const body = JSON.stringify({
      detail: { code: 'canvas_schema_unsupported', message: 'This project requires a newer client.' },
    });

    expect(getApiErrorMessage(new ApiError(body, 412), 'fallback')).toBe('This project requires a newer client.');
  });

  it('unwraps the first validation issue', () => {
    const body = JSON.stringify({ detail: [{ loc: ['body', 'email'], msg: 'value is not a valid email address' }] });

    expect(getApiErrorMessage(new ApiError(body, 422), 'fallback')).toBe('email: value is not a valid email address');
  });

  it('does not repeat a field the message already names', () => {
    const issue = (field: string, msg: string) =>
      new ApiError(JSON.stringify({ detail: [{ loc: ['body', field], msg }] }), 422);

    expect(getApiErrorMessage(issue('username', 'Username cannot contain @'), 'fallback')).toBe(
      'Username cannot contain @'
    );
    expect(getApiErrorMessage(issue('email', 'Email address must contain an @ symbol'), 'fallback')).toBe(
      'Email address must contain an @ symbol'
    );
    expect(getApiErrorMessage(issue('username', 'must not be blank'), 'fallback')).toBe('username: must not be blank');
  });

  it('formats multiple-of validation issues with the field and received value', () => {
    const body = JSON.stringify({
      detail: [
        {
          ctx: { multiple_of: 16 },
          input: 888,
          loc: ['body', 'batch', 'graph', 'nodes', 'denoise_latents', 'flux2_denoise', 'height'],
          msg: 'Input should be a multiple of 16',
          type: 'multiple_of',
        },
      ],
    });

    expect(getApiErrorMessage(new ApiError(body, 422), 'fallback')).toBe(
      'height must be a multiple of 16 (received 888).'
    );
  });

  it('falls back for non-JSON bodies and unknown errors', () => {
    expect(getApiErrorMessage(new ApiError('', 500), 'fallback')).toBe('fallback');
    expect(getApiErrorMessage(new ApiError('plain text', 500), 'fallback')).toBe('plain text');
    expect(getApiErrorMessage('nope', 'fallback')).toBe('fallback');
  });
});

describe('getUserLabel', () => {
  it('shows the username, and falls back to the email', () => {
    expect(getUserLabel({ email: 'ada@example.com', username: 'Ada' })).toBe('Ada');
    expect(getUserLabel({ email: 'ada@example.com', username: null })).toBe('ada@example.com');
    expect(getUserLabel({ email: 'ada@example.com', username: '  ' })).toBe('ada@example.com');
    expect(getUserLabel({ email: null, username: 'Ada' })).toBe('Ada');
  });
});

describe('usableUsername', () => {
  it('keeps a proxy name that is a valid username, and drops one that is not', () => {
    expect(usableUsername(' Ada  Lovelace ')).toBe('Ada Lovelace');
    expect(usableUsername('ada@example.com')).toBe('');
    expect(usableUsername('x'.repeat(65))).toBe('');
    expect(usableUsername('  ')).toBe('');
    expect(usableUsername(null)).toBe('');
  });
});
