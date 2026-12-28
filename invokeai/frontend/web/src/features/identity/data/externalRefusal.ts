import {
  EXTERNAL_REFUSAL_CODES,
  type ExternalIdentityInfo,
  type ExternalRefusal,
  type ExternalRefusalCode,
} from '@features/identity/core/externalSignIn';
import { ApiError } from '@platform/transport/http';

const readIdentity = (value: unknown): ExternalIdentityInfo | null => {
  if (typeof value !== 'object' || value === null) {
    return null;
  }

  const { name, login_name: loginName, email, provider, subject } = value as Record<string, unknown>;

  return typeof subject === 'string'
    ? {
        name: typeof name === 'string' ? name : null,
        ...(typeof loginName === 'string' ? { loginName } : {}),
        email: typeof email === 'string' ? email : null,
        provider: typeof provider === 'string' ? provider : '',
        subject,
      }
    : null;
};

/** The refusal a 403 response carries, or null for any other error. */
export const readExternalRefusal = (error: unknown): ExternalRefusal | null => {
  if (!(error instanceof ApiError) || error.status !== 403) {
    return null;
  }

  try {
    const { detail } = JSON.parse(error.message) as { detail?: unknown };

    if (typeof detail !== 'object' || detail === null) {
      return null;
    }

    const { can_link, code, identity } = detail as Record<string, unknown>;

    return typeof code === 'string' && EXTERNAL_REFUSAL_CODES.has(code)
      ? { canLink: can_link === true, code: code as ExternalRefusalCode, identity: readIdentity(identity) }
      : null;
  } catch {
    return null;
  }
};
