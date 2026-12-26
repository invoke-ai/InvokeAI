import type { components } from '@api/schema';

/** The codes the backend gives a refused sign-in with an identity (its API contract). */
type SignInRefusalCode = components['schemas']['ExternalSignInRefusalDetail']['code'];

/**
 * Why the proxy's identity may not sign in; the `identity_mismatch` and `cross_site` codes carry no identity.
 * `no_identity` and `unavailable` are not refusals from the backend: the exchange failed without an account being
 * refused.
 */
export type ExternalRefusalCode =
  | SignInRefusalCode
  | 'cross_site'
  | 'identity_mismatch'
  | 'no_identity'
  | 'unavailable';

export interface ExternalIdentityInfo {
  name: string | null;
  email: string | null;
  provider: string;
  subject: string;
}

/** An exhaustive record, so that a code the API gains or loses is a type error here and not a refusal read as "unavailable". */
const SIGN_IN_REFUSAL_CODES: Record<SignInRefusalCode, true> = {
  email_conflict: true,
  email_missing: true,
  email_unverified: true,
  inactive: true,
  no_account: true,
  no_identifier: true,
  not_linked: true,
  username_conflict: true,
};

export const EXTERNAL_REFUSAL_CODES: ReadonlySet<string> = new Set<string>([
  ...Object.keys(SIGN_IN_REFUSAL_CODES),
  'cross_site',
  'identity_mismatch',
]);

export interface ExternalRefusal {
  /** Whether the person can link the identity to their account with its username or email and password. */
  canLink: boolean;
  code: ExternalRefusalCode;
  identity: ExternalIdentityInfo | null;
}

const PAUSED_STORAGE_KEY = 'auth_external_paused';

let pausedInMemory = false;

/**
 * Set by a sign-out that leaves the proxy session standing: with no logout page to send the person to, the next
 * exchange would sign them straight back in, in this tab and (through the shared token) in every other. Local storage
 * makes the pause hold across tabs and reloads; memory stands in only while storage is unavailable.
 */
export const isExternalSignInPaused = (): boolean => {
  try {
    return window.localStorage.getItem(PAUSED_STORAGE_KEY) === '1';
  } catch {
    return pausedInMemory;
  }
};

export const setExternalSignInPaused = (paused: boolean): void => {
  pausedInMemory = paused;

  try {
    if (paused) {
      window.localStorage.setItem(PAUSED_STORAGE_KEY, '1');
    } else {
      window.localStorage.removeItem(PAUSED_STORAGE_KEY);
    }
  } catch {
    // Storage unavailable: the in-memory flag lasts until reload.
  }
};

const ORIGIN_STORAGE_KEY = 'auth_token_origin';

/** How the shared credential was minted: by the proxy exchange, or by typing a password. */
export type TokenOrigin = 'external' | 'password';

let originInMemory: TokenOrigin | null = null;

/**
 * Stored beside the token so reloads and other tabs know it: a session minted by the exchange renews itself by
 * exchanging again and never warns of expiry, while a password session on the same server still does. Written before
 * the token, so a tab that sees the token already sees its origin.
 */
export const readTokenOrigin = (): TokenOrigin | null => {
  try {
    const stored = window.localStorage.getItem(ORIGIN_STORAGE_KEY);

    return stored === 'external' || stored === 'password' ? stored : null;
  } catch {
    return originInMemory;
  }
};

export const writeTokenOrigin = (origin: TokenOrigin | null): void => {
  originInMemory = origin;

  try {
    if (origin === null) {
      window.localStorage.removeItem(ORIGIN_STORAGE_KEY);
    } else {
      window.localStorage.setItem(ORIGIN_STORAGE_KEY, origin);
    }
  } catch {
    // Storage unavailable: the in-memory origin lasts until reload.
  }
};
