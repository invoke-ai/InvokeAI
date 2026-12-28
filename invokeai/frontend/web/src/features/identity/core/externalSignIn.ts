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
  | 'unavailable'
  /** Single sign-on only: the provider answered, but InvokeAI's own exchange failed (5xx, network, a bare 401 or 403). */
  | 'exchange_failed';

export interface ExternalIdentityInfo {
  name: string | null;
  /** The name the person signs in to the single sign-on provider with; only OpenID Connect reports one. */
  loginName?: string;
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
  /** A refusal of a single sign-on attempt also carries the codes of a round trip that failed before any identity. */
  code: ExternalRefusalCode | OidcErrorCode;
  identity: ExternalIdentityInfo | null;
  /** The attempt was a single sign-on: retrying starts it again, and linking signs in as a single sign-on session. */
  viaOidc?: true;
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

/**
 * How the shared credential was minted: by the proxy exchange (it renews itself by exchanging again), by typing a
 * password, or by single sign-on, which has nothing to exchange again and so behaves like a password session.
 */
export type TokenOrigin = 'external' | 'oidc' | 'password';

let originInMemory: TokenOrigin | null = null;

/**
 * Stored beside the token so reloads and other tabs know it: a session minted by the exchange renews itself by
 * exchanging again and never warns of expiry, while a password or single sign-on session on the same server still does. Written before
 * the token, so a tab that sees the token already sees its origin.
 */
export const readTokenOrigin = (): TokenOrigin | null => {
  try {
    const stored = window.localStorage.getItem(ORIGIN_STORAGE_KEY);

    return stored === 'external' || stored === 'oidc' || stored === 'password' ? stored : null;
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

/**
 * Where an expired session was, as the router's `returnTo` search value: an in-app path, never another origin and never
 * the auth screens themselves.
 */
export const readLoginReturnPath = (value: unknown): string | undefined =>
  typeof value === 'string' &&
  value.startsWith('/') &&
  // `//host`, `/\host` and a slash followed by whitespace or a control character all read as another origin to some URL
  // parsers; refuse them whatever history the router uses.
  !/^\/[\\/\s\p{Cc}]/u.test(value) &&
  !value.startsWith('/login') &&
  !value.startsWith('/setup')
    ? value
    : undefined;

/** Why the identity provider's round trip failed before InvokeAI had an identity; the backend names the code. */
export type OidcErrorCode =
  | 'denied'
  | 'expired'
  | 'invalid_id_token'
  | 'state_mismatch'
  | 'token_exchange_failed'
  | 'unavailable';

const OIDC_ERROR_CODES: ReadonlySet<string> = new Set<OidcErrorCode>([
  'denied',
  'expired',
  'invalid_id_token',
  'state_mismatch',
  'token_exchange_failed',
  'unavailable',
]);

/** What the callback left in the URL: a ticket waits for the exchange, or the round trip failed. */
export type OidcMarker = { kind: 'complete' } | { code: OidcErrorCode; kind: 'error' };

/**
 * Reads the marker the callback puts in the hash (`#/login?oidc=complete`, `#/login?oidc_error=<code>`) and returns the
 * hash without it. The marker is in the hash because the server drops query strings on the root redirect. An unknown
 * error code reads as `unavailable`, so a damaged URL still explains itself.
 */
export const splitOidcMarker = (hash: string): { marker: OidcMarker; rest: string } | null => {
  const queryStart = hash.indexOf('?');

  if (queryStart === -1) {
    return null;
  }

  const params = new URLSearchParams(hash.slice(queryStart + 1));
  const error = params.get('oidc_error');
  let marker: OidcMarker;

  if (error !== null) {
    marker = { code: OIDC_ERROR_CODES.has(error) ? (error as OidcErrorCode) : 'unavailable', kind: 'error' };
  } else if (params.get('oidc') === 'complete') {
    marker = { kind: 'complete' };
  } else {
    return null;
  }

  params.delete('oidc');
  params.delete('oidc_error');
  const query = params.toString();

  return { marker, rest: `${hash.slice(0, queryStart)}${query === '' ? '' : `?${query}`}` };
};

let pendingMarker: OidcMarker | null = null;

/**
 * Takes the marker from the address bar once, before the session resolves, and removes it so a reload does not repeat
 * the exchange or the message. The marker stays here until the session has acted on it.
 */
export const captureOidcReturn = (): void => {
  const split = splitOidcMarker(window.location.hash);

  if (split === null) {
    return;
  }

  pendingMarker = split.marker;
  window.history.replaceState(
    window.history.state,
    '',
    `${window.location.pathname}${window.location.search}${split.rest}`
  );
};

export const peekOidcMarker = (): OidcMarker | null => pendingMarker;

export const clearOidcMarker = (): void => {
  pendingMarker = null;
};

const RETURN_STORAGE_KEY = 'auth_oidc_return';

interface SavedReturn {
  expiredUserId: string | null;
  returnTo: string | null;
}

/**
 * Single sign-on leaves the page, so where the person was survives in `sessionStorage` (per tab, gone with it). A new
 * start without a return path keeps the saved one: the way back from a failed attempt carries none in its URL.
 */
export const saveSignInReturn = ({
  expiredUserId,
  returnTo,
}: {
  expiredUserId: string | null;
  returnTo?: string;
}): void => {
  if (returnTo === undefined) {
    return;
  }

  try {
    window.sessionStorage.setItem(
      RETURN_STORAGE_KEY,
      JSON.stringify({ expiredUserId, returnTo } satisfies SavedReturn)
    );
  } catch {
    // Storage unavailable: the person lands at Home.
  }
};

/**
 * The saved path, once: only the account that expired returns to where it was, like the password form; anyone else
 * lands at Home. Any sign-in clears the entry, so a stale one never applies to a later attempt.
 */
export const takeSignInReturn = (userId: string): string | null => {
  try {
    const stored = window.sessionStorage.getItem(RETURN_STORAGE_KEY);

    window.sessionStorage.removeItem(RETURN_STORAGE_KEY);

    if (stored === null) {
      return null;
    }

    const { expiredUserId, returnTo } = JSON.parse(stored) as Partial<SavedReturn>;

    return expiredUserId === userId ? (readLoginReturnPath(returnTo) ?? null) : null;
  } catch {
    return null;
  }
};
