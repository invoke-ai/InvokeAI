import type { TokenOrigin } from '@features/identity/core/externalSignIn';

export interface UnauthorizedSessionState {
  phase: 'unknown' | 'unavailable' | 'ready';
  multiuserEnabled: boolean;
  user: unknown | null;
}

/**
 * Identity only applies this policy to a 401 for the credential the tab currently holds. Rejecting that credential
 * while auth mode is unresolved must clear it; login requests carry no bearer token and never reach this policy.
 */
export const shouldExpireUnauthorizedSession = (session: UnauthorizedSessionState): boolean =>
  session.phase !== 'ready' || (session.multiuserEnabled && session.user !== null);

/** A token the exchange minted moments ago and the backend already rejects would only loop. */
const REEXCHANGE_MINT_GRACE_MS = 60_000;

export interface ReExchangeInput {
  /** A single sign-on session has no proxy identity to exchange: its 401 ends the session. */
  credentialOrigin: TokenOrigin | null;
  credentialToken: string | null;
  /** The credential an exchange was already tried for. */
  lastExchanged: string | null;
  lastMint: { readonly at: number; readonly token: string } | null;
  now: number;
  /** A password change is rotating the credential: its outcome decides this 401. */
  pendingRotation: boolean;
  session: UnauthorizedSessionState & { proxyAuthEnabled: boolean };
}

/**
 * Whether a 401 for the held credential first tries one exchange of the proxy's identity: once per credential, never for
 * a token the exchange minted moments ago, and never while a rotation is deciding the credential's fate.
 */
export const shouldReExchange = ({
  credentialOrigin,
  credentialToken,
  lastExchanged,
  lastMint,
  now,
  pendingRotation,
  session,
}: ReExchangeInput): boolean =>
  session.proxyAuthEnabled &&
  credentialOrigin !== 'oidc' &&
  session.phase === 'ready' &&
  session.multiuserEnabled &&
  session.user !== null &&
  credentialToken !== null &&
  credentialToken !== lastExchanged &&
  !(lastMint?.token === credentialToken && now - lastMint.at < REEXCHANGE_MINT_GRACE_MS) &&
  !pendingRotation;
