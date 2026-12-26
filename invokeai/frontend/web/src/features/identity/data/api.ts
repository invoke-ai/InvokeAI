import type { components } from '@api/schema';

import {
  apiFetch,
  apiFetchJson,
  apiFetchRaw,
  assertOk,
  buildApiUrl,
  REFRESHED_TOKEN_HEADER,
} from '@platform/transport/http';

/** Keep auth transport DTO field names unchanged; session state and components own reshaping. */

const AUTH_BASE = '/api/v1/auth';

export interface UserDTO {
  user_id: string;
  email: string | null;
  username: string | null;
  is_admin: boolean;
  is_active: boolean;
  created_at: string;
  updated_at: string;
  last_login_at: string | null;
  /** False for an account created by external sign-in, which has no password to change or type. */
  has_password: boolean;
}

/** The proxy identity a first administrator would be linked to; only present while setup is required. */
export interface SetupIdentity {
  by_email: boolean;
  name: string | null;
  email: string | null;
  subject: string;
}

export interface AuthStatus {
  setup_required: boolean;
  multiuser_enabled: boolean;
  strict_password_checking: boolean;
  admin_email: string | null;
  has_single_user_work: boolean;
  proxy_auth_enabled: boolean;
  proxy_logout_url: string | null;
  oidc_enabled: boolean;
  /** The provider's name for the sign-in button; null when the administrator set none. */
  oidc_display_name: string | null;
  setup_identity: SetupIdentity | null;
}

export interface LoginRequest {
  /** A username, or an email: the backend takes one with an `@` as an email. */
  identifier: string;
  password: string;
  remember_me: boolean;
}

export interface LoginResult {
  token: string;
  user: UserDTO;
  expires_in: number;
}

/** An account needs a username, an email, or both. */
export interface SetupRequest {
  email: string | null;
  username: string | null;
  password: string;
}

/** A field left out stays as it is; `null` clears a username or email while the account keeps the other. */
export interface ProfileUpdateRequest {
  username?: string | null;
  email?: string | null;
  current_password?: string;
  new_password?: string;
}

export interface UserCreateRequest {
  email: string | null;
  username: string | null;
  /** Optional only while external sign-in is configured; the backend answers 400 to a missing password otherwise. */
  password?: string;
  is_admin: boolean;
}

export interface UserUpdateRequest {
  username?: string | null;
  /** Ends the account's sessions; an administrator changing their own gets a replacement token. */
  email?: string | null;
  password?: string;
  is_admin?: boolean;
  is_active?: boolean;
}

export const getAuthStatus = (): Promise<AuthStatus> => apiFetchJson<AuthStatus>(`${AUTH_BASE}/status`);

/** Where single sign-on starts: a full navigation, since the provider answers with redirects across origins. */
export const oidcStartUrl = (): string => buildApiUrl(`${AUTH_BASE}/oidc/start`);

const PROXY_PROBE_TIMEOUT_MS = 5000;

/**
 * True when the authenticating proxy answers the API with a redirect to its login page. A browser follows that
 * redirect across origins and reports only "Failed to fetch", so the probe stops at the redirect. It bypasses the
 * authenticated transport so a failing probe cannot report another network failure. Any other outcome, including a
 * server that is down, is not a login redirect.
 */
export const probeProxyLoginRedirect = async (): Promise<boolean> => {
  try {
    const response = await fetch(buildApiUrl(`${AUTH_BASE}/status`), {
      cache: 'no-store',
      credentials: 'same-origin',
      redirect: 'manual',
      signal: AbortSignal.timeout(PROXY_PROBE_TIMEOUT_MS),
    });

    return response.type === 'opaqueredirect';
  } catch {
    return false;
  }
};

export const login = (request: LoginRequest, signal?: AbortSignal): Promise<LoginResult> =>
  apiFetchJson<LoginResult>(`${AUTH_BASE}/login`, { body: JSON.stringify(request), method: 'POST', signal });

/** Whose identity an exchange or link counts: the proxy's, or only the single sign-on ticket's (never a fallback). */
export type ExternalSource = 'oidc' | 'proxy';

/**
 * Exchanges the identity a trusted proxy puts on the request for a session. Goes through `apiFetchRaw`, which never
 * reports a 401, so a refused exchange cannot be mistaken for the rejection of the credential the tab holds.
 */
export const exchangeExternalSession = async (source: ExternalSource, signal?: AbortSignal): Promise<LoginResult> => {
  const response = await assertOk(
    await apiFetchRaw(`${AUTH_BASE}/external/session`, {
      body: JSON.stringify({ source }),
      headers: { 'Content-Type': 'application/json' },
      method: 'POST',
      signal,
    })
  );

  return (await response.json()) as LoginResult;
};

export const linkExternalIdentity = (
  request: { identifier: string; password: string; source: ExternalSource },
  signal?: AbortSignal
): Promise<LoginResult> =>
  apiFetchJson<LoginResult>(`${AUTH_BASE}/external/link`, { body: JSON.stringify(request), method: 'POST', signal });

export const logout = (): Promise<{ success: boolean }> =>
  apiFetchJson<{ success: boolean }>(`${AUTH_BASE}/logout`, { method: 'POST' });

/**
 * Restore the media cookie for stored-token sessions before elements load; they cannot send bearer headers. Single-user
 * backends safely no-op.
 */
export const refreshMediaCookie = (signal?: AbortSignal): Promise<{ success: boolean }> =>
  apiFetchJson<{ success: boolean }>(`${AUTH_BASE}/media-cookie`, { method: 'POST', signal });

export const getCurrentUser = (signal?: AbortSignal): Promise<UserDTO> =>
  apiFetchJson<UserDTO>(`${AUTH_BASE}/me`, { signal });

export const setupAdmin = (request: SetupRequest): Promise<{ success: boolean; user: UserDTO }> =>
  apiFetchJson<{ success: boolean; user: UserDTO }>(`${AUTH_BASE}/setup`, {
    body: JSON.stringify(request),
    method: 'POST',
  });

/** An edited user plus the replacement token the backend returns for the caller's own credential. */
export interface UserUpdateResult {
  refreshedToken: string | null;
  user: UserDTO;
}

const patchUser = async (path: string, changes: object, signal?: AbortSignal): Promise<UserUpdateResult> => {
  const response = await apiFetch(path, {
    body: JSON.stringify(changes),
    headers: { 'Content-Type': 'application/json' },
    method: 'PATCH',
    signal,
  });

  return { refreshedToken: response.headers.get(REFRESHED_TOKEN_HEADER), user: (await response.json()) as UserDTO };
};

export const updateCurrentUser = (request: ProfileUpdateRequest, signal?: AbortSignal): Promise<UserUpdateResult> =>
  patchUser(`${AUTH_BASE}/me`, request, signal);

export const listUsers = (): Promise<UserDTO[]> => apiFetchJson<UserDTO[]>(`${AUTH_BASE}/users`);

export const createUser = (request: UserCreateRequest): Promise<UserDTO> =>
  apiFetchJson<UserDTO>(`${AUTH_BASE}/users`, { body: JSON.stringify(request), method: 'POST' });

export const updateUser = (
  userId: string,
  changes: UserUpdateRequest,
  signal?: AbortSignal
): Promise<UserUpdateResult> => patchUser(`${AUTH_BASE}/users/${encodeURIComponent(userId)}`, changes, signal);

export const deleteUser = async (userId: string): Promise<void> => {
  await apiFetch(`${AUTH_BASE}/users/${encodeURIComponent(userId)}`, { method: 'DELETE' });
};

/** A sign-in at an external provider linked to an account. Administrators link and unlink; people only read. */
export type UserIdentityDTO = components['schemas']['UserIdentityDTO'];

export const listOwnIdentities = (signal?: AbortSignal): Promise<UserIdentityDTO[]> =>
  apiFetchJson<UserIdentityDTO[]>(`${AUTH_BASE}/me/identities`, { signal });

export const listUserIdentities = (userId: string, signal?: AbortSignal): Promise<UserIdentityDTO[]> =>
  apiFetchJson<UserIdentityDTO[]>(`${AUTH_BASE}/users/${encodeURIComponent(userId)}/identities`, { signal });

export const linkUserIdentity = (userId: string, subject: string): Promise<UserIdentityDTO> =>
  apiFetchJson<UserIdentityDTO>(`${AUTH_BASE}/users/${encodeURIComponent(userId)}/identities`, {
    body: JSON.stringify({ subject }),
    method: 'POST',
  });

/** Ends the account's sessions. */
export const unlinkUserIdentity = async (userId: string, identityId: string): Promise<void> => {
  await apiFetch(`${AUTH_BASE}/users/${encodeURIComponent(userId)}/identities/${encodeURIComponent(identityId)}`, {
    method: 'DELETE',
  });
};

export const generatePassword = async (): Promise<string> => {
  const body = await apiFetchJson<{ password: string }>(`${AUTH_BASE}/generate-password`);

  return body.password;
};

/** Work the internal `system` account owns from single-user mode, by kind. Administrators only. */
export type SingleUserWork = components['schemas']['SingleUserWork'];

export const getSingleUserWork = (signal?: AbortSignal): Promise<SingleUserWork> =>
  apiFetchJson<SingleUserWork>(`${AUTH_BASE}/single-user-work`, { signal });

/** What a transfer moved, and what stayed with `system` because the administrator already uses its key. */
export type SingleUserWorkTransfer = components['schemas']['SingleUserWorkTransfer'];

export const transferSingleUserWork = (): Promise<SingleUserWorkTransfer> =>
  apiFetchJson<SingleUserWorkTransfer>(`${AUTH_BASE}/single-user-work/transfer`, { method: 'POST' });
