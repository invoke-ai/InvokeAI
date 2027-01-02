import type { components } from '@api/schema';

import { apiFetch, apiFetchJson, REFRESHED_TOKEN_HEADER } from '@platform/transport/http';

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
}

export interface AuthStatus {
  setup_required: boolean;
  multiuser_enabled: boolean;
  remote_workers_enabled?: boolean;
  strict_password_checking: boolean;
  remember_me_days: number;
  admin_email: string | null;
  has_single_user_work: boolean;
}

// Server-wide capabilities arrive with native authentication bootstrap, before account resources activate.
// An absent flag (older server) is unknown, never an authoritative denial.
let remoteWorkersEnabled: boolean | undefined;

export const getServerRemoteWorkersEnabled = (): boolean | undefined => remoteWorkersEnabled;

export const setServerRemoteWorkersEnabled = (enabled: boolean | undefined): void => {
  remoteWorkersEnabled = typeof enabled === 'boolean' ? enabled : undefined;
};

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
  password: string;
  is_admin: boolean;
}

export interface UserUpdateRequest {
  username?: string | null;
  email?: string | null;
  password?: string;
  is_admin?: boolean;
  is_active?: boolean;
}

export const getAuthStatus = (): Promise<AuthStatus> => apiFetchJson<AuthStatus>(`${AUTH_BASE}/status`);

export const login = (request: LoginRequest, signal?: AbortSignal): Promise<LoginResult> =>
  apiFetchJson<LoginResult>(`${AUTH_BASE}/login`, { body: JSON.stringify(request), method: 'POST', signal });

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
