import { describe, expect, it } from 'vitest';

import { shouldExpireUnauthorizedSession, shouldReExchange } from './sessionPolicy';

describe('unauthorized session policy', () => {
  it('expires an authenticated multi-user session but not login or single-user requests', () => {
    expect(
      shouldExpireUnauthorizedSession({ multiuserEnabled: true, phase: 'ready', user: { user_id: 'admin' } })
    ).toBe(true);
    expect(shouldExpireUnauthorizedSession({ multiuserEnabled: true, phase: 'ready', user: null })).toBe(false);
    expect(shouldExpireUnauthorizedSession({ multiuserEnabled: false, phase: 'ready', user: null })).toBe(false);
  });

  it('rejects the current stored credential while auth mode is unresolved', () => {
    expect(shouldExpireUnauthorizedSession({ multiuserEnabled: false, phase: 'unknown', user: null })).toBe(true);
    expect(shouldExpireUnauthorizedSession({ multiuserEnabled: false, phase: 'unavailable', user: null })).toBe(true);
  });
});

describe('proxy re-exchange policy', () => {
  const input = {
    credentialOrigin: 'password' as const,
    credentialToken: 'token-a',
    lastExchanged: null,
    lastMint: null,
    now: 1_000_000,
    pendingRotation: false,
    session: { multiuserEnabled: true, phase: 'ready' as const, proxyAuthEnabled: true, user: { user_id: 'a' } },
  };

  it('tries an exchange for a signed-in proxy session whose credential was rejected', () => {
    expect(shouldReExchange(input)).toBe(true);
  });

  it('does not exchange for a single sign-on session, which has no proxy identity to exchange', () => {
    expect(shouldReExchange({ ...input, credentialOrigin: 'oidc' })).toBe(false);
    expect(shouldReExchange({ ...input, credentialOrigin: 'external' })).toBe(true);
    expect(shouldReExchange({ ...input, credentialOrigin: null })).toBe(true);
  });

  it('does not exchange outside proxy mode, without a user, or while a rotation decides the credential', () => {
    expect(shouldReExchange({ ...input, session: { ...input.session, proxyAuthEnabled: false } })).toBe(false);
    expect(shouldReExchange({ ...input, session: { ...input.session, user: null } })).toBe(false);
    expect(shouldReExchange({ ...input, pendingRotation: true })).toBe(false);
  });

  it('never loops: one exchange per credential, and none for a token minted a moment ago', () => {
    expect(shouldReExchange({ ...input, lastExchanged: 'token-a' })).toBe(false);
    expect(shouldReExchange({ ...input, lastMint: { at: input.now - 5_000, token: 'token-a' } })).toBe(false);
    expect(shouldReExchange({ ...input, lastMint: { at: input.now - 120_000, token: 'token-a' } })).toBe(true);
  });
});
