import { describe, expect, it } from 'vitest';

import { splitOidcMarker } from './externalSignIn';

describe('splitOidcMarker', () => {
  it('reads the completion marker and leaves the route', () => {
    expect(splitOidcMarker('#/login?oidc=complete')).toEqual({ marker: { kind: 'complete' }, rest: '#/login' });
  });

  it('reads each provider failure', () => {
    for (const code of [
      'unavailable',
      'denied',
      'expired',
      'state_mismatch',
      'token_exchange_failed',
      'invalid_id_token',
    ] as const) {
      expect(splitOidcMarker(`#/login?oidc_error=${code}`)).toEqual({
        marker: { code, kind: 'error' },
        rest: '#/login',
      });
    }
  });

  it('reads an unknown failure code as unavailable, so a damaged URL still explains itself', () => {
    expect(splitOidcMarker('#/login?oidc_error=%3Cb%3E')?.marker).toEqual({ code: 'unavailable', kind: 'error' });
  });

  it('keeps other query parameters of the hash route', () => {
    expect(splitOidcMarker('#/login?returnTo=%2Fapp&oidc=complete')?.rest).toBe('#/login?returnTo=%2Fapp');
  });

  it('ignores hashes that carry no marker, and any other value of the completion marker', () => {
    expect(splitOidcMarker('')).toBeNull();
    expect(splitOidcMarker('#/app?project=p1')).toBeNull();
    expect(splitOidcMarker('#/login?oidc=1')).toBeNull();
  });
});
