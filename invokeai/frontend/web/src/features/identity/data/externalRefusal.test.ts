import { ApiError } from '@platform/transport/http';
import { describe, expect, it } from 'vitest';

import { readExternalRefusal } from './externalRefusal';

const refusal = (detail: unknown, status = 403) => new ApiError(JSON.stringify({ detail }), status, new Headers());

describe('readExternalRefusal', () => {
  it('reads the 403 the backend sends for an identity with no email and no usable name', () => {
    const error = refusal({
      can_link: true,
      code: 'no_identifier',
      identity: { email: null, name: null, provider: 'proxy', subject: 'alice' },
      message:
        'The sign-in proxy sent no valid email address, and its name cannot be used as a username (it is invalid or already taken).',
    });

    expect(readExternalRefusal(error)).toEqual({
      canLink: true,
      code: 'no_identifier',
      identity: { email: null, name: null, provider: 'proxy', subject: 'alice' },
    });
  });

  it('reads a refusal that names no identity, and ignores other errors and unknown codes', () => {
    expect(readExternalRefusal(refusal({ code: 'identity_mismatch', message: 'x' }))).toEqual({
      canLink: false,
      code: 'identity_mismatch',
      identity: null,
    });
    expect(readExternalRefusal(refusal({ code: 'a_code_from_the_future', message: 'x' }))).toBeNull();
    expect(readExternalRefusal(refusal({ code: 'inactive' }, 409))).toBeNull();
    expect(readExternalRefusal(new Error('network'))).toBeNull();
  });
});
