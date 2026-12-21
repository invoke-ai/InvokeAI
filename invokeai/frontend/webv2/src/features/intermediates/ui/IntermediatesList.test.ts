import type { IntermediatesRow } from '@features/intermediates/core/types';
import type { TFunction } from 'i18next';

import { describe, expect, it } from 'vitest';

import { getOwnerLabel } from './IntermediatesList';

const t = ((key: string) => key) as unknown as TFunction;
const row = (owner: Pick<IntermediatesRow, 'userEmail' | 'userUsername'>) => owner as IntermediatesRow;

describe('getOwnerLabel', () => {
  it('names an owner with neither username nor email as unknown, blanks included', () => {
    expect(getOwnerLabel(row({ userEmail: null, userUsername: null }), t)).toBe('intermediates.owner.unknownAccount');
    expect(getOwnerLabel(row({ userEmail: ' ', userUsername: '' }), t)).toBe('intermediates.owner.unknownAccount');
  });
});
