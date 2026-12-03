import { describe, expect, it } from 'vitest';

import { getModelPurpose } from './modelPurpose';

describe('getModelPurpose', () => {
  it.each([
    ['Soft edges such as hair, fur and glass. 1024 px, Swin-L.', 'Soft edges such as hair, fur and glass.'],
    ['  Smaller and faster.  ', 'Smaller and faster.'],
    ['No full stop', 'No full stop'],
    ['Runs at 1.5x speed. Extra.', 'Runs at 1.5x speed.'],
    ['', ''],
    [null, ''],
    [undefined, ''],
  ])('reads %j as %j', (description, purpose) => {
    expect(getModelPurpose(description)).toBe(purpose);
  });
});
