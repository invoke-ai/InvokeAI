import { afterEach, describe, expect, it } from 'vitest';

import { configureConfirmationToasts, createActionToast, toaster } from './toaster';

const visibleTitles = () => toaster.getVisibleToasts().map((toast) => toast.title);

afterEach(() => {
  configureConfirmationToasts(() => true);
  toaster.remove();
});

describe('confirmation toasts', () => {
  it('mutes success toasts that are not essential while confirmations are off', () => {
    configureConfirmationToasts(() => false);

    toaster.create({ title: 'Moved', type: 'success' });
    createActionToast({ actions: [{ label: 'Show in Gallery', onClick: () => {} }], title: 'Saved', type: 'success' });
    createActionToast({
      actions: [{ label: 'Undo', onClick: () => {} }],
      essential: true,
      title: 'Deleted',
      type: 'success',
    });
    toaster.create({ title: 'Failed', type: 'error' });
    toaster.create({ title: 'Locked', type: 'info' });
    toaster.create({ title: 'Partial', type: 'warning' });

    expect(visibleTitles().sort()).toEqual(['Deleted', 'Failed', 'Locked', 'Partial']);
  });
});
