import type { ReactNode } from 'react';

import { registerAccountOwnedResource } from '@platform/state/accountLifecycle';
import { createExternalStore } from '@platform/state/externalStore';

export interface QueueConfirmation {
  body: ReactNode;
  /** The way out, named for what it keeps ("Keep running"), so it never reads like the action it declines. */
  cancelLabel: string;
  confirmLabel: string;
  onConfirm: () => Promise<void> | void;
  /** Where focus goes as the dialog closes, when its opener may have left with the batch it acted on. */
  returnFocus?: () => HTMLElement | null;
  title: string;
}

type ReturnFocus = QueueConfirmation['returnFocus'];

// The return target outlives the confirmation, which clears as the dialog starts closing.
const queueConfirmationStore = createExternalStore<{
  confirmation: QueueConfirmation | null;
  returnFocus: ReturnFocus;
}>({ confirmation: null, returnFocus: undefined });

export const requestQueueConfirmation = (confirmation: QueueConfirmation): void => {
  queueConfirmationStore.setSnapshot({ confirmation, returnFocus: confirmation.returnFocus });
};

export const clearQueueConfirmation = (): void => {
  queueConfirmationStore.setSnapshot({ ...queueConfirmationStore.getSnapshot(), confirmation: null });
};

registerAccountOwnedResource({
  clear: () => queueConfirmationStore.setSnapshot({ confirmation: null, returnFocus: undefined }),
  name: 'queue-confirmation',
});

export const getQueueConfirmationReturnFocus = (): HTMLElement | null =>
  queueConfirmationStore.getSnapshot().returnFocus?.() ?? null;

export const getQueueConfirmation = (): QueueConfirmation | null => queueConfirmationStore.getSnapshot().confirmation;

export const useQueueConfirmation = (): QueueConfirmation | null =>
  queueConfirmationStore.useSelector((snapshot) => snapshot.confirmation, Object.is);
