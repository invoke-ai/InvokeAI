import type { SystemStyleObject } from '@chakra-ui/react';

import {
  Box,
  chakra,
  HStack,
  Portal,
  Stack,
  ToastCloseTrigger,
  ToastDescription,
  Toaster as ChakraToaster,
  ToastIndicator,
  ToastRoot,
  ToastTitle,
  createToaster,
} from '@chakra-ui/react';
import { createItemId } from '@platform/browser/randomUuid';
import { type MouseEventHandler, useCallback } from 'react';
import { useTranslation } from 'react-i18next';

const store = createToaster({
  offsets: { bottom: '1rem', left: '1rem', right: '1rem', top: '1rem' },
  overlap: true,
  placement: 'bottom-end',
  pauseOnPageIdle: true,
});

/** A button a toast offers; choosing it dismisses the toast first. The first action is the primary one. */
export interface ToastAction {
  label: string;
  onClick: () => void;
}

type ChakraToastOptions = Parameters<typeof store.create>[0];

/** Actionable toasts stay long enough to reach the button; hovering or focusing them pauses the timer. */
export const ACTION_TOAST_DURATION_MS = 8000;

/** Toast options with buttons. Chakra's own options name at most one action and type `meta` loosely. */
export type ActionToastOptions = Omit<ChakraToastOptions, 'action' | 'meta'> & {
  actions: readonly ToastAction[];
  /**
   * Dismisses the toast when aborted, so buttons never outlive the scope they act for (an account, an editor). A
   * `duration` of `Infinity` keeps the toast until this fires or the user closes it.
   */
  signal?: AbortSignal;
  /** Shows even while confirmations are muted: for an Undo that no notification center keeps. */
  essential?: boolean;
};

const ACTIONS_META_KEY = 'platformToastActions';

const getToastActions = (meta: Record<string, unknown> | undefined): readonly ToastAction[] =>
  (meta?.[ACTIONS_META_KEY] as readonly ToastAction[] | undefined) ?? [];

let confirmationsShown: () => boolean = () => true;

/** The app's switch for confirmations: success toasts, unless `essential`. */
export const configureConfirmationToasts = (shown: () => boolean): void => {
  confirmationsShown = shown;
};

const isMutedConfirmation = (type: string | undefined): boolean => type === 'success' && !confirmationsShown();

const create = (options: ChakraToastOptions): string => {
  if (!isMutedConfirmation(options.type)) {
    return store.create(options);
  }
  // A muted confirmation that settles an existing toast closes it.
  if (options.id !== undefined) {
    store.dismiss(options.id);
  }
  return options.id ?? createItemId('toast');
};

/** Changes a toast only while it is still up. It cannot set `type`, which would turn a toast into an ungated confirmation. */
type ToastUpdater = () => Omit<ChakraToastOptions, 'type'> & { type?: never };

const update = (id: string, change: ChakraToastOptions | ToastUpdater): string => {
  if (typeof change === 'function' || !isMutedConfirmation(change.type)) {
    return store.update(id, change);
  }
  // A loading toast that settles as a muted confirmation just closes.
  store.dismiss(id);
  return id;
};

/** Chakra's toaster with confirmations gated; the shorthands that would skip the gate are left out. */
export const toaster: Omit<typeof store, 'create' | 'promise' | 'success' | 'update'> & {
  create: typeof create;
  update: typeof update;
} = { ...store, create, update };

/** Show a toast with buttons; the only writer of the actions `AppToaster` reads back. Null when `signal` has ended. */
export const createActionToast = ({ actions, essential, signal, ...options }: ActionToastOptions): string | null => {
  const meta = { [ACTIONS_META_KEY]: actions };

  if (signal?.aborted || (!essential && isMutedConfirmation(options.type))) {
    return null;
  }

  if (!signal) {
    return store.create({ ...options, meta });
  }

  const shown = new AbortController();
  const { onStatusChange } = options;
  const id = store.create({
    ...options,
    meta,
    onStatusChange: (details) => {
      if (details.status === 'unmounted') {
        shown.abort();
      }
      onStatusChange?.(details);
    },
  });

  signal.addEventListener('abort', () => toaster.dismiss(id), { once: true, signal: shown.signal });

  return id;
};

/**
 * Enter and Space on a focused toast button belong to that button: toasts are not modal, so without this a workbench
 * shortcut bound to the same key (a canvas session's Enter) would take the press first.
 */
export const isToastActivationKeyEvent = (event: KeyboardEvent): boolean =>
  (event.key === 'Enter' || event.key === ' ') &&
  !event.ctrlKey &&
  !event.metaKey &&
  !event.altKey &&
  event.target instanceof Element &&
  event.target.closest('[data-scope="toast"]') !== null;

/**
 * Both buttons share one size and type, and take their fills from the toast's own trigger tokens, so hover and focus
 * read on every status color in both themes. The primary is outlined; the others are not.
 */
const ACTION_CSS: SystemStyleObject = {
  alignItems: 'center',
  bg: 'transparent',
  borderColor: 'transparent',
  borderRadius: 'l2',
  borderWidth: '1px',
  color: 'inherit',
  cursor: 'pointer',
  display: 'inline-flex',
  fontWeight: 'medium',
  height: '7',
  px: '2.5',
  textStyle: 'sm',
  transitionDuration: 'fast',
  transitionProperty: 'background-color',
  whiteSpace: 'nowrap',
  _focusVisible: { outline: '2px solid currentColor', outlineOffset: '1px' },
  _hover: { bg: 'var(--toast-trigger-bg)' },
};
const PRIMARY_ACTION_CSS: SystemStyleObject = {
  ...ACTION_CSS,
  borderColor: 'var(--toast-border-color, {colors.border})',
};

const ToastActionButton = ({
  action,
  isPrimary,
  toastId,
}: {
  action: ToastAction;
  isPrimary: boolean;
  toastId: string | undefined;
}) => {
  const handleClick = useCallback(() => {
    toaster.dismiss(toastId);
    action.onClick();
  }, [action, toastId]);

  return (
    <chakra.button css={isPrimary ? PRIMARY_ACTION_CSS : ACTION_CSS} type="button" onClick={handleClick}>
      {action.label}
    </chakra.button>
  );
};

// Zag collapses on mouse leave even while focus remains in the region.
const keepFocusedToastsExpanded: MouseEventHandler<HTMLDivElement> = ({ currentTarget }) => {
  queueMicrotask(() => {
    if (currentTarget.isConnected && currentTarget.contains(currentTarget.ownerDocument.activeElement)) {
      toaster.expand();
    }
  });
};

export const AppToaster = () => {
  // Mounted beside the router at the app root, outside any Suspense boundary: loading a catalog must not suspend it.
  const { t } = useTranslation(undefined, { useSuspense: false });
  const closeLabel = t('common.dismissNotification');

  return (
    <Portal>
      <ChakraToaster toaster={store} onMouseLeave={keepFocusedToastsExpanded}>
        {(toast) => {
          const actions = getToastActions(toast.meta);

          return (
            <ToastRoot maxW="calc(100vw - 2rem)" w="24rem">
              {/* Unbroken model names, paths, and URLs wrap only once the flex chain may shrink below them. */}
              <HStack align="start" gap="3" minW="0" w="full">
                <ToastIndicator />
                <Stack flex="1" gap="1" minW="0">
                  {toast.title ? <ToastTitle>{toast.title}</ToastTitle> : null}
                  {toast.description ? <ToastDescription>{toast.description}</ToastDescription> : null}
                  {actions.length > 0 ? (
                    <HStack flexWrap="wrap" gap="1.5" pt="1">
                      {actions.map((action, index) => (
                        <ToastActionButton
                          key={action.label}
                          action={action}
                          isPrimary={index === 0}
                          toastId={toast.id}
                        />
                      ))}
                    </HStack>
                  ) : null}
                </Stack>
                <ToastCloseTrigger aria-label={closeLabel} />
              </HStack>
              <Box display="none" />
            </ToastRoot>
          );
        }}
      </ChakraToaster>
    </Portal>
  );
};
