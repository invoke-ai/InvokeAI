import {
  Box,
  chakra,
  HStack,
  Icon,
  Portal,
  Spinner,
  Stack,
  type StackProps,
  ToastCloseTrigger,
  ToastDescription,
  Toaster as ChakraToaster,
  ToastRoot,
  ToastTitle,
  VisuallyHidden,
  createToaster,
} from '@chakra-ui/react';
import { createItemId } from '@platform/browser/randomUuid';
import { CheckIcon, CircleAlertIcon, InfoIcon, TriangleAlertIcon, XIcon, type LucideIcon } from 'lucide-react';
import { type ComponentProps, type MouseEventHandler, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { Button, IconButton } from './Button';
import { Tooltip, useTooltipTriggerIds } from './Tooltip';

const store = createToaster({
  gap: 8,
  // The bottom offset clears the workbench status bar.
  offsets: { bottom: '2.5rem', left: '1rem', right: '1rem', top: '1rem' },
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

/** What a toast or a listed notice reports; only the kind icon carries it, never the surface. */
export type NoticeKind = 'error' | 'info' | 'loading' | 'success' | 'warning';

const KIND_ICONS = {
  error: { color: 'fg.error', icon: CircleAlertIcon },
  info: { color: 'fg.muted', icon: InfoIcon },
  loading: { color: 'fg.muted', icon: null },
  // Confirmations are the common case, so they stay as quiet as the text beside them.
  success: { color: 'fg', icon: CheckIcon },
  warning: { color: 'fg.warning', icon: TriangleAlertIcon },
} satisfies Record<NoticeKind, { color: string; icon: LucideIcon | null }>;

/** Decorative: callers name the kind (and unread state) in text, since shape and color are visual only. */
export const NoticeKindIcon = ({ isUnread = false, kind }: { isUnread?: boolean; kind: NoticeKind }) => {
  const { color, icon } = KIND_ICONS[kind];

  return (
    <chakra.span
      alignItems="center"
      alignSelf="flex-start"
      aria-hidden
      boxSize="4"
      color={color}
      display="flex"
      flexShrink={0}
      justifyContent="center"
      position="relative"
    >
      {icon ? <Icon as={icon} boxSize="4" /> : <Spinner boxSize="3.5" />}
      {isUnread ? (
        <chakra.span
          bg="accent.solid"
          borderColor="bg.panel"
          borderWidth="2px"
          boxSize="2.5"
          insetEnd="-1"
          position="absolute"
          rounded="full"
          top="-1"
        />
      ) : null}
    </chakra.span>
  );
};

/** The first action is the one the notice suggests, so it alone is outlined. */
export const NoticeActions = ({ actions, ...props }: { actions: readonly ToastAction[] } & StackProps) => (
  <HStack flexWrap="wrap" gap="1" {...props}>
    {actions.map((action, index) => (
      <Button key={action.label} size="sm" variant={index === 0 ? 'outline' : 'ghost'} onClick={action.onClick}>
        {action.label}
      </Button>
    ))}
  </HStack>
);

/** Each action dismisses its toast before acting, so a button never acts twice or outlives its toast. */
const ToastActions = ({
  actions,
  toastId,
  ...props
}: { actions: readonly ToastAction[]; toastId: string | undefined } & StackProps) => {
  const dismissing = useMemo(
    () =>
      actions.map((action) => ({
        label: action.label,
        onClick: () => {
          toaster.dismiss(toastId);
          action.onClick();
        },
      })),
    [actions, toastId]
  );

  return <NoticeActions actions={dismissing} {...props} />;
};

/** Rendered by `ToastCloseTrigger`, whose own id would otherwise leave the tooltip without an anchor. */
const ToastCloseButton = (props: ComponentProps<typeof IconButton> & { 'aria-label': string }) => {
  const ids = useTooltipTriggerIds();

  return (
    <Tooltip content={props['aria-label']} ids={ids}>
      <IconButton {...props} id={ids.trigger}>
        <Icon as={XIcon} boxSize="3.5" />
      </IconButton>
    </Tooltip>
  );
};

const TOAST_KINDS: Record<string, NoticeKind> = {
  error: 'error',
  loading: 'loading',
  success: 'success',
  warning: 'warning',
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
          const kind = TOAST_KINDS[toast.type ?? ''] ?? 'info';
          // A title with one action fits a single line.
          const isSingleLine = !toast.description && actions.length === 1;

          return (
            <ToastRoot maxW="calc(100vw - 2rem)" w="20rem">
              {/* Unbroken model names, paths, and URLs wrap only once the flex chain may shrink below them. */}
              <HStack align="start" gap="2" minW="0" w="full">
                {/* Every part pads to the 24px of the buttons, so one line is as tall as they are. */}
                <chakra.span flexShrink={0} py="1">
                  <NoticeKindIcon kind={kind} />
                </chakra.span>
                <VisuallyHidden>{`${t(`notifications.kind.${kind}`)}: `}</VisuallyHidden>
                <Stack flex="1" gap="0.5" minW="0" py="1">
                  {toast.title ? <ToastTitle>{toast.title}</ToastTitle> : null}
                  {toast.description ? <ToastDescription>{toast.description}</ToastDescription> : null}
                  {actions.length > 0 && !isSingleLine ? (
                    <ToastActions actions={actions} pt="1" toastId={toast.id} />
                  ) : null}
                </Stack>
                {isSingleLine ? <ToastActions actions={actions} toastId={toast.id} /> : null}
                <ToastCloseTrigger asChild>
                  <ToastCloseButton
                    aria-label={closeLabel}
                    color="fg.muted"
                    // As far from the card's side as from its top.
                    me="-1.5"
                    size="sm"
                    variant="ghost"
                  />
                </ToastCloseTrigger>
              </HStack>
              <Box display="none" />
            </ToastRoot>
          );
        }}
      </ChakraToaster>
    </Portal>
  );
};
