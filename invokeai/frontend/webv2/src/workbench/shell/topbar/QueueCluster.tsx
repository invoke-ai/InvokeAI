import type { QueueActivity } from '@features/queue/contracts';

import { chakra, Icon, Menu, Portal } from '@chakra-ui/react';
import { getQueueAction, QueueMenuItems, useQueueActions } from '@features/queue/menu';
import { loadQueuePeek, QueuePeekTooltip, useQueueChromeActivity } from '@features/queue/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button, IconButton } from '@platform/ui/Button';
import { Group } from '@platform/ui/Group';
import { MenuContent } from '@platform/ui/Menu';
import { Tooltip } from '@platform/ui/Tooltip';
import { useOpenWorkbenchWidget } from '@workbench/useOpenWorkbenchWidget';
import { CloudOffIcon, ListOrderedIcon, ListXIcon, PauseIcon, XIcon } from 'lucide-react';
import {
  useCallback,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent,
  type PointerEvent,
} from 'react';
import { useTranslation } from 'react-i18next';

import { TopbarMenuChevron } from './TopbarMenuChevron';

const TOOLTIP_CONTENT_PROPS = { maxW: '22rem', p: '2.5' };

// Built once: the peek reads its own state, and mounts only while the tooltip shows (it reads Now and Next).
const PEEK = <QueuePeekTooltip />;

const activityPalettes: Record<QueueActivity, string | undefined> = {
  idle: undefined,
  'loading-model': 'accent',
  offline: 'orange',
  paused: 'orange',
  running: 'accent',
};

const activityIcons = {
  idle: ListOrderedIcon,
  'loading-model': ListOrderedIcon,
  offline: CloudOffIcon,
  paused: PauseIcon,
  running: ListOrderedIcon,
} satisfies Record<QueueActivity, typeof ListOrderedIcon>;

export const QueueCluster = () => {
  const { t } = useTranslation();
  const openWorkbenchWidget = useOpenWorkbenchWidget();
  const actions = useQueueActions({ includeOpenQueue: true });
  const cancelCurrent = getQueueAction(actions, 'cancel-current');
  const cancelAll = getQueueAction(actions, 'cancel-all');
  const [isCancelHovered, setIsCancelHovered] = useState(false);
  const [isShiftHeld, setIsShiftHeld] = useState(false);

  const { activity, label, queued, running } = useQueueChromeActivity();
  const isCancellable = !cancelCurrent?.disabled;
  const [lastCancellable, setLastCancellable] = useState(isCancellable);

  // Hover is tracked only while the "x" is enabled, so the shift gesture cannot arm a button that does nothing.
  if (isCancellable !== lastCancellable) {
    setLastCancellable(isCancellable);

    if (!isCancellable) {
      setIsCancelHovered(false);
      setIsShiftHeld(false);
    }
  }

  const isCancelAllArmed = isCancelHovered && isShiftHeld && cancelAll !== undefined && !cancelAll.disabled;

  const handleOpenQueue = useCallback(() => openWorkbenchWidget('queue'), [openWorkbenchWidget]);
  const handleCancelPointerEnter = useCallback((event: PointerEvent<HTMLButtonElement>) => {
    setIsCancelHovered(true);
    setIsShiftHeld(event.shiftKey);
  }, []);
  const handleCancelPointerLeave = useCallback(() => {
    setIsCancelHovered(false);
    setIsShiftHeld(false);
  }, []);
  // Shift-click reaches every item, so it confirms first; a plain click stops one item, the running one or between
  // items the next one waiting (the button's name says which), and does not. The later clicks of a double click are one
  // gesture with the first, however long the system lets it take; the command's own settle window covers double taps
  // from the keyboard and the palette.
  const handleCancelClick = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      if (event.detail > 1) {
        return;
      }

      if (event.shiftKey && cancelAll && !cancelAll.disabled) {
        void cancelAll.trigger();
        return;
      }

      void cancelCurrent?.trigger();
    },
    [cancelAll, cancelCurrent]
  );
  // A held Enter clicks on every auto-repeat, and the repeats outlast the command's settle window; one press stops one
  // item. Space clicks on release, so it never repeats. Enter alone: a held Tab moving through must not stop here.
  const handleCancelKeyDown = useCallback((event: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (event.repeat && event.key === 'Enter') {
      event.preventDefault();
    }
  }, []);

  return (
    <Menu.Root>
      <Group attached colorPalette={activityPalettes[activity]} flexShrink={0}>
        <Tooltip content={PEEK} contentProps={TOOLTIP_CONTENT_PROPS} lazyMount openDelay={200} showArrow unmountOnExit>
          <Button
            aria-label={t('topbar.queue.openQueue', { status: label, total: running + queued })}
            fontVariantNumeric="tabular-nums"
            overflow="hidden"
            position="relative"
            size="lg"
            px={2}
            variant={activity === 'idle' ? 'outline' : 'subtle'}
            onClick={handleOpenQueue}
            onFocus={loadQueuePeek}
            onPointerEnter={loadQueuePeek}
          >
            <Icon as={activityIcons[activity]} position="relative" zIndex="1" />
            <chakra.span fontVariantNumeric="tabular-nums" position="relative" textAlign="center" zIndex="1">
              {running + queued}
            </chakra.span>
          </Button>
        </Tooltip>

        {/* Always present, so the cluster keeps its width and the control its place; disabled with nothing to stop. */}
        {cancelCurrent ? (
          <Tooltip
            content={
              isCancelAllArmed && cancelAll
                ? cancelAll.label
                : isCancellable
                  ? `${cancelCurrent.label} · ${t('topbar.queue.shiftCancelsAll')}`
                  : cancelCurrent.label
            }
            showArrow
          >
            <IconButton
              aria-label={isCancelAllArmed && cancelAll ? cancelAll.label : cancelCurrent.label}
              color={isCancellable ? 'fg.error' : undefined}
              disabled={!isCancellable}
              size="lg"
              variant="outline"
              onClick={handleCancelClick}
              onKeyDown={handleCancelKeyDown}
              onPointerEnter={isCancellable ? handleCancelPointerEnter : undefined}
              onPointerLeave={isCancellable ? handleCancelPointerLeave : undefined}
            >
              <Icon as={isCancelAllArmed ? ListXIcon : XIcon} />
            </IconButton>
          </Tooltip>
        ) : null}
        {/* Shift over the hovered button swaps it to cancel-all live; pointer events alone cannot see a bare shift
            press, so watch the keyboard only while hovered. */}
        {isCancelHovered ? <ShiftKeyWatcher onChange={setIsShiftHeld} /> : null}

        <Menu.Trigger asChild>
          <IconButton
            aria-label={t('topbar.queue.actions')}
            className="group"
            size="lg"
            minW="0"
            w="6"
            variant="outline"
          >
            <TopbarMenuChevron fillTrigger />
          </IconButton>
        </Menu.Trigger>
      </Group>

      <chakra.span aria-live="polite" srOnly>
        {label}
      </chakra.span>

      <Portal>
        <Menu.Positioner>
          <MenuContent>
            <QueueMenuItems actions={actions} />
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

const ShiftKeyWatcher = ({ onChange }: { onChange: (isShiftHeld: boolean) => void }) => {
  useMountEffect(() => {
    const readShift = (event: KeyboardEvent) => onChange(event.shiftKey);
    const clearShift = () => onChange(false);

    window.addEventListener('keydown', readShift);
    window.addEventListener('keyup', readShift);
    window.addEventListener('blur', clearShift);
    return () => {
      window.removeEventListener('keydown', readShift);
      window.removeEventListener('keyup', readShift);
      window.removeEventListener('blur', clearShift);
    };
  });

  return null;
};
