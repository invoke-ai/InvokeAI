import type { Track } from '@features/sequence/core/document';
import type { PointerEvent, SyntheticEvent } from 'react';

import { Box, HStack, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { moveTrack, removeTrack, removeTrackBlocker, updateTrack } from '@features/sequence/core/edits';
import { DRAG_THRESHOLD_PX } from '@features/sequence/core/timelineGesture';
import { useMountEffect } from '@platform/react/useMountEffect';
import { IconButton, ToggleIconButton } from '@platform/ui/Button';
import { MenuActionItem, MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import {
  ArrowDownIcon,
  ArrowUpIcon,
  ChevronDownIcon,
  EyeIcon,
  GripVerticalIcon,
  HeadphonesIcon,
  LockIcon,
  SparklesIcon,
  Trash2Icon,
  VolumeXIcon,
} from 'lucide-react';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useNewRegion } from './regionActions';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';
import { TIMELINE_SCROLLER_ATTRIBUTE, TRACK_HEADER_WIDTH } from './TimelineToolbar';

const CHEVRON_COLLAPSED = { transform: 'rotate(-90deg)' } as const;

/** Within this distance of the tracks' top or bottom edge, a grip drag scrolls them by a step per frame. */
const SCROLL_EDGE_PX = 40;
const SCROLL_STEP_PX = 8;

type GripDrag = {
  pointerId: number;
  y0: number;
  /** The pointer's latest height, which the drop line follows while the tracks scroll. */
  y: number;
  dragging: boolean;
  cancelled: boolean;
  to: number | null;
  frame: number | null;
};

export const TrackHeader = ({ collapsed, track }: { collapsed: boolean; track: Track }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const triggerIds = useTooltipTriggerIds();
  const index = useTimeline((state) => state.document.tracks.findIndex((candidate) => candidate.id === track.id));
  const isLast = useTimeline((state) => state.document.tracks.at(-1)?.id === track.id);
  const removeBlocker = useTimeline((state) => removeTrackBlocker(state.document, track));
  const name = { name: track.name };

  const toggleCollapsed = useCallback(() => store.toggleCollapsed(track.id), [store, track.id]);
  const setOff = useCallback((off: boolean) => edit((doc) => updateTrack(doc, track.id, { off })), [edit, track.id]);
  const setSolo = useCallback((solo: boolean) => edit((doc) => updateTrack(doc, track.id, { solo })), [edit, track.id]);
  const setLocked = useCallback(
    (locked: boolean) => edit((doc) => updateTrack(doc, track.id, { locked })),
    [edit, track.id]
  );
  const moveUp = useCallback(() => edit((doc) => moveTrack(doc, track.id, index - 1)), [edit, index, track.id]);
  const moveDown = useCallback(() => edit((doc) => moveTrack(doc, track.id, index + 1)), [edit, index, track.id]);
  const removeReason = removeBlocker ? t(`widgets.timeline.deleteTrackBlocked.${removeBlocker}`) : undefined;
  const { headerRef, isDragging, line, ...grip } = useTrackGripDrag(track.id);
  // Focus goes to the next row's grip, else the previous one's (a track is never the only one left).
  const remove = useCallback(() => {
    const row = headerRef.current?.closest('[role="listitem"]');
    const neighbour = (row?.nextElementSibling ?? row?.previousElementSibling)?.querySelector<HTMLElement>(
      '[data-track-grip]'
    );
    if (!edit((doc) => removeTrack(doc, track.id))) {
      neighbour?.focus();
    }
  }, [edit, headerRef, track.id]);
  const newRegion = useNewRegion();
  const addRegion = useCallback(() => newRegion(track.id, store.getSnapshot().playhead), [newRegion, store, track.id]);

  return (
    <HStack
      ref={headerRef}
      bg="bg.subtle"
      borderColor="border.subtle"
      borderRightWidth="1px"
      flex="none"
      gap="0.5"
      left="0"
      position="sticky"
      px="1"
      w={`${TRACK_HEADER_WIDTH}px`}
      // Above the later rows' headers, so the drop line between rows is not covered.
      zIndex={isDragging ? '2' : '1'}
    >
      {line ? <Box bg="accent.solid" h="2px" left="0" pointerEvents="none" position="absolute" style={line} /> : null}
      <Menu.Root ids={triggerIds} lazyMount unmountOnExit>
        <Tooltip
          content={t('widgets.timeline.trackGrip', name)}
          disabled={isDragging}
          ids={triggerIds}
          keepsRootWhenDisabled
        >
          <Menu.Trigger asChild>
            <IconButton
              aria-label={t('widgets.timeline.trackMenu', name)}
              cursor={isDragging ? 'grabbing' : 'grab'}
              data-track-grip=""
              size="xs"
              touchAction="none"
              variant="ghost"
              onClickCapture={grip.onClickCapture}
              onLostPointerCapture={grip.onPointerLost}
              onPointerCancel={grip.onPointerLost}
              onPointerDown={grip.onPointerDown}
              onPointerMove={grip.onPointerMove}
              onPointerUp={grip.onPointerUp}
            >
              <Icon as={GripVerticalIcon} boxSize="3" />
            </IconButton>
          </Menu.Trigger>
        </Tooltip>
        <Portal>
          <Menu.Positioner>
            <MenuContent minW="10rem">
              {track.kind === 'video' ? (
                <MenuActionItem
                  icon={SparklesIcon}
                  label={t('widgets.timeline.region.newAtPlayhead')}
                  value="newRegion"
                  onSelect={addRegion}
                />
              ) : null}
              <MenuActionItem
                disabled={index <= 0}
                icon={ArrowUpIcon}
                label={t('widgets.timeline.moveUp')}
                value="up"
                onSelect={moveUp}
              />
              <MenuActionItem
                disabled={isLast}
                icon={ArrowDownIcon}
                label={t('widgets.timeline.moveDown')}
                value="down"
                onSelect={moveDown}
              />
              <MenuActionItem
                icon={Trash2Icon}
                label={t('widgets.timeline.deleteTrack')}
                unavailableReason={removeReason}
                value="delete"
                onSelect={remove}
              />
            </MenuContent>
          </Menu.Positioner>
        </Portal>
      </Menu.Root>
      <IconButton
        aria-expanded={!collapsed}
        aria-label={t('widgets.timeline.collapse', name)}
        size="xs"
        tooltip={t('widgets.timeline.collapse', name)}
        variant="ghost"
        onClick={toggleCollapsed}
      >
        <Icon as={ChevronDownIcon} boxSize="3" style={collapsed ? CHEVRON_COLLAPSED : undefined} />
      </IconButton>
      <Text flex="1" fontSize="sm" fontWeight="semibold" minW="0" opacity={track.off ? 0.7 : 1} truncate>
        {track.name}
        {track.off ? (
          <Text as="span" color="fg.warning" fontSize="xs" fontWeight="normal" ms="1">
            {t(track.kind === 'video' ? 'widgets.timeline.hidden' : 'widgets.timeline.muted')}
          </Text>
        ) : null}
      </Text>
      {track.kind === 'video' ? (
        <ToggleIconButton
          checked={track.off}
          icon={EyeIcon}
          label={t('widgets.timeline.hide', name)}
          size="xs"
          onCheckedChange={setOff}
        />
      ) : (
        <>
          <ToggleIconButton
            checked={track.off}
            icon={VolumeXIcon}
            label={t('widgets.timeline.mute', name)}
            size="xs"
            onCheckedChange={setOff}
          />
          <ToggleIconButton
            checked={track.solo}
            icon={HeadphonesIcon}
            label={t('widgets.timeline.solo', name)}
            size="xs"
            onCheckedChange={setSolo}
          />
        </>
      )}
      <ToggleIconButton
        checked={track.locked}
        icon={LockIcon}
        label={t('widgets.timeline.lock', name)}
        size="xs"
        onCheckedChange={setLocked}
      />
      <IconButton
        aria-label={t('widgets.timeline.deleteNamedTrack', name)}
        size="xs"
        tooltip={t('widgets.timeline.deleteNamedTrack', name)}
        unavailableReason={removeReason}
        variant="ghost"
        onClick={remove}
      >
        <Icon as={Trash2Icon} boxSize="3" />
      </IconButton>
    </HStack>
  );
};

/**
 * Dragging the grip past a few pixels moves the track: a line shows where it lands between the rows, the tracks scroll
 * while the pointer is near their top or bottom edge, and the drop is one edit. Escape or a drop in place cancels; a
 * click without a drag opens the track menu.
 */
const useTrackGripDrag = (trackId: string) => {
  const edit = useTimelineEdit();
  const store = useTimelineStore();
  // Read when used: the auto-scroll loop and the drop outlive the render that started the drag.
  const fromNow = useCallback(
    () => store.getSnapshot().document.tracks.findIndex((track) => track.id === trackId),
    [store, trackId]
  );
  const headerRef = useRef<HTMLDivElement>(null);
  const drag = useRef<GripDrag | null>(null);
  const swallowClick = useRef(false);
  const [isDragging, setDragging] = useState(false);
  const [line, setLine] = useState<{ top: number; width: number } | null>(null);
  const claimEscape = useRef((event: KeyboardEvent) => {
    if (event.key === 'Escape' && drag.current) {
      event.preventDefault();
      event.stopPropagation();
      drag.current.cancelled = true;
      setLine(null);
    }
  });

  useMountEffect(() => () => window.removeEventListener('keydown', claimEscape.current, true));
  const end = useCallback(() => {
    window.removeEventListener('keydown', claimEscape.current, true);
    if (drag.current?.frame) {
      cancelAnimationFrame(drag.current.frame);
    }
    drag.current = null;
    setDragging(false);
    setLine(null);
    // The click that ends a drag comes in the same task; a drop that moved the row gets none, and a later
    // keyboard click must still open the menu.
    setTimeout(() => {
      swallowClick.current = false;
    }, 0);
  }, []);
  const place = useCallback(
    (current: GripDrag, header: HTMLElement) => {
      const rows = [...(header.closest('[role="list"]')?.children ?? [])].map((row) => row.getBoundingClientRect());
      // The gap the pointer is nearest: before the first row whose middle is below it.
      const gap = rows.filter((row) => row.top + row.height / 2 < current.y).length;
      const from = fromNow();
      current.to = gap > from ? gap - 1 : gap;
      const own = header.getBoundingClientRect();
      const edge = gap < rows.length ? rows[gap]!.top : rows.at(-1)!.bottom;
      setLine(current.to === from ? null : { top: edge - own.top - 1, width: rows[0]!.right - own.left });
    },
    [fromNow]
  );
  const autoScroll = useCallback(() => {
    const tick = () => {
      const current = drag.current;
      const header = headerRef.current;
      const scroller = header?.closest<HTMLElement>(`[${TIMELINE_SCROLLER_ATTRIBUTE}]`);
      if (!current || current.cancelled || !header || !scroller) {
        return;
      }
      const box = scroller.getBoundingClientRect();
      const step =
        current.y < box.top + SCROLL_EDGE_PX
          ? -SCROLL_STEP_PX
          : current.y > box.bottom - SCROLL_EDGE_PX
            ? SCROLL_STEP_PX
            : 0;
      const before = scroller.scrollTop;
      scroller.scrollTop += step;
      if (scroller.scrollTop === before) {
        current.frame = null;
        return;
      }
      place(current, header);
      current.frame = requestAnimationFrame(tick);
    };
    if (drag.current && !drag.current.frame) {
      drag.current.frame = requestAnimationFrame(tick);
    }
  }, [place]);
  const onPointerDown = useCallback((event: PointerEvent<HTMLButtonElement>) => {
    // A second pointer (another finger) leaves the drag under way alone.
    if (drag.current) {
      return;
    }
    swallowClick.current = false;
    if (event.button !== 0) {
      return;
    }
    event.currentTarget.setPointerCapture(event.pointerId);
    drag.current = {
      cancelled: false,
      dragging: false,
      frame: null,
      pointerId: event.pointerId,
      to: null,
      y: event.clientY,
      y0: event.clientY,
    };
  }, []);
  const onPointerMove = useCallback(
    (event: PointerEvent<HTMLButtonElement>) => {
      const current = drag.current;
      const header = headerRef.current;
      if (!current || event.pointerId !== current.pointerId || current.cancelled || !header) {
        return;
      }
      // The release was missed (outside the window, say): the drag ends without a drop.
      if (event.buttons === 0) {
        end();
        return;
      }
      current.y = event.clientY;
      if (!current.dragging) {
        if (Math.abs(event.clientY - current.y0) < DRAG_THRESHOLD_PX) {
          return;
        }
        current.dragging = true;
        swallowClick.current = true;
        setDragging(true);
        window.addEventListener('keydown', claimEscape.current, true);
      }
      place(current, header);
      autoScroll();
    },
    [autoScroll, end, place]
  );
  const onPointerUp = useCallback(
    (event: PointerEvent<HTMLButtonElement>) => {
      const current = drag.current;
      if (!current || event.pointerId !== current.pointerId) {
        return;
      }
      end();
      if (current.dragging && !current.cancelled && current.to !== null && current.to !== fromNow()) {
        const to = current.to;
        edit((doc) => moveTrack(doc, trackId, to));
      }
    },
    [edit, end, fromNow, trackId]
  );
  // A drag, finished or cancelled, is not a click on the menu.
  const onClickCapture = useCallback((event: SyntheticEvent) => {
    if (swallowClick.current) {
      swallowClick.current = false;
      event.preventDefault();
    }
  }, []);

  // Only the dragging pointer's capture loss or cancel ends the drag.
  const onPointerLost = useCallback(
    (event: PointerEvent<HTMLButtonElement>) => {
      if (event.pointerId === drag.current?.pointerId) {
        end();
      }
    },
    [end]
  );

  return { headerRef, isDragging, line, onClickCapture, onPointerDown, onPointerLost, onPointerMove, onPointerUp };
};
