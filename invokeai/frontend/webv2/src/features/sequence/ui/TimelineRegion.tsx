import type { Keyframe, Region } from '@features/sequence/core/document';
import type { TimelineState } from '@features/sequence/core/timelineStore';
import type { FormEvent, KeyboardEvent, MouseEvent, PointerEvent } from 'react';

import {
  Badge,
  Box,
  chakra,
  HoverCard,
  Popover,
  HStack,
  Icon,
  Image,
  Menu,
  Portal,
  Stack,
  Text,
  Textarea,
} from '@chakra-ui/react';
import { galleryItems } from '@features/gallery';
import { galleryImageUrls, isSingleGalleryImageDragData, useGalleryItemDroppable } from '@features/gallery/utility';
import { clipFrameTiles } from '@features/sequence/core/clipFrames';
import {
  convertRegionToClips,
  detachRegion,
  linkedSourceTime,
  moveRegion,
  removeKeyframe,
  removeRegion,
  resizeRegion,
  setInOut,
  setRegionHideName,
  setRegionPrompt,
  unlinkKeyframe,
} from '@features/sequence/core/edits';
import { acceptedSegments, segmentBounds, segmentPlayTicks } from '@features/sequence/core/regions';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { DRAG_THRESHOLD_PX, frameTicks, spanBetween, spanItem } from '@features/sequence/core/timelineGesture';
import { formatTimecode, pxToTicks, ticksToPx } from '@features/sequence/core/timelineScale';
import { getContextMenuPoint } from '@platform/react/contextMenuPoint';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { Button, CloseButton } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { Field } from '@platform/ui/Field';
import { MenuActionItem, useContextMenu } from '@platform/ui/Menu';
import { PopoverContent } from '@platform/ui/Popover';
import { toaster } from '@platform/ui/toaster';
import {
  BracketsIcon,
  EyeIcon,
  EyeOffIcon,
  FilmIcon,
  MessageSquareTextIcon,
  RefreshCwIcon,
  SparklesIcon,
  Trash2Icon,
  TriangleAlertIcon,
  UnlinkIcon,
  UnplugIcon,
  XIcon,
} from 'lucide-react';
import { useCallback, useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { TimelineRegionDropData } from './timelineDnd';

import { AnchoredMenu } from './AnchoredMenu';
import { useUpdateKeyframeFromSource } from './regionActions';
import { useOneAtATime, usePlayTake, useRegionGenerate, useRegionRemovingEdit } from './regionGeneration';
import { ResizeReadout } from './ResizeReadout';
import { useRunProgress, useSequenceRuns, useShownRun } from './SequenceProjectContext';
import { ClipFrame, FRAME_TILE_HEIGHT } from './TimelineClip';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';
import { TIMELINE_ITEM_ATTRIBUTE } from './timelineDnd';

const HANDLE_PX = 6;
const KEYFRAME_THUMB = { height: 27, width: 48 };
/** Keyframes closer than this to a neighbour draw as diamonds, so thumbnails never overlap. */
const KEYFRAME_THUMB_MIN_GAP_PX = 78;

/** A take's picture in a region: `left` in px from the region's left edge. */
interface TakeTile {
  at: number;
  left: number;
  videoName: string;
}

const sameTakeTiles = (a: TakeTile[], b: TakeTile[]) =>
  a.length === b.length &&
  a.every(
    (tile, index) => tile.at === b[index]!.at && tile.left === b[index]!.left && tile.videoName === b[index]!.videoName
  );

/** The pictures the accepted takes draw where the viewport shows them, in the timeline's Frames mode, as clips do. */
const takeTiles = (state: TimelineState, region: Region, collapsed: boolean, tilePx: number): TakeTile[] => {
  if (collapsed || state.clipFrames === 'none') {
    return [];
  }
  const frame = frameTicks(state.document);
  const regionLeft = ticksToPx(region.start, state.pps);
  return acceptedSegments(region).flatMap((segment) => {
    const length = segmentPlayTicks(segment, state.mediaTicks[segment.videoName], frame);
    const left = ticksToPx(segment.start - region.start, state.pps);
    return clipFrameTiles(state.clipFrames, {
      frame,
      in: segment.in,
      out: segment.in + length,
      pps: state.pps,
      tilePx,
      visibleLeft: state.viewport.left - regionLeft - left,
      visibleRight: state.viewport.left + state.viewport.width - regionLeft - left,
      widthPx: ticksToPx(length, state.pps),
    }).map((tile) => ({ at: tile.at, left: left + tile.left, videoName: segment.videoName }));
  });
};
const KEYFRAME_PREVIEW_POSITIONING = { placement: 'top' } as const;

const REGION_CSS = {
  '&[data-selected]': { outline: '2px solid {colors.accent.solid}', outlineOffset: '1px' },
  '&[data-over]': { bg: 'accent.subtle' },
  '&:focus-visible': { outline: '2px solid {colors.accent.focusRing}', outlineOffset: '2px' },
  '& [data-handle]': {
    bg: 'fg',
    bottom: 0,
    opacity: 0.25,
    position: 'absolute',
    right: 0,
    top: 0,
    w: `${HANDLE_PX}px`,
  },
} as const;

// A region never reads as a clip: stripes where a part has no take yet, a purple tint over a take's frames.
const NO_TAKE_CSS = {
  bgImage: 'repeating-linear-gradient(135deg, var(--chakra-colors-purple-muted) 0 6px, transparent 6px 12px)',
} as const;

type Drag = { edge: 'move' | 'end'; delta: number };

export const TimelineRegion = ({
  collapsed,
  locked,
  region,
  trackName,
}: {
  collapsed: boolean;
  locked: boolean;
  region: Region;
  trackName: string;
}) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const pps = useTimeline((state) => state.pps);
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const format = useTimeline((state) => state.document.format);
  const frame = useTimeline((state) => frameTicks(state.document));
  const isSelected = useTimeline((state) => state.selectedId === region.id);
  const pending = useSequenceRuns().pending;
  const [drag, setDrag] = useState<Drag | null>(null);
  const gesture = useRef<{ edge: Drag['edge']; x0: number; y0: number; dragging: boolean } | null>(null);
  // Presses in a row that stayed clicks: the browser calls click-then-drag a double-click too.
  const clicks = useRef(0);
  // Where a range-tool drag over this region began, in timeline ticks.
  const rangeAnchor = useRef<number | null>(null);
  const menu = useContextMenu();
  const { release: releaseMenu, value: shownAnchor } = useExitRetainedValue(menu.anchor);
  const [promptOpen, setPromptOpen] = useState(false);
  const openPrompt = useCallback(() => setPromptOpen(true), []);
  const closePrompt = useCallback(() => setPromptOpen(false), []);
  const data = useMemo<TimelineRegionDropData>(() => ({ kind: 'timeline-region', regionId: region.id }), [region.id]);
  const { isOver, setNodeRef } = useGalleryItemDroppable(isSingleGalleryImageDragData, {
    data,
    id: `timeline-region:${region.id}`,
  });
  // The menu returns focus here, also when a keyframe opened it: the keyframe may be gone once it closes.
  const regionRef = useRef<HTMLDivElement | null>(null);
  const setRegionRef = useCallback(
    (node: HTMLDivElement | null) => {
      regionRef.current = node;
      setNodeRef(node);
    },
    [setNodeRef]
  );

  const start = region.start + (drag?.edge === 'move' ? drag.delta : 0);
  const duration = region.duration + (drag?.edge === 'end' ? drag.delta : 0);
  const width = Math.max(2, ticksToPx(duration, pps) - 1);
  const style = useMemo(() => ({ left: ticksToPx(start, pps), width }), [pps, start, width]);
  const name = region.prompt.trim() || t('widgets.timeline.region.label');
  const statusId = useId();
  const runsOf = (segmentId: string) =>
    pending.filter((item) => item.segmentId === segmentId).map((item) => item.queueItemId);
  // The last part follows a resize drag.
  const bounds = [...segmentBounds(region).slice(0, -1), duration];
  const tilePx = Math.round(FRAME_TILE_HEIGHT * (format ? format.width / format.height : 16 / 9));
  const tiles = useTimeline((state) => takeTiles(state, region, collapsed, tilePx), sameTakeTiles);

  const handlePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (event.button !== 0) {
        return;
      }
      event.stopPropagation();
      store.select(region.id);
      const rect = event.currentTarget.getBoundingClientRect();
      event.currentTarget.setPointerCapture(event.pointerId);
      const state = store.getSnapshot();
      if (state.tool === 'range') {
        rangeAnchor.current = pxToTicks(event.clientX - rect.left + ticksToPx(region.start, state.pps), state.pps);
        return;
      }
      const edge = rect.right - event.clientX < HANDLE_PX ? 'end' : 'move';
      clicks.current = edge === 'end' ? 0 : clicks.current + 1;
      gesture.current = { dragging: false, edge, x0: event.clientX, y0: event.clientY };
    },
    [region.id, region.start, store]
  );
  const handlePointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const anchor = rangeAnchor.current;
      if (anchor !== null) {
        const { document, pps } = store.getSnapshot();
        const laneLeft = event.currentTarget.getBoundingClientRect().left - ticksToPx(region.start, pps);
        const item = spanItem(document, region.id);
        if (item) {
          store.setSpan(spanBetween(document, item, anchor, pxToTicks(event.clientX - laneLeft, pps)));
        }
        return;
      }
      const current = gesture.current;
      const dx = event.clientX - (current?.x0 ?? 0);
      if (!current || (!current.dragging && Math.hypot(dx, event.clientY - current.y0) < DRAG_THRESHOLD_PX)) {
        return;
      }
      current.dragging = true;
      clicks.current = 0;
      const delta = Math.round(pxToTicks(dx, store.getSnapshot().pps) / frame) * frame;
      setDrag({
        delta: current.edge === 'move' ? Math.max(-region.start, delta) : Math.max(frame - region.duration, delta),
        edge: current.edge,
      });
    },
    [frame, region.duration, region.id, region.start, store]
  );
  const endGesture = useCallback(() => {
    gesture.current = null;
    rangeAnchor.current = null;
    setDrag(null);
  }, []);
  const handlePointerUp = useCallback(() => {
    endGesture();
    if (!drag || drag.delta === 0) {
      return;
    }
    edit((doc) =>
      drag.edge === 'move'
        ? moveRegion(doc, region.id, region.start + drag.delta)
        : resizeRegion(doc, region.id, region.duration + drag.delta)
    );
  }, [drag, edit, endGesture, region.duration, region.id, region.start]);

  const playTake = usePlayTake();
  const handleDoubleClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      const { pps, tool } = store.getSnapshot();
      const at = pxToTicks(event.clientX - event.currentTarget.getBoundingClientRect().left, pps);
      // On the right border no end lies past the pointer: -1, the last segment.
      const segment = region.segments.at(
        segmentBounds(region)
          .slice(1)
          .findIndex((end) => at < end)
      );
      if (tool === 'select' && clicks.current > 1 && segment) {
        void playTake(region.id, segment);
      }
    },
    [playTake, region, store]
  );

  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.target !== event.currentTarget || event.metaKey || event.ctrlKey) {
        return;
      }
      const step = event.key === 'ArrowLeft' ? -frame : event.key === 'ArrowRight' ? frame : 0;
      if (event.key === 'Enter') {
        store.select(region.id);
      } else if (step !== 0 && event.altKey && event.shiftKey) {
        // As for clips: Alt+Shift trims the end. A region's start is not trimmed; it moves.
        edit((doc) => resizeRegion(doc, region.id, region.duration + step));
      } else if (step !== 0 && !event.altKey) {
        edit((doc) => moveRegion(doc, region.id, Math.max(0, region.start + step)));
      } else {
        return;
      }
      event.preventDefault();
    },
    [edit, frame, region.duration, region.id, region.start, store]
  );
  const handleFocus = useCallback(() => store.select(region.id), [region.id, store]);
  const focusRegion = useCallback(() => regionRef.current?.focus(), []);
  const openMenu = useCallback(
    (event: MouseEvent<HTMLElement>) => {
      event.preventDefault();
      event.stopPropagation();
      store.select(region.id);
      menu.open({ ...getContextMenuPoint(event), restoreFocus: () => regionRef.current?.focus() });
    },
    [menu, region.id, store]
  );

  const keyframes = region.keyframes.map((keyframe, index) => {
    const at = ticksToPx(keyframe.at, pps);
    const gaps = [region.keyframes[index - 1], region.keyframes[index + 1]].map((other) =>
      other ? Math.abs(ticksToPx(other.at, pps) - at) : Infinity
    );
    return { at, compact: Math.min(...gaps) < KEYFRAME_THUMB_MIN_GAP_PX, keyframe };
  });

  return (
    <>
      <Box
        ref={setRegionRef}
        aria-label={t('widgets.timeline.region.regionLabel', {
          end: formatTimecode(start + duration, fps),
          name,
          start: formatTimecode(start, fps),
          track: trackName,
        })}
        aria-describedby={
          region.segments
            .flatMap((segment, index) =>
              runsOf(segment.id).length > 0 || segment.acceptedCandidateId !== null || segment.candidates.length > 0
                ? [`${statusId}-${index}`]
                : []
            )
            .join(' ') || undefined
        }
        aria-pressed={isSelected}
        bg="purple.subtle"
        borderColor="purple.solid"
        borderStyle="dashed"
        borderWidth="2px"
        bottom={collapsed ? '0.5' : '1'}
        css={REGION_CSS}
        cursor={locked ? 'not-allowed' : 'grab'}
        data-over={isOver || undefined}
        data-region-id={region.id}
        data-selected={isSelected || undefined}
        overflow="hidden"
        position="absolute"
        px="2"
        role="button"
        {...{ [TIMELINE_ITEM_ATTRIBUTE]: '' }}
        rounded="sm"
        style={style}
        tabIndex={0}
        top={collapsed ? '0.5' : '1'}
        touchAction="none"
        userSelect="none"
        onContextMenu={openMenu}
        onDoubleClick={handleDoubleClick}
        onFocus={handleFocus}
        onKeyDown={handleKeyDown}
        onLostPointerCapture={endGesture}
        onPointerCancel={endGesture}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        {tiles.map((tile) => (
          <ClipFrame
            key={`${tile.videoName}:${tile.left}:${tile.at}`}
            at={tile.at}
            frame={frame}
            left={tile.left}
            request={drag === null}
            tilePx={tilePx}
            videoName={tile.videoName}
          />
        ))}
        {region.segments.map((segment, index) => (
          <SegmentFill
            key={segment.id}
            accepted={segment.acceptedCandidateId !== null}
            runs={runsOf(segment.id)}
            left={ticksToPx(bounds[index]!, pps)}
            width={ticksToPx(bounds[index + 1]! - bounds[index]!, pps)}
          />
        ))}
        <HStack gap="1" maxW="full" minW="0" position="relative" w="fit-content">
          {region.hideName ? null : (
            <HStack bg="bg.panel/80" color="fg" gap="1" minW="0" px="1" rounded="xs">
              <Icon as={SparklesIcon} boxSize="3" color="purple.fg" flex="none" />
              <Text fontSize={collapsed ? 'xs' : 'sm'} truncate>
                {name}
              </Text>
            </HStack>
          )}
          {region.segments.map((segment, index) => (
            <SegmentBadge
              key={segment.id}
              accepted={segment.acceptedCandidateId !== null}
              outOfDate={segment.outOfDate}
              id={`${statusId}-${index}`}
              runs={runsOf(segment.id)}
              staged={segment.candidates.length}
            />
          ))}
        </HStack>
        {collapsed ? null : <Box cursor="ew-resize" data-handle="" />}
      </Box>
      {/* Beside the region, not in it: the region is a control, and a control holds no other. */}
      {collapsed
        ? null
        : keyframes.map(({ at, compact, keyframe }) => (
            <RegionKeyframe
              key={keyframe.id}
              atEnd={keyframe.at === region.duration && keyframe.at > 0}
              compact={compact}
              keyframe={keyframe}
              left={style.left + at}
              regionId={region.id}
              onContextMenu={openMenu}
              onRemoved={focusRegion}
            />
          ))}
      {drag?.edge === 'end' ? <ResizeReadout edgePx={style.left + width} fps={fps} ticks={duration} /> : null}
      {shownAnchor ? (
        <RegionMenu
          anchor={shownAnchor}
          isOpen={menu.anchor !== null}
          region={region}
          onClose={menu.close}
          onEditPrompt={openPrompt}
          onExitComplete={releaseMenu}
        />
      ) : null}
      <PromptDialog open={promptOpen} region={region} onClose={closePrompt} />
    </>
  );
};

/** One part of the region: its live preview while a run makes it, under the run's progress; stripes when empty. */
const SegmentFill = ({
  accepted,
  left,
  runs,
  width,
}: {
  accepted: boolean;
  left: number;
  runs: readonly string[];
  width: number;
}) => {
  const progress = useRunProgress(useShownRun(runs));
  const image = progress?.image ?? null;
  const isRunning = progress !== null && !progress.waiting;
  const style = useMemo(() => ({ left, width }), [left, width]);
  const tinted = accepted || image !== null;
  return (
    <Box
      bottom="0"
      css={tinted ? undefined : NO_TAKE_CSS}
      data-segment-fill={image ? 'progress' : accepted ? 'take' : 'empty'}
      overflow="hidden"
      pointerEvents="none"
      position="absolute"
      style={style}
      top="0"
      // While a run paints it, above the title and the keyframes beside the region, so the frame shows whole.
      zIndex={image ? '1' : undefined}
    >
      {image ? (
        <Image alt="" data-segment-progress="" draggable={false} fit="cover" h="full" src={image.dataUrl} />
      ) : null}
      {tinted && !(isRunning && image) ? <Box bg="purple.solid/30" inset="0" position="absolute" /> : null}
      {isRunning ? <RunFill fraction={progress.fraction} /> : null}
    </Box>
  );
};

const RUN_FILL_CSS = {
  bg: 'purple.solid/50',
  borderColor: 'purple.solid',
  borderRightWidth: '2px',
  inset: '0',
  position: 'absolute',
  transition: 'transform var(--wb-motion-duration-fast) linear',
} as const;

const RUN_SWEEP_CSS = {
  // Not `:root… &`: the class `&` stands for is then emitted before `:root` too, which matches nothing.
  '&:is(:root[data-reduce-motion=true] *)': { animation: 'none', bg: 'purple.solid/30', bgImage: 'none', w: 'full' },
  animation: 'wb-status-sweep 1.4s ease-in-out infinite',
  bgImage: 'linear-gradient(to right, transparent, {colors.purple.solid}, transparent)',
  insetBlock: '0',
  left: '0',
  opacity: 0.7,
  position: 'absolute',
  w: '33.34%',
} as const;

/** How far a part's run is, filling it from the left; a band sweeps across while the run cannot say. */
const RunFill = ({ fraction }: { fraction: number | null }) => {
  // A new pass, or the next take, starts over at the left: a new element, as the old one would slide back.
  const [pass, setPass] = useState({ count: 0, fraction });
  if (pass.fraction !== fraction) {
    setPass({ count: pass.count + Number((fraction ?? 0) < (pass.fraction ?? 0)), fraction });
  }
  const isDeterminate = fraction !== null && fraction < 1;
  const style = useMemo(() => ({ transform: `translateX(${((fraction ?? 0) - 1) * 100}%)` }), [fraction]);
  return isDeterminate ? (
    <Box key={pass.count} aria-hidden css={RUN_FILL_CSS} data-segment-run="fill" style={style} />
  ) : (
    <Box key="sweep" aria-hidden css={RUN_SWEEP_CSS} data-segment-run="sweep" />
  );
};

/** A part's state; while a run makes it, the queue's own message, cut to fit and whole in its title. */
const SegmentBadge = ({
  accepted,
  id,
  outOfDate,
  runs,
  staged,
}: {
  accepted: boolean;
  id: string;
  outOfDate: boolean;
  runs: readonly string[];
  staged: number;
}) => {
  const { t } = useTranslation();
  const queueItemId = useShownRun(runs);
  const progress = useRunProgress(queueItemId);
  const label = progress
    ? progress.waiting
      ? t('widgets.timeline.region.waiting')
      : (progress.message ?? t('widgets.timeline.region.generating'))
    : queueItemId !== null
      ? t('widgets.timeline.region.generating')
      : accepted
        ? t(outOfDate ? 'widgets.timeline.region.outOfDate' : 'widgets.timeline.region.accepted')
        : staged > 0
          ? t('widgets.timeline.region.staged', { count: staged })
          : null;
  return label ? (
    <Badge
      colorPalette={accepted && queueItemId === null ? (outOfDate ? 'orange' : 'green') : 'purple'}
      data-segment-status=""
      flexShrink="1"
      id={id}
      maxW="12rem"
      minW="0"
      // Above a live preview, which covers the title.
      zIndex="2"
      title={label}
      variant="solid"
    >
      <Text truncate>{label}</Text>
    </Badge>
  ) : null;
};

/** Focus to the preview's Remove before a fix that takes its own button away, so focus stays in the open preview. */
const focusRemove = (event: MouseEvent<HTMLElement>) =>
  event.currentTarget.closest('[data-keyframe-preview]')?.querySelector<HTMLElement>('[data-keyframe-remove]')?.focus();

const RegionKeyframe = ({
  atEnd,
  compact,
  keyframe,
  left,
  onContextMenu,
  onRemoved,
  regionId,
}: {
  atEnd: boolean;
  compact: boolean;
  keyframe: Keyframe;
  left: number;
  // The region's own menu: the keyframe sits beside the region, so its right-click would not reach it.
  onContextMenu: (event: MouseEvent<HTMLElement>) => void;
  onRemoved: () => void;
  regionId: string;
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const url = galleryImageUrls.thumbnail(keyframe.image.imageName);
  const remove = useCallback(() => {
    // Back to the region: the keyframe, and the preview holding focus, go with it.
    onRemoved();
    edit((doc) => removeKeyframe(doc, regionId, keyframe.id));
  }, [edit, keyframe.id, onRemoved, regionId]);
  const unlink = useCallback(
    (event: MouseEvent<HTMLElement>) => {
      focusRemove(event);
      edit((doc) => unlinkKeyframe(doc, regionId, keyframe.id));
    },
    [edit, keyframe.id, regionId]
  );
  const canUpdate = useTimeline((state) => {
    const { link } = keyframe;
    return (
      !!link &&
      linkedSourceTime(
        link,
        state.document.clips.find((clip) => clip.id === link.clipId)
      ) !== null
    );
  });
  const updateFromSource = useUpdateKeyframeFromSource();
  const update = useCallback(
    (event: MouseEvent<HTMLElement>) => {
      focusRemove(event);
      void updateFromSource(regionId, keyframe);
    },
    [keyframe, regionId, updateFromSource]
  );
  const changed = keyframe.sourceChanged;
  const label = t(changed ? 'widgets.timeline.region.keyframeChangedLabel' : 'widgets.timeline.region.keyframeLabel', {
    time: formatTimecode(keyframe.at, fps),
  });
  // The thumbnail hangs inside the region from its tick: right of a start keyframe, left of an end one.
  const style = useMemo(
    () => ({ left: left - (compact ? 5 : atEnd ? KEYFRAME_THUMB.width : 0) }),
    [atEnd, compact, left]
  );
  const stop = useCallback((event: PointerEvent) => event.stopPropagation(), []);
  // Hover or focus shows the preview while it lasts. Enter, Space or a click pins it in a popover, which takes focus to
  // its first action (a changed keyframe's fix, else Remove; hover alone never reaches them) and closes on Escape or a
  // click outside, focus back on the keyframe.
  const [hovered, setHovered] = useState(false);
  const [pinned, setPinned] = useState(false);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const hover = useCallback(({ open }: { open: boolean }) => setHovered(open), []);
  const pin = useCallback(() => setPinned(true), []);
  const changePinned = useCallback(({ open }: { open: boolean }) => setPinned(open), []);
  const anchor = useMemo(
    () => ({
      ...KEYFRAME_PREVIEW_POSITIONING,
      getAnchorRect: () => triggerRef.current?.getBoundingClientRect() ?? null,
    }),
    []
  );
  const finalFocus = useCallback(() => triggerRef.current, []);
  // A click on the keyframe while pinned keeps it open rather than closing and reopening it.
  const persistent = useMemo(() => [finalFocus], [finalFocus]);
  const preview = (
    <Stack data-keyframe-preview="" gap="2">
      <Image alt="" fit="contain" h="135px" src={url} w="240px" />
      {changed ? (
        <Stack gap="1" maxW="240px">
          <HStack color="orange.fg" gap="1">
            <Icon as={TriangleAlertIcon} boxSize="3.5" />
            <Text fontSize="sm" fontWeight="medium">
              {t('widgets.timeline.region.sourceChanged')}
            </Text>
          </HStack>
          <Text color="fg.muted" fontSize="sm">
            {t(
              keyframe.link === null
                ? 'widgets.timeline.region.sourceDeleted'
                : canUpdate
                  ? 'widgets.timeline.region.sourceChangedHint'
                  : 'widgets.timeline.region.sourceGone'
            )}
          </Text>
          {canUpdate ? (
            <Button size="xs" variant="solid" onClick={update}>
              <RefreshCwIcon />
              {t('widgets.timeline.region.updateFromSource')}
            </Button>
          ) : (
            <Button size="xs" variant="outline" onClick={unlink}>
              <UnlinkIcon />
              {t('widgets.timeline.region.unlinkKeyframe')}
            </Button>
          )}
        </Stack>
      ) : null}
      <Button data-keyframe-remove="" size="xs" variant="outline" onClick={remove}>
        <XIcon />
        {t('widgets.timeline.region.removeKeyframe')}
      </Button>
    </Stack>
  );

  return (
    <>
      <HoverCard.Root
        lazyMount
        open={hovered && !pinned}
        openDelay={200}
        positioning={KEYFRAME_PREVIEW_POSITIONING}
        unmountOnExit
        onOpenChange={hover}
      >
        <HoverCard.Trigger asChild>
          <chakra.button
            ref={triggerRef}
            aria-expanded={pinned}
            aria-haspopup="dialog"
            aria-label={label}
            bottom="2"
            data-keyframe-id={keyframe.id}
            data-source-changed={changed || undefined}
            position="absolute"
            style={style}
            type="button"
            onClick={pin}
            onContextMenu={onContextMenu}
            onPointerDown={stop}
          >
            {compact ? (
              <Box bg={changed ? 'orange.solid' : 'purple.solid'} boxSize="2.5" transform="rotate(45deg)" />
            ) : (
              <Image
                alt=""
                borderColor={changed ? 'orange.solid' : 'purple.solid'}
                borderWidth="1px"
                draggable={false}
                fit="cover"
                h={`${KEYFRAME_THUMB.height}px`}
                rounded="xs"
                src={url}
                w={`${KEYFRAME_THUMB.width}px`}
              />
            )}
            {/* Not by colour alone: the diamond carries the warning too. */}
            {changed ? (
              <Icon
                as={TriangleAlertIcon}
                bg="orange.solid"
                boxSize={compact ? '3' : '3.5'}
                color="orange.contrast"
                p="0.5"
                position="absolute"
                right="-1"
                rounded="full"
                top="-1"
              />
            ) : null}
          </chakra.button>
        </HoverCard.Trigger>
        <Portal>
          <HoverCard.Positioner>
            <HoverCard.Content p="2">{preview}</HoverCard.Content>
          </HoverCard.Positioner>
        </Portal>
      </HoverCard.Root>
      <Popover.Root
        finalFocusEl={finalFocus}
        persistentElements={persistent}
        lazyMount
        open={pinned}
        positioning={anchor}
        unmountOnExit
        onOpenChange={changePinned}
      >
        <Portal>
          <Popover.Positioner>
            <PopoverContent aria-label={label} p="2" showArrow={false} w="auto">
              {preview}
            </PopoverContent>
          </Popover.Positioner>
        </Portal>
      </Popover.Root>
    </>
  );
};

const RegionMenu = ({
  anchor,
  isOpen,
  onClose,
  onEditPrompt,
  onExitComplete,
  region,
}: {
  anchor: { x: number; y: number };
  isOpen: boolean;
  onClose: () => void;
  onEditPrompt: () => void;
  onExitComplete: () => void;
  region: Region;
}) => {
  const { t } = useTranslation();
  const generate = useRegionGenerate(region.id);
  const run = useCallback(() => void generate.run(), [generate]);
  const removingEdit = useRegionRemovingEdit();
  const remove = useCallback(() => removingEdit((doc) => removeRegion(doc, region.id)), [region.id, removingEdit]);
  const convert = useConvertRegion(region);
  const edit = useTimelineEdit();
  const toggleName = useCallback(
    () => edit((doc) => setRegionHideName(doc, region.id, !region.hideName)),
    [edit, region.hideName, region.id]
  );
  const detach = useCallback(() => edit((doc) => detachRegion(doc, region.id)), [edit, region.id]);
  const markSelection = useCallback(
    () => edit((doc) => setInOut(doc, { end: region.start + region.duration, start: region.start })),
    [edit, region.duration, region.start]
  );
  const first = region.keyframes.find((keyframe) => keyframe.at === 0);
  const last = region.keyframes.find((keyframe) => keyframe.at === region.duration && keyframe.at > 0);

  return (
    <AnchoredMenu anchor={anchor} isOpen={isOpen} onClose={onClose} onExitComplete={onExitComplete}>
      <MenuActionItem
        icon={SparklesIcon}
        label={generate.label}
        unavailableReason={generate.unavailableReason}
        value="generate"
        onSelect={run}
      />
      <MenuActionItem
        icon={MessageSquareTextIcon}
        label={t('widgets.timeline.region.prompt')}
        value="prompt"
        onSelect={onEditPrompt}
      />
      <MenuActionItem
        icon={BracketsIcon}
        label={t('widgets.timeline.markSelection')}
        value="markSelection"
        onSelect={markSelection}
      />
      <MenuActionItem
        icon={region.hideName ? EyeIcon : EyeOffIcon}
        label={t(region.hideName ? 'widgets.timeline.region.showName' : 'widgets.timeline.region.hideName')}
        value="title"
        onSelect={toggleName}
      />
      {/* An extension exists to continue its clip; detached it would continue nothing. */}
      {region.attach && region.kind !== 'extend' ? (
        <MenuActionItem
          icon={UnplugIcon}
          label={t('widgets.timeline.region.detach')}
          value="detach"
          onSelect={detach}
        />
      ) : null}
      {first ? <RemoveKeyframeItem keyframeId={first.id} labelKey="removeStartKeyframe" regionId={region.id} /> : null}
      {last ? <RemoveKeyframeItem keyframeId={last.id} labelKey="removeEndKeyframe" regionId={region.id} /> : null}
      <MenuActionItem
        icon={FilmIcon}
        label={t('widgets.timeline.region.convert')}
        unavailableReason={convert.unavailableReason}
        value="convert"
        onSelect={convert.run}
      />
      <Menu.Separator />
      <MenuActionItem
        icon={Trash2Icon}
        label={t('widgets.timeline.region.delete')}
        tone="danger"
        value="delete"
        onSelect={remove}
      />
    </AnchoredMenu>
  );
};

/** Convert to clip: each part's accepted take becomes a clip, measured from the gallery when not yet known. */
const useConvertRegion = (region: Region) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const removingEdit = useRegionRemovingEdit();
  const once = useOneAtATime();
  const lockedTrack = useTimeline((state) => {
    const track = state.document.tracks.find((candidate) => candidate.id === region.trackId);
    return track?.locked ? track.name : null;
  });
  const accepted = useMemo(() => acceptedSegments(region), [region]);
  const unavailableReason =
    lockedTrack !== null
      ? t('widgets.timeline.notices.locked', { track: lockedTrack })
      : accepted.length < region.segments.length
        ? t('widgets.timeline.region.convertNeedsTakes')
        : undefined;
  const run = useCallback(
    () =>
      void once(async () => {
        const known = store.getSnapshot().mediaTicks;
        const missing = accepted.map((segment) => segment.videoName).filter((name) => !Object.hasOwn(known, name));
        const items = await Promise.all(
          missing.map((name) => galleryItems.resolve({ kind: 'video', name }).catch(() => null))
        );
        for (const [index, item] of items.entries()) {
          if (item?.kind !== 'video') {
            toaster.create({ title: t('widgets.timeline.region.convertTakeMissing'), type: 'error' });
            return;
          }
          store.rememberMedia(missing[index]!, Math.round(item.durationSeconds * TICKS_PER_SECOND));
        }
        const first = accepted[0];
        if (!first || removingEdit((doc) => convertRegionToClips(doc, region.id, store.getSnapshot().mediaTicks))) {
          return;
        }
        const clip = store
          .getSnapshot()
          .document.clips.find(
            (other) =>
              other.trackId === region.trackId && other.start === first.start && other.source.stream === 'video'
          );
        if (clip) {
          store.select(clip.id);
        }
      }),
    [accepted, once, region.id, region.trackId, removingEdit, store, t]
  );
  return { run, unavailableReason };
};

const RemoveKeyframeItem = ({
  keyframeId,
  labelKey,
  regionId,
}: {
  keyframeId: string;
  labelKey: 'removeStartKeyframe' | 'removeEndKeyframe';
  regionId: string;
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const remove = useCallback(
    () => edit((doc) => removeKeyframe(doc, regionId, keyframeId)),
    [edit, keyframeId, regionId]
  );
  return (
    <MenuActionItem icon={XIcon} label={t(`widgets.timeline.region.${labelKey}`)} value={labelKey} onSelect={remove} />
  );
};

const PromptDialog = ({ onClose, open, region }: { onClose: () => void; open: boolean; region: Region }) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const handleOpenChange = useCallback((event: { open: boolean }) => !event.open && onClose(), [onClose]);
  const save = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      const prompt = new FormData(event.currentTarget).get('prompt')?.toString() ?? '';
      edit((doc) => setRegionPrompt(doc, region.id, prompt.trim()));
      onClose();
    },
    [edit, onClose, region.id]
  );

  return (
    <Dialog.Root lazyMount open={open} size="sm" unmountOnExit onOpenChange={handleOpenChange}>
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <chakra.form onSubmit={save}>
              <Dialog.Header>
                <Dialog.Title>{t('widgets.timeline.region.promptTitle')}</Dialog.Title>
              </Dialog.Header>
              <Dialog.Body>
                <Field
                  helpText={t('widgets.timeline.region.promptHint')}
                  label={t('widgets.timeline.region.promptTitle')}
                >
                  <Textarea defaultValue={region.prompt} name="prompt" rows={4} />
                </Field>
              </Dialog.Body>
              <Dialog.Footer>
                <Button type="button" variant="ghost" onClick={onClose}>
                  {t('common.cancel')}
                </Button>
                <Button type="submit" variant="solid">
                  {t('widgets.timeline.region.save')}
                </Button>
              </Dialog.Footer>
            </chakra.form>
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
