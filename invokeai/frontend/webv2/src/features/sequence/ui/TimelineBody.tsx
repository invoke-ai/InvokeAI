import type { BlendingType, Track, Transition } from '@features/sequence/core/document';
import type { KeyboardEvent, MouseEvent, PointerEvent } from 'react';

import { Box, Flex, Text } from '@chakra-ui/react';
import { useGalleryItemDroppable } from '@features/gallery/utility';
import { contentEnd, isBlending } from '@features/sequence/core/document';
import { setInOut } from '@features/sequence/core/edits';
import { lastFrame } from '@features/sequence/core/monitor';
import { type FrameRate, TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { DRAG_THRESHOLD_PX, frameTicks, spanBetween } from '@features/sequence/core/timelineGesture';
import { clampPps, formatTimecode, pxToTicks, rulerSteps, ticksToPx } from '@features/sequence/core/timelineScale';
import { getContextMenuPoint } from '@platform/react/contextMenuPoint';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { MenuActionItem, useContextMenu } from '@platform/ui/Menu';
import { SparklesIcon } from 'lucide-react';
import { memo, useCallback, useMemo, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { useTranslation } from 'react-i18next';

import { AnchoredMenu } from './AnchoredMenu';
import { EdgeFields } from './EdgeFields';
import { useNewRegion } from './regionActions';
import { TimelineClip } from './TimelineClip';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';
import { acceptsTimelineDrag, TIMELINE_ORIGIN_ATTRIBUTE, type TimelineLaneDropData } from './timelineDnd';
import { TimelineRegion } from './TimelineRegion';
import { TimelineSpan } from './TimelineSpan';
import { TIMELINE_SCROLLER_ATTRIBUTE, TRACK_HEADER_WIDTH } from './TimelineToolbar';
import { TimelineTransition } from './TimelineTransition';
import { TrackHeader } from './TrackHeader';

const RULER_HEIGHT = 24;
export const ROW_HEIGHT = 52;
export const COLLAPSED_ROW_HEIGHT = 24;
/** Room after the last clip to drop or drag into. */
const TAIL_TICKS = 30 * TICKS_PER_SECOND;
/** Zoom factor per wheel pixel: one 100 px notch scales by about 1.2. */
const ZOOM_PER_WHEEL_PX = 0.002;
const WHEEL_LINE_PX = 16;
/** A playhead move longer than this is a seek (Home, End), not playback; scrolled to even from out of view. */
const JUMP_TICKS = TICKS_PER_SECOND;
/** Room left of the playhead when the lanes page to it. */
const PLAYHEAD_PAGE_MARGIN_PX = 24;

const RULER_LABEL_CSS = {
  '&:focus-visible': { outline: '2px solid {colors.accent.focusRing}', outlineOffset: '-2px' },
  '& > span': {
    color: 'fg.muted',
    fontSize: 'xs',
    fontVariantNumeric: 'tabular-nums',
    paddingLeft: '1',
    pointerEvents: 'none',
    position: 'absolute',
    top: '0.5',
    whiteSpace: 'nowrap',
  },
} as const;

const tickGradient = (spacingPx: number, heightPx: number) =>
  `repeating-linear-gradient(to right, var(--chakra-colors-border-emphasized) 0 1px, transparent 1px ${spacingPx}px) left bottom / 100% ${heightPx}px no-repeat`;

/**
 * The range tool's drag on the ruler or an empty spot of a lane, whose left edge is time zero: marks a new in to out
 * on release. The caller seeks on the press.
 */
const useMarkDrag = () => {
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const press = useRef<{ at: number; x: number } | null>(null);

  const begin = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const { document, pps, tool } = store.getSnapshot();
      if (tool !== 'range' || event.target !== event.currentTarget || !document.format || contentEnd(document) === 0) {
        return;
      }
      event.currentTarget.setPointerCapture(event.pointerId);
      const { left } = event.currentTarget.getBoundingClientRect();
      press.current = { at: pxToTicks(event.clientX - left, pps), x: event.clientX };
      store.setMarking({ edge: null, range: null });
    },
    [store]
  );
  const cancel = useCallback(() => {
    if (press.current) {
      press.current = null;
      store.setMarking(null);
    }
  }, [store]);
  const move = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (!press.current) {
        return;
      }
      const { document, marking, pps } = store.getSnapshot();
      // No button held: the drag's release was lost.
      if (!marking || !document.format || event.buttons === 0) {
        cancel();
        return;
      }
      if (!marking.range && Math.abs(event.clientX - press.current.x) < DRAG_THRESHOLD_PX) {
        return;
      }
      const { left } = event.currentTarget.getBoundingClientRect();
      const at = pxToTicks(event.clientX - left, pps);
      const content = { end: contentEnd(document), id: '', start: 0 };
      const { end, start } = spanBetween(document, content, press.current.at, at);
      const isPastContent = Math.min(press.current.at, at) >= content.end;
      store.setMarking({ edge: null, range: isPastContent ? null : { end, start } });
    },
    [cancel, store]
  );
  const release = useCallback(() => {
    const range = press.current && store.getSnapshot().marking?.range;
    cancel();
    if (range) {
      edit((doc) => setInOut(doc, range));
    }
  }, [cancel, edit, store]);

  return { begin, cancel, move, release };
};

/** In to out as drawn: what a drag would set, else the document's. */
const useShownInOut = () => useTimeline((state) => state.marking?.range ?? state.document.inOut, Object.is);

export const TimelineBody = () => {
  const { t } = useTranslation();
  const tracks = useTimeline((state) => state.document.tracks);
  const end = useTimeline((state) => contentEnd(state.document));
  const pps = useTimeline((state) => state.pps);
  const contentWidth = ticksToPx(end + TAIL_TICKS, pps);
  const contentStyle = useMemo(() => ({ width: TRACK_HEADER_WIDTH + contentWidth }), [contentWidth]);
  const store = useTimelineStore();
  const pan = useRef<{ left: number; top: number; x: number; y: number } | null>(null);

  // Ctrl/Cmd+wheel (and a trackpad pinch, which arrives as one) zooms about the pointer; other wheels scroll natively.
  // Non-passive, so a ref. The ref also reports the scrolled span, which clips draw pictures for.
  const bindScroller = useCallback(
    (element: HTMLDivElement | null) => {
      if (!element) {
        return;
      }
      const handleWheel = (event: WheelEvent) => {
        if (!(event.ctrlKey || event.metaKey) || event.deltaY === 0) {
          return;
        }
        event.preventDefault();
        const delta = event.deltaMode === WheelEvent.DOM_DELTA_LINE ? event.deltaY * WHEEL_LINE_PX : event.deltaY;
        const { pps } = store.getSnapshot();
        const next = clampPps(pps * Math.exp(-delta * ZOOM_PER_WHEEL_PX));
        if (next === pps) {
          return;
        }
        const x = Math.max(0, event.clientX - element.getBoundingClientRect().left - TRACK_HEADER_WIDTH);
        const seconds = (element.scrollLeft + x) / pps;
        // Render the new width first, so the scroll position is not clamped to the old one.
        flushSync(() => store.setPps(next));
        element.scrollLeft = seconds * next - x;
      };
      const reportViewport = () =>
        store.setViewport(element.scrollLeft, Math.max(0, element.clientWidth - TRACK_HEADER_WIDTH));
      // A playhead that jumps out of view (Home, End, Go to end) is scrolled to, whatever the zoom. One that runs out of view while
      // playing pages the lanes along, as in other editors, unless it was already out of view because the user
      // scrolled or panned away; it is followed again once it comes back into view.
      let playhead = store.getSnapshot().playhead;
      const followPlayhead = () => {
        const state = store.getSnapshot();
        if (state.playhead === playhead) {
          return;
        }
        const width = element.clientWidth - TRACK_HEADER_WIDTH;
        const inView = (ticks: number) => {
          const x = ticksToPx(ticks, state.pps);
          return x >= element.scrollLeft && x <= element.scrollLeft + width;
        };
        const wasInView = inView(playhead);
        // Playback moves far less than this per frame (and a pause snaps back under a frame): a longer move is a seek.
        const jumped = Math.abs(state.playhead - playhead) > JUMP_TICKS;
        playhead = state.playhead;
        if (width > 0 && (wasInView || jumped) && !inView(playhead) && !pan.current) {
          element.scrollLeft = Math.max(0, ticksToPx(playhead, state.pps) - PLAYHEAD_PAGE_MARGIN_PX);
        }
      };
      const unsubscribe = store.subscribe(followPlayhead);
      const resizes = new ResizeObserver(reportViewport);
      resizes.observe(element);
      element.addEventListener('scroll', reportViewport, { passive: true });
      element.addEventListener('wheel', handleWheel, { passive: false });
      return () => {
        unsubscribe();
        resizes.disconnect();
        element.removeEventListener('scroll', reportViewport);
        element.removeEventListener('wheel', handleWheel);
      };
    },
    [store]
  );

  // Middle-drag pans anywhere; left-drag pans on the empty area below the tracks (not the scrollbars).
  const handlePointerDown = useCallback((event: PointerEvent<HTMLDivElement>) => {
    const target = event.target as Element;
    // Portalled menus bubble through React, not the DOM: leave their clicks alone.
    if (!event.currentTarget.contains(target)) {
      return;
    }
    const onEmpty =
      event.button === 0 &&
      target !== event.currentTarget &&
      !target.closest('[role="listitem"], [role="slider"], input');
    if (event.button !== 1 && !onEmpty) {
      return;
    }
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    const { scrollLeft: left, scrollTop: top } = event.currentTarget;
    pan.current = { left, top, x: event.clientX, y: event.clientY };
  }, []);
  const handlePointerMove = useCallback((event: PointerEvent<HTMLDivElement>) => {
    if (pan.current) {
      event.currentTarget.scrollLeft = pan.current.left - (event.clientX - pan.current.x);
      event.currentTarget.scrollTop = pan.current.top - (event.clientY - pan.current.y);
    }
  }, []);
  const endPan = useCallback(() => {
    pan.current = null;
  }, []);

  return (
    <Box
      ref={bindScroller}
      {...{ [TIMELINE_SCROLLER_ATTRIBUTE]: '' }}
      flex="1"
      minH="0"
      overflow="auto"
      position="relative"
      onLostPointerCapture={endPan}
      onPointerCancel={endPan}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={endPan}
    >
      <Box minH="full" position="relative" style={contentStyle}>
        <Ruler />
        <EdgeFields top={RULER_HEIGHT} />
        <Box position="relative">
          <Box aria-label={t('widgets.timeline.tracks')} role="list">
            {tracks.map((track) => (
              <TrackRow key={track.id} track={track} />
            ))}
          </Box>
          <InOutTint />
        </Box>
        <NewTrackDropZone />
        <Playhead />
      </Box>
    </Box>
  );
};

const Ruler = () => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const pps = useTimeline((state) => state.pps);
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const end = useTimeline((state) => contentEnd(state.document));
  const { label, minor } = rulerSteps(pps, fps);
  const labelCount = Math.floor((end + TAIL_TICKS) / label) + 1;
  const background = useMemo(
    () => ({
      background: `${tickGradient(ticksToPx(label, pps), 10)}, ${tickGradient(ticksToPx(minor, pps), 4)}`,
    }),
    [label, minor, pps]
  );
  const isRange = useTimeline((state) => state.tool === 'range');
  const { begin, cancel, move, release } = useMarkDrag();
  const dragging = useRef(false);

  const seek = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const left = event.currentTarget.getBoundingClientRect().left;
      store.setPlayhead(pxToTicks(Math.max(0, event.clientX - left), store.getSnapshot().pps));
    },
    [store]
  );
  const handlePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (event.button !== 0) {
        return;
      }
      seek(event);
      if (isRange) {
        begin(event);
        return;
      }
      dragging.current = true;
      event.currentTarget.setPointerCapture(event.pointerId);
    },
    [isRange, begin, seek]
  );
  const handlePointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (dragging.current) {
        seek(event);
      }
      move(event);
    },
    [move, seek]
  );
  const handlePointerUp = useCallback(() => {
    dragging.current = false;
    release();
  }, [release]);
  const handlePointerCancel = useCallback(() => {
    dragging.current = false;
    cancel();
  }, [cancel]);
  const playhead = useTimeline((state) => state.playhead);
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      const state = store.getSnapshot();
      const step = event.shiftKey ? TICKS_PER_SECOND : frameTicks(state.document);
      const next = {
        ArrowLeft: state.playhead - step,
        ArrowRight: state.playhead + step,
        End: lastFrame(state.document),
        Home: 0,
      }[event.key];
      if (next !== undefined && !event.altKey && !event.metaKey && !event.ctrlKey) {
        event.preventDefault();
        store.setPlayhead(next);
      }
    },
    [store]
  );

  return (
    <Flex
      bg="bg.panel"
      borderBottomWidth="1px"
      borderColor="border.subtle"
      h={`${RULER_HEIGHT}px`}
      position="sticky"
      top="0"
      zIndex="3"
    >
      <Box bg="bg.panel" flex="none" left="0" position="sticky" w={`${TRACK_HEADER_WIDTH}px`} zIndex="1" />
      <Box
        {...{ [TIMELINE_ORIGIN_ATTRIBUTE]: '' }}
        aria-label={t('widgets.timeline.playhead')}
        aria-valuemax={Math.max(end, playhead)}
        aria-valuemin={0}
        aria-valuenow={playhead}
        aria-valuetext={formatTimecode(playhead, fps)}
        css={RULER_LABEL_CSS}
        cursor={isRange ? 'crosshair' : 'text'}
        flex="1"
        position="relative"
        role="slider"
        style={background}
        tabIndex={0}
        touchAction={isRange ? 'none' : undefined}
        userSelect="none"
        onKeyDown={handleKeyDown}
        onLostPointerCapture={handlePointerCancel}
        onPointerCancel={handlePointerCancel}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        <RulerLabels count={labelCount} fps={fps} label={label} pps={pps} />
      </Box>
      <RulerMarks />
    </Flex>
  );
};

const MARK_HANDLE_CSS = {
  '&:focus-visible': { outline: '2px solid {colors.accent.focusRing}', outlineOffset: '-2px' },
  '&::after': { bg: 'orange.solid', content: '""', insetBlock: '0', left: '3px', position: 'absolute', w: '2px' },
} as const;

type InOutEdge = 'start' | 'end';

/**
 * In to out over the ruler: a band, each end a handle. A drag shows where the end would go and makes one edit on
 * release; Escape cancels it.
 */
const RulerMarks = () => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const shown = useShownInOut();
  const pps = useTimeline((state) => state.pps);
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const drag = useRef<InOutEdge | null>(null);

  const cancelDrag = useCallback(() => {
    if (drag.current) {
      drag.current = null;
      store.setMarking(null);
    }
  }, [store]);
  // On the frame grid, at least a frame from the other end.
  const bound = useCallback(
    (edge: InOutEdge, ticks: number) => {
      const { document } = store.getSnapshot();
      const frame = frameTicks(document);
      const at = Math.max(0, Math.round(ticks / frame) * frame);
      const range = document.inOut;
      return !range ? at : edge === 'start' ? Math.min(at, range.end - frame) : Math.max(at, range.start + frame);
    },
    [store]
  );
  const handlePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const edge = event.currentTarget.dataset.edge as InOutEdge;
      if (event.button !== 0) {
        return;
      }
      event.stopPropagation();
      event.currentTarget.setPointerCapture(event.pointerId);
      drag.current = edge;
      store.setMarking({ edge, range: null });
    },
    [store]
  );
  const handlePointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (!drag.current) {
        return;
      }
      const { document, marking, pps } = store.getSnapshot();
      // No button held: the drag's release was lost. Clearing in to out mid-drag takes the handles without one.
      if (!marking || !document.inOut || event.buttons === 0) {
        cancelDrag();
        return;
      }
      // The ruler row scrolls with the lanes, so time zero is a header's width from its left edge.
      const zero = event.currentTarget.parentElement!.getBoundingClientRect().left + TRACK_HEADER_WIDTH;
      const at = bound(drag.current, pxToTicks(event.clientX - zero, pps));
      store.setMarking({ edge: drag.current, range: { ...document.inOut, [drag.current]: at } });
    },
    [bound, cancelDrag, store]
  );
  const handlePointerUp = useCallback(() => {
    const range = drag.current && store.getSnapshot().marking?.range;
    cancelDrag();
    if (range) {
      edit((doc) => setInOut(doc, range));
    }
  }, [cancelDrag, edit, store]);
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      const edge = event.currentTarget.dataset.edge as InOutEdge;
      const direction = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
      const { document } = store.getSnapshot();
      const at = document.inOut?.[edge];
      if (direction === undefined || at === undefined || event.altKey || event.metaKey || event.ctrlKey) {
        return;
      }
      event.preventDefault();
      const step = event.shiftKey ? TICKS_PER_SECOND : frameTicks(document);
      edit((doc) => setInOut(doc, doc.inOut && { ...doc.inOut, [edge]: bound(edge, at + direction * step) }));
    },
    [bound, edit, store]
  );
  const startAt = shown?.start ?? null;
  const endAt = shown?.end ?? null;
  const styles = useMemo(
    () =>
      startAt === null || endAt === null
        ? null
        : {
            band: { left: TRACK_HEADER_WIDTH + ticksToPx(startAt, pps), width: ticksToPx(endAt - startAt, pps) },
            // Centred on the end's pixel.
            end: { left: TRACK_HEADER_WIDTH + ticksToPx(endAt, pps) - 4 },
            start: { left: TRACK_HEADER_WIDTH + ticksToPx(startAt, pps) - 4 },
          },
    [endAt, pps, startAt]
  );

  if (!shown || !styles) {
    return null;
  }
  return (
    <>
      <Box
        bg="orange.solid/20"
        bottom="0"
        data-testid="timeline-in-out"
        pointerEvents="none"
        position="absolute"
        style={styles.band}
        top="0"
      />
      {(['start', 'end'] as const).map((edge) => (
        <Box
          key={edge}
          aria-label={t(`widgets.timeline.marks.${edge === 'start' ? 'in' : 'out'}`)}
          aria-valuemin={0}
          aria-valuenow={shown[edge]}
          aria-valuetext={formatTimecode(shown[edge], fps)}
          bottom="0"
          css={MARK_HANDLE_CSS}
          cursor="ew-resize"
          data-edge={edge}
          position="absolute"
          role="slider"
          style={styles[edge]}
          tabIndex={0}
          top="0"
          touchAction="none"
          w="8px"
          onKeyDown={handleKeyDown}
          onLostPointerCapture={cancelDrag}
          onPointerCancel={cancelDrag}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
        />
      ))}
    </>
  );
};

/** In to out down across every lane; under the playhead and the sticky track headers. */
const InOutTint = () => {
  const shown = useShownInOut();
  const pps = useTimeline((state) => state.pps);
  const style = useMemo(
    () =>
      shown && {
        left: TRACK_HEADER_WIDTH + ticksToPx(shown.start, pps),
        width: ticksToPx(shown.end - shown.start, pps),
      },
    [pps, shown]
  );

  return style ? (
    <Box
      bg="orange.solid/10"
      borderColor="orange.solid"
      borderInlineWidth="1px"
      bottom="0"
      data-testid="timeline-in-out-tint"
      pointerEvents="none"
      position="absolute"
      style={style}
      top="0"
    />
  ) : null;
};

/** Memoized: the ruler re-renders with the playhead, every frame while playing, and its labels need not. */
const RulerLabels = memo(
  ({ count, fps, label, pps }: { count: number; fps: FrameRate | null; label: number; pps: number }) =>
    Array.from({ length: count }, (_, index) => (
      <span key={index} style={{ left: ticksToPx(index * label, pps) }}>
        {formatTimecode(index * label, fps)}
      </span>
    ))
);

const Playhead = () => {
  const playhead = useTimeline((state) => state.playhead);
  const pps = useTimeline((state) => state.pps);
  // Centred on the playhead's pixel; 2px wide so its dashes read over the selected clip's accent outline.
  const style = useMemo(() => ({ left: TRACK_HEADER_WIDTH + ticksToPx(playhead, pps) - 1 }), [playhead, pps]);

  return (
    <Box
      borderColor="yellow.solid"
      borderLeftStyle="dashed"
      borderLeftWidth="2px"
      bottom="0"
      data-testid="timeline-playhead"
      pointerEvents="none"
      position="absolute"
      style={style}
      top="0"
      w="0"
      zIndex="2"
    />
  );
};

const TrackRow = ({ track }: { track: Track }) => {
  const collapsed = useTimeline((state) => state.collapsedTrackIds.includes(track.id));
  const height = collapsed ? COLLAPSED_ROW_HEIGHT : ROW_HEIGHT;

  return (
    <Flex borderBottomWidth="1px" borderColor="border.subtle" h={`${height}px`} role="listitem">
      <TrackHeader collapsed={collapsed} track={track} />
      <TrackLane collapsed={collapsed} track={track} />
    </Flex>
  );
};

const TrackLane = ({ collapsed, track }: { collapsed: boolean; track: Track }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  // A clip dragged to another track stays rendered here, offset, so the drag is not lost to a remount.
  const clips = useTimeline((state) => state.document.clips.filter((clip) => clip.trackId === track.id));
  const regions = useTimeline((state) => state.document.regions.filter((region) => region.trackId === track.id));
  const menu = useContextMenu();
  const { release: releaseMenu, value: shownAnchor } = useExitRetainedValue(menu.anchor);
  const [menuAt, setMenuAt] = useState(0);
  const newRegion = useNewRegion();
  const addRegion = useCallback(() => newRegion(track.id, menuAt), [menuAt, newRegion, track.id]);
  const openMenu = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      // Clips and regions open their own menus; an empty spot of a video lane offers a region there.
      if (event.target !== event.currentTarget || track.kind !== 'video') {
        return;
      }
      event.preventDefault();
      const left = event.currentTarget.getBoundingClientRect().left;
      setMenuAt(pxToTicks(Math.max(0, event.clientX - left), store.getSnapshot().pps));
      menu.open(getContextMenuPoint(event));
    },
    [menu, store, track.kind]
  );
  const transitions = useTimeline((state) =>
    state.document.transitions
      .filter(
        (transition): transition is Transition & { type: BlendingType | 'generate' } =>
          isBlending(transition) || transition.type === 'generate'
      )
      .filter(
        (transition) => state.document.clips.find((clip) => clip.id === transition.fromClipId)?.trackId === track.id
      )
  );
  // Later clips draw over earlier ones, so the clip a transition blends into sits on top of the overlap.
  const layers = new Map([...clips].sort((a, b) => a.start - b.start).map((clip, index) => [clip.id, index]));
  const data = useMemo<TimelineLaneDropData>(() => ({ kind: 'timeline-lane', trackId: track.id }), [track.id]);
  const { isOver, setNodeRef } = useGalleryItemDroppable(acceptsTimelineDrag, {
    data,
    id: `timeline-lane:${track.id}`,
  });
  const isRange = useTimeline((state) => state.tool === 'range');
  const { begin, cancel, move, release } = useMarkDrag();
  const seek = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      // The clip menu is portalled from inside the lane; its clicks bubble here through React.
      if (event.button !== 0 || !event.currentTarget.contains(event.target as Node)) {
        return;
      }
      store.select(null);
      const left = event.currentTarget.getBoundingClientRect().left;
      store.setPlayhead(pxToTicks(event.clientX - left, store.getSnapshot().pps));
      begin(event);
    },
    [begin, store]
  );

  return (
    <Box
      ref={setNodeRef}
      bg={isOver ? 'accent.subtle' : undefined}
      cursor={isRange ? 'crosshair' : undefined}
      data-off={track.off || undefined}
      data-timeline-lane={track.id}
      data-track-kind={track.kind}
      flex="1"
      isolation="isolate"
      opacity={track.off ? 0.4 : 1}
      position="relative"
      // A press focuses the lane, so Escape reaches the timeline during its drag.
      tabIndex={-1}
      touchAction={isRange ? 'none' : undefined}
      userSelect="none"
      onContextMenu={openMenu}
      onLostPointerCapture={cancel}
      onPointerCancel={cancel}
      onPointerDown={seek}
      onPointerMove={move}
      onPointerUp={release}
    >
      {clips.map((clip) => (
        <TimelineClip
          key={clip.id}
          clip={clip}
          collapsed={collapsed}
          layer={layers.get(clip.id) ?? 0}
          locked={track.locked}
          trackName={track.name}
        />
      ))}
      {transitions.map((transition) => (
        <TimelineTransition key={transition.id} layer={clips.length} transition={transition} />
      ))}
      <TimelineSpan trackId={track.id} />
      {regions.map((region) => (
        <TimelineRegion
          key={region.id}
          collapsed={collapsed}
          locked={track.locked}
          region={region}
          trackName={track.name}
        />
      ))}
      {shownAnchor ? (
        <AnchoredMenu
          anchor={shownAnchor}
          isOpen={menu.anchor !== null}
          onClose={menu.close}
          onExitComplete={releaseMenu}
        >
          <MenuActionItem
            icon={SparklesIcon}
            label={t('widgets.timeline.region.new')}
            value="newRegion"
            onSelect={addRegion}
          />
        </AnchoredMenu>
      ) : null}
    </Box>
  );
};

const NEW_TRACK_DROP: TimelineLaneDropData = { kind: 'timeline-lane', trackId: null };

const NewTrackDropZone = () => {
  const { t } = useTranslation();
  const { acceptsActiveDrag, isOver, setNodeRef } = useGalleryItemDroppable(acceptsTimelineDrag, {
    data: NEW_TRACK_DROP,
    id: 'timeline-new-track',
  });
  const isEmpty = useTimeline((state) => state.document.clips.length === 0 && state.document.regions.length === 0);

  return (
    <Flex ref={setNodeRef} bg={isOver ? 'accent.subtle' : undefined} data-testid="timeline-new-track" h="14">
      <Text
        alignSelf="center"
        color="fg.subtle"
        fontSize="sm"
        left="0"
        position="sticky"
        px="3"
        visibility={acceptsActiveDrag || isEmpty ? 'visible' : 'hidden'}
      >
        {isEmpty && !acceptsActiveDrag ? t('widgets.timeline.empty') : t('widgets.timeline.newTrackDrop')}
      </Text>
    </Flex>
  );
};
