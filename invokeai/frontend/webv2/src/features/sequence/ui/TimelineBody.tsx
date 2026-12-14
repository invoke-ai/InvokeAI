import type { Track } from '@features/sequence/core/document';
import type { KeyboardEvent, PointerEvent } from 'react';

import { Box, Flex, Text } from '@chakra-ui/react';
import { useGalleryItemDroppable } from '@features/gallery/utility';
import { clipEnd } from '@features/sequence/core/document';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { frameTicks } from '@features/sequence/core/timelineGesture';
import { formatTimecode, pxToTicks, rulerSteps, ticksToPx } from '@features/sequence/core/timelineScale';
import { useCallback, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import { TimelineClip } from './TimelineClip';
import { useTimeline, useTimelineStore } from './TimelineContext';
import { acceptsTimelineDrag, TIMELINE_ORIGIN_ATTRIBUTE, type TimelineLaneDropData } from './timelineDnd';
import { TIMELINE_SCROLLER_ATTRIBUTE, TRACK_HEADER_WIDTH } from './TimelineToolbar';
import { TrackHeader } from './TrackHeader';

const RULER_HEIGHT = 24;
export const ROW_HEIGHT = 52;
export const COLLAPSED_ROW_HEIGHT = 24;
/** Room after the last clip to drop or drag into. */
const TAIL_TICKS = 30 * TICKS_PER_SECOND;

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

export const TimelineBody = () => {
  const { t } = useTranslation();
  const tracks = useTimeline((state) => state.document.tracks);
  const end = useTimeline((state) => state.document.clips.reduce((latest, clip) => Math.max(latest, clipEnd(clip)), 0));
  const pps = useTimeline((state) => state.pps);
  const contentWidth = ticksToPx(end + TAIL_TICKS, pps);
  const contentStyle = useMemo(() => ({ width: TRACK_HEADER_WIDTH + contentWidth }), [contentWidth]);

  return (
    <Box {...{ [TIMELINE_SCROLLER_ATTRIBUTE]: '' }} flex="1" minH="0" overflow="auto" position="relative">
      <Box minH="full" position="relative" style={contentStyle}>
        <Ruler />
        <Box aria-label={t('widgets.timeline.tracks')} role="list">
          {tracks.map((track) => (
            <TrackRow key={track.id} track={track} />
          ))}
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
  const end = useTimeline((state) => state.document.clips.reduce((latest, clip) => Math.max(latest, clipEnd(clip)), 0));
  const { label, minor } = rulerSteps(pps, fps);
  const labelCount = Math.floor((end + TAIL_TICKS) / label) + 1;
  const background = useMemo(
    () => ({
      background: `${tickGradient(ticksToPx(label, pps), 10)}, ${tickGradient(ticksToPx(minor, pps), 4)}`,
    }),
    [label, minor, pps]
  );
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
      dragging.current = true;
      event.currentTarget.setPointerCapture(event.pointerId);
      seek(event);
    },
    [seek]
  );
  const handlePointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (dragging.current) {
        seek(event);
      }
    },
    [seek]
  );
  const handlePointerUp = useCallback(() => {
    dragging.current = false;
  }, []);
  const playhead = useTimeline((state) => state.playhead);
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      const state = store.getSnapshot();
      const step = event.shiftKey ? TICKS_PER_SECOND : frameTicks(state.document);
      const next = {
        ArrowLeft: state.playhead - step,
        ArrowRight: state.playhead + step,
        End: end,
        Home: 0,
      }[event.key];
      if (next !== undefined && !event.altKey && !event.metaKey && !event.ctrlKey) {
        event.preventDefault();
        store.setPlayhead(next);
      }
    },
    [end, store]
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
        aria-valuemax={end}
        aria-valuemin={0}
        aria-valuenow={playhead}
        aria-valuetext={formatTimecode(playhead, fps)}
        css={RULER_LABEL_CSS}
        cursor="text"
        flex="1"
        position="relative"
        role="slider"
        style={background}
        tabIndex={0}
        onKeyDown={handleKeyDown}
        onPointerCancel={handlePointerUp}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        {Array.from({ length: labelCount }, (_, index) => (
          <span key={index} style={{ left: ticksToPx(index * label, pps) }}>
            {formatTimecode(index * label, fps)}
          </span>
        ))}
      </Box>
    </Flex>
  );
};

const Playhead = () => {
  const playhead = useTimeline((state) => state.playhead);
  const pps = useTimeline((state) => state.pps);
  const style = useMemo(() => ({ left: TRACK_HEADER_WIDTH + ticksToPx(playhead, pps) }), [playhead, pps]);

  return (
    <Box
      bg="accent.solid"
      bottom="0"
      data-testid="timeline-playhead"
      pointerEvents="none"
      position="absolute"
      style={style}
      top="0"
      w="1px"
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
  const store = useTimelineStore();
  // A clip dragged to another track stays rendered here, offset, so the drag is not lost to a remount.
  const clips = useTimeline((state) => state.document.clips.filter((clip) => clip.trackId === track.id));
  const data = useMemo<TimelineLaneDropData>(() => ({ kind: 'timeline-lane', trackId: track.id }), [track.id]);
  const { isOver, setNodeRef } = useGalleryItemDroppable(acceptsTimelineDrag, {
    data,
    id: `timeline-lane:${track.id}`,
  });
  const deselect = useCallback(() => store.select(null), [store]);

  return (
    <Box
      ref={setNodeRef}
      bg={isOver ? 'accent.subtle' : undefined}
      data-off={track.off || undefined}
      data-timeline-lane={track.id}
      data-track-kind={track.kind}
      flex="1"
      opacity={track.off ? 0.4 : 1}
      position="relative"
      onPointerDown={deselect}
    >
      {clips.map((clip) => (
        <TimelineClip key={clip.id} clip={clip} collapsed={collapsed} locked={track.locked} trackName={track.name} />
      ))}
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
  const isEmpty = useTimeline((state) => state.document.clips.length === 0);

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
