import type { FrameRate } from '@features/sequence/core/ticks';
import type { FocusEvent, KeyboardEvent } from 'react';

import { Box, Flex, Input } from '@chakra-ui/react';
import { setRegionEdge } from '@features/sequence/core/edits';
import { moveSpanEdge } from '@features/sequence/core/timelineGesture';
import { formatTimecode, parseTimecode, ticksToPx } from '@features/sequence/core/timelineScale';
import { useCallback, useMemo, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';
import { TRACK_HEADER_WIDTH } from './TimelineToolbar';

type Edge = 'start' | 'end';
/** What a field edits: the span over a clip, or a region; `id` is the clip's or the region's. */
type Target = { kind: 'selection' | 'region'; id: string };

const FIELD_PX = 88;

/** The exact start and end of the range span, else of the selected region, as fields at its edges. */
export const EdgeFields = ({ top }: { top: number }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const pps = useTimeline((state) => state.pps);
  const span = useTimeline((state) => state.span, Object.is);
  const region = useTimeline(
    (state) => state.document.regions.find((candidate) => candidate.id === state.selectedId),
    Object.is
  );
  const edges = span
    ? { end: span.end, start: span.start, target: { id: span.itemId, kind: 'selection' as const } }
    : region && {
        end: region.start + region.duration,
        start: region.start,
        target: { id: region.id, kind: 'region' as const },
      };

  // Applied to what the field showed when the typing began; a span since moved to another clip takes nothing.
  const commit = useCallback(
    (target: Target, edge: Edge, at: number) => {
      const { document, span: current } = store.getSnapshot();
      if (target.kind === 'region') {
        edit((doc) => setRegionEdge(doc, target.id, edge, at));
      } else if (current?.itemId === target.id) {
        store.setSpan(moveSpanEdge(document, current, edge, at));
      }
    },
    [edit, store]
  );

  // Where there are regions the row stays, so selecting one does not move it from under a double-click.
  const hasRegions = useTimeline((state) => state.document.regions.length > 0);
  if (!fps || !(edges || hasRegions)) {
    return null;
  }
  return (
    <Flex bg="bg.panel" h="8" position="sticky" top={`${top}px`} zIndex="3">
      <Box bg="bg.panel" flex="none" left="0" position="sticky" w={`${TRACK_HEADER_WIDTH}px`} zIndex="1" />
      <Box flex="1" position="relative">
        {edges &&
          (['start', 'end'] as const).map((edge) => (
            <TimecodeField
              key={edge}
              edge={edge}
              fps={fps}
              label={t(`widgets.timeline.edges.${edges.target.kind}.${edge}`)}
              left={ticksToPx(edges[edge], pps)}
              target={edges.target}
              ticks={edges[edge]}
              onCommit={commit}
            />
          ))}
      </Box>
    </Flex>
  );
};

const TimecodeField = ({
  edge,
  fps,
  label,
  left,
  onCommit,
  target,
  ticks,
}: {
  edge: Edge;
  fps: FrameRate;
  label: string;
  left: number;
  onCommit: (target: Target, edge: Edge, at: number) => void;
  target: Target;
  ticks: number;
}) => {
  const editing = useRef<Target | null>(null);
  const handleFocus = useCallback(() => {
    editing.current = target;
  }, [target]);
  const shown = formatTimecode(ticks, fps);
  // The start field ends at its edge and the end field begins at its own, so the two never cover each other; near
  // time zero the start field stays in view instead.
  const style = useMemo(() => ({ left: edge === 'start' ? Math.max(0, left - FIELD_PX) : left }), [edge, left]);
  const handleBlur = useCallback(
    (event: FocusEvent<HTMLInputElement>) => {
      const at = parseTimecode(event.currentTarget.value, fps);
      // Whatever the edit makes of it, the field shows the edge as it now is.
      event.currentTarget.value = shown;
      const typedFor = editing.current ?? target;
      editing.current = null;
      if (at !== null && !(at === ticks && typedFor.id === target.id)) {
        onCommit(typedFor, edge, at);
      }
    },
    [edge, fps, onCommit, shown, target, ticks]
  );
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        // Reverted, so the blur that follows changes nothing whatever is selected now.
        editing.current = target;
        event.currentTarget.value = shown;
        event.currentTarget.blur();
      } else if (event.key === 'Enter') {
        event.currentTarget.blur();
      }
    },
    [shown, target]
  );

  return (
    <Input
      key={shown}
      aria-label={label}
      defaultValue={shown}
      fontVariantNumeric="tabular-nums"
      position="absolute"
      size="xs"
      style={style}
      top="1"
      w={`${FIELD_PX}px`}
      onBlur={handleBlur}
      onFocus={handleFocus}
      onKeyDown={handleKeyDown}
    />
  );
};
