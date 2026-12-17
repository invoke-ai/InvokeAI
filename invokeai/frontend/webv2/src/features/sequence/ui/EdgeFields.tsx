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
/** What a field edits: one edge of the span over a clip, or of a region; `id` is the clip's or the region's. */
type Target = { kind: 'selection' | 'region'; id: string; edge: Edge };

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
    ? { end: span.end, kind: 'selection' as const, start: span.start }
    : region && { end: region.start + region.duration, kind: 'region' as const, start: region.start };
  const targetId = span?.itemId ?? region?.id;
  const kind = edges?.kind;
  const targets = useMemo(
    () =>
      targetId === undefined || kind === undefined
        ? null
        : { end: { edge: 'end', id: targetId, kind }, start: { edge: 'start', id: targetId, kind } },
    [kind, targetId]
  ) satisfies Record<Edge, Target> | null;

  // Applied to what the field showed when the typing began; a span since moved to another clip takes nothing.
  const commit = useCallback(
    ({ edge, id, kind }: Target, at: number) => {
      const { document, span: current } = store.getSnapshot();
      if (kind === 'region') {
        edit((doc) => setRegionEdge(doc, id, edge, at));
      } else if (current?.itemId === id) {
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
          targets &&
          (['start', 'end'] as const).map((edge) => (
            <TimecodeField
              key={edge}
              fps={fps}
              label={t(`widgets.timeline.edges.${edges.kind}.${edge}`)}
              // The start field ends at its edge and the end field begins at its own, so the two never cover each
              // other; near time zero the start field stays in view instead.
              left={edge === 'start' ? Math.max(0, ticksToPx(edges.start, pps) - FIELD_PX) : ticksToPx(edges.end, pps)}
              target={targets[edge]}
              ticks={edges[edge]}
              onCommit={commit}
            />
          ))}
      </Box>
    </Flex>
  );
};

/** What a field showed, and would commit to, when typing began. */
type Typing<T> = {
  fps: FrameRate;
  loads: number;
  onCommit: (target: T, at: number) => void;
  shown: string;
  target: T;
};

/** Commits typed text that differs from what the field showed when typing began; false when it is no timecode. */
const commitTyped = <T,>(typing: Typing<T> | null, text: string) => {
  const at = typing && text !== typing.shown ? parseTimecode(text, typing.fps) : null;
  if (typing && at !== null) {
    typing.onCommit(typing.target, at);
  }
};

/**
 * A timecode applied on Enter, on blur, or when the field goes (selection moved on) to what the field showed when
 * typing began; `left` places it absolutely.
 */
export const TimecodeField = <T,>({
  disabled,
  fps,
  label,
  left,
  onCommit,
  target,
  ticks,
}: {
  disabled?: boolean;
  fps: FrameRate;
  label: string;
  left?: number;
  onCommit: (target: T, at: number) => void;
  target: T;
  ticks: number;
}) => {
  const store = useTimelineStore();
  const typing = useRef<Typing<T> | null>(null);
  const shown = formatTimecode(ticks, fps);
  const handleFocus = useCallback(() => {
    typing.current = { fps, loads: store.getSnapshot().loads, onCommit, shown, target };
  }, [fps, onCommit, shown, store, target]);
  // The input is keyed by its value, so it also goes when the value or the selection changes under the typing; text
  // typed before a `load` was for the document it replaced.
  const inputRef = useCallback(
    (input: HTMLInputElement) => () => {
      const typed = typing.current;
      typing.current = null;
      commitTyped(typed && typed.loads === store.getSnapshot().loads ? typed : null, input.value);
    },
    [store]
  );
  const style = useMemo(() => (left === undefined ? undefined : { left }), [left]);
  const handleBlur = useCallback(
    (event: FocusEvent<HTMLInputElement>) => {
      const text = event.currentTarget.value;
      // Whatever the edit makes of it, the field shows the value as it now is.
      event.currentTarget.value = shown;
      const typed = typing.current;
      typing.current = null;
      commitTyped(typed && typed.loads === store.getSnapshot().loads ? typed : null, text);
    },
    [shown, store]
  );
  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      if (event.key === 'Escape') {
        event.stopPropagation();
        // Reverted, so the blur that follows changes nothing.
        typing.current = null;
        event.currentTarget.value = shown;
        event.currentTarget.blur();
      } else if (event.key === 'Enter') {
        event.currentTarget.blur();
      }
    },
    [shown]
  );

  return (
    <Input
      key={shown}
      ref={inputRef}
      aria-label={label}
      defaultValue={shown}
      disabled={disabled}
      fontVariantNumeric="tabular-nums"
      position={left === undefined ? undefined : 'absolute'}
      size="xs"
      style={style}
      top={left === undefined ? undefined : '1'}
      w={left === undefined ? 'full' : `${FIELD_PX}px`}
      onBlur={handleBlur}
      onFocus={handleFocus}
      onKeyDown={handleKeyDown}
    />
  );
};
