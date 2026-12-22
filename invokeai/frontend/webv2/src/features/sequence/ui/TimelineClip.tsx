import type { GalleryVideoAudioPeaks } from '@features/gallery';
import type { BlendingType, Clip } from '@features/sequence/core/document';
import type { ClipPreview, TimelineState } from '@features/sequence/core/timelineStore';
import type { KeyboardEvent, MouseEvent, PointerEvent } from 'react';

import { Box, chakra, HStack, Icon, Image, Menu, Portal, Text } from '@chakra-ui/react';
import { galleryVideoAudioPeaksOptions } from '@features/gallery/queries';
import { clipFrameTiles, type FrameTile } from '@features/sequence/core/clipFrames';
import { BLENDING_TYPES, CLIP_FRAMES_MODES, clipEnd } from '@features/sequence/core/document';
import {
  addTransition,
  defaultTransitionTicks,
  linkClips,
  roomAt,
  moveClip,
  removeClip,
  setClipAppearance,
  setInOut,
  splitClip,
  trimClip,
  unlinkClip,
  soundBlend,
} from '@features/sequence/core/edits';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import {
  adjacentTrackId,
  type ClipEdge,
  DRAG_THRESHOLD_PX,
  frameTicks,
  gesturePreview,
  partnerOf,
  spanBetween,
  trimRange,
  trimsWith,
} from '@features/sequence/core/timelineGesture';
import { formatTimecode, pxToTicks, ticksToPx } from '@features/sequence/core/timelineScale';
import { waveformColumns } from '@features/sequence/core/waveform';
import { getContextMenuPoint } from '@platform/react/contextMenuPoint';
import { useExitRetainedValue } from '@platform/react/useExitRetainedValue';
import { useMountEffect } from '@platform/react/useMountEffect';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { MenuActionItem, MenuContent, MenuHeadingGroup, useContextMenu } from '@platform/ui/Menu';
import { useQuery } from '@tanstack/react-query';
import {
  AudioLinesIcon,
  BlendIcon,
  BracketsIcon,
  EyeIcon,
  EyeOffIcon,
  FastForwardIcon,
  Link2Icon,
  Link2OffIcon,
  ScissorsIcon,
  SparklesIcon,
  Trash2Icon,
} from 'lucide-react';
import { useCallback, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { flushSync } from 'react-dom';
import { useTranslation } from 'react-i18next';

import { useExtendClip, useGenerateAfterClip, useGenerateTransition } from './regionActions';
import { useRegionRemovingEdit, useSoundtrackGenerate } from './regionGeneration';
import { ResizeReadout } from './ResizeReadout';
import { useClipFrameGrabber, useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';
import { TIMELINE_ITEM_ATTRIBUTE } from './timelineDnd';

const HANDLE_PX = 6;
/** An expanded lane's height less the clip's insets. */
export const FRAME_TILE_HEIGHT = 43;
/** How far past the viewport a waveform draws; its edges snap to multiples so scrolling redraws only past one. */
const WAVE_MARGIN_PX = 256;

interface Gesture {
  edge: ClipEdge;
  x0: number;
  y0: number;
  /** False until the pointer passes the drag threshold. */
  dragging: boolean;
}

const isPreviewed = (state: TimelineState, clip: Clip): ClipPreview | null => {
  const preview = state.preview;
  if (!preview) {
    return null;
  }
  if (preview.clipId === clip.id) {
    return preview;
  }
  if (!state.linkedSelection) {
    return null;
  }
  const dragged = state.document.clips.find((other) => other.id === preview.clipId);
  return dragged &&
    clip.linkId !== null &&
    dragged.linkId === clip.linkId &&
    (preview.edge === 'move' || trimsWith(dragged, clip, preview.edge))
    ? preview
    : null;
};

/** The clip as drawn: its preview while a gesture on it or its partner is in progress. */
const displayed = (state: TimelineState, clip: Clip) => {
  const preview = isPreviewed(state, clip);
  const { delta = 0, edge = 'move' } = preview ?? {};
  return {
    in: clip.source.in + (edge === 'in' ? delta : 0),
    out: clip.source.out + (edge === 'out' ? delta : 0),
    start: clip.start + (edge === 'out' ? 0 : delta),
  };
};

interface ClipFrames {
  frame: number;
  tilePx: number;
  tiles: FrameTile[];
}

const NO_FRAMES: ClipFrames = { frame: 1, tilePx: 0, tiles: [] };

const sameFrames = (a: ClipFrames, b: ClipFrames) =>
  a.frame === b.frame &&
  a.tilePx === b.tilePx &&
  a.tiles.length === b.tiles.length &&
  a.tiles.every((tile, index) => tile.at === b.tiles[index]!.at && tile.left === b.tiles[index]!.left);

/** The pictures a video clip draws where the viewport shows it. */
const clipFrames = (state: TimelineState, clip: Clip, collapsed: boolean): ClipFrames => {
  const mode = clip.frames ?? state.clipFrames;
  if (clip.source.stream !== 'video' || collapsed || mode === 'none') {
    return NO_FRAMES;
  }
  const { format } = state.document;
  const geometry = displayed(state, clip);
  const left = ticksToPx(geometry.start, state.pps);
  const frame = frameTicks(state.document);
  const tilePx = Math.round(FRAME_TILE_HEIGHT * (format ? format.width / format.height : 16 / 9));
  const tiles = clipFrameTiles(mode, {
    frame,
    in: geometry.in,
    out: geometry.out,
    pps: state.pps,
    tilePx,
    visibleLeft: state.viewport.left - left,
    visibleRight: state.viewport.left + state.viewport.width - left,
    widthPx: ticksToPx(geometry.out - geometry.in, state.pps),
  });
  return { frame, tilePx, tiles };
};

interface WaveWindow {
  /** The clip-relative CSS px range drawn. */
  fromPx: number;
  toPx: number;
  in: number;
  length: number;
  pps: number;
}

/** The part of an audio clip its waveform covers: the visible part plus a margin, never the whole of a long clip. */
const waveWindow = (state: TimelineState, clip: Clip, collapsed: boolean): WaveWindow | null => {
  if (clip.source.stream !== 'audio' || collapsed) {
    return null;
  }
  const geometry = displayed(state, clip);
  const left = ticksToPx(geometry.start, state.pps);
  const { viewport } = state;
  const fromPx = Math.max(0, (Math.floor((viewport.left - left) / WAVE_MARGIN_PX) - 1) * WAVE_MARGIN_PX);
  const toPx = Math.min(
    ticksToPx(geometry.out - geometry.in, state.pps),
    (Math.ceil((viewport.left + viewport.width - left) / WAVE_MARGIN_PX) + 1) * WAVE_MARGIN_PX
  );
  return toPx > fromPx ? { fromPx, in: geometry.in, length: geometry.out - geometry.in, pps: state.pps, toPx } : null;
};

const CLIP_CSS = {
  '&[data-selected]': { outline: '2px solid {colors.accent.solid}', outlineOffset: '1px' },
  '&[data-partner-selected]': { outline: '2px dashed {colors.accent.solid}', outlineOffset: '1px' },
  '&:focus-visible': { outline: '2px solid {colors.accent.focusRing}', outlineOffset: '2px' },
  '& [data-handle]': { bg: 'fg', bottom: 0, opacity: 0.25, position: 'absolute', top: 0, w: `${HANDLE_PX}px` },
} as const;

export const TimelineClip = ({
  clip,
  collapsed,
  layer,
  locked,
  trackName,
}: {
  clip: Clip;
  collapsed: boolean;
  /** Stacking order: a later clip draws over the one it blends from. */
  layer: number;
  locked: boolean;
  trackName: string;
}) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const pps = useTimeline((state) => state.pps);
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const geometry = useTimeline((state) => displayed(state, clip));
  const frames = useTimeline((state) => clipFrames(state, clip, collapsed), sameFrames);
  const wave = useTimeline((state) => waveWindow(state, clip, collapsed));
  // Asked for once the clip's waveform is on screen; every clip of a video shares one read.
  const { data: peaks } = useQuery(
    galleryVideoAudioPeaksOptions(captureAccountScope(), clip.source.videoName, wave !== null)
  );
  const drawsWave = wave !== null && peaks !== undefined;
  // A blended edge fades as its transition does, whatever the clip's own fade.
  // shortcut: drawn as a linear ramp over the blend; the render's is a qsin curve, and a dip's covers its second half.
  const blend = useTimeline((state) => soundBlend(state.document, clip), Object.is);
  // A gesture in progress shows only pictures already grabbed, so a drag does not queue a grab per pointer move.
  const isPreviewing = useTimeline((state) => isPreviewed(state, clip) !== null);
  const isSelected = useTimeline((state) => state.selectedId === clip.id);
  // The edge this clip's own trim drags, not its partner's.
  const trimmedEdge = useTimeline((state) =>
    state.preview?.clipId === clip.id && state.preview.edge !== 'move' ? state.preview.edge : null
  );
  const isPartnerSelected = useTimeline(
    (state) =>
      state.linkedSelection &&
      clip.linkId !== null &&
      state.document.clips.some(
        (other) => other.id !== clip.id && other.id === state.selectedId && other.linkId === clip.linkId
      )
  );
  const gesture = useRef<Gesture | null>(null);
  // Where a range-tool drag over this clip began, in timeline ticks.
  const rangeAnchor = useRef<number | null>(null);
  // How far a clip dragged over another lane is drawn from its own.
  const [laneOffset, setLaneOffset] = useState(0);
  const menu = useContextMenu();
  const { release: releaseMenu, value: shownAnchor } = useExitRetainedValue(menu.anchor);

  const left = ticksToPx(geometry.start, pps);
  const width = Math.max(2, ticksToPx(geometry.out - geometry.in, pps) - 1);
  const style = useMemo(
    () => ({ left, transform: laneOffset ? `translateY(${laneOffset}px)` : undefined, width, zIndex: layer }),
    [laneOffset, layer, left, width]
  );
  const name = clip.source.videoName;

  const handlePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      // The span's menu is portalled out of the clip but still bubbles here through React.
      if (event.button !== 0 || !event.currentTarget.contains(event.target as Node)) {
        return;
      }
      event.stopPropagation();
      const state = store.getSnapshot();
      store.select(clip.id);
      const rect = event.currentTarget.getBoundingClientRect();
      const laneLeft = rect.left - ticksToPx(clip.start, state.pps);
      if (state.tool === 'split') {
        edit((doc) => splitClip(doc, clip.id, pxToTicks(event.clientX - laneLeft, state.pps)));
        return;
      }
      if (state.tool === 'range') {
        if (clip.source.stream === 'video') {
          event.currentTarget.setPointerCapture(event.pointerId);
          rangeAnchor.current = pxToTicks(event.clientX - laneLeft, state.pps);
        }
        return;
      }
      const edge =
        event.clientX - rect.left < HANDLE_PX ? 'in' : rect.right - event.clientX < HANDLE_PX ? 'out' : 'move';
      event.currentTarget.setPointerCapture(event.pointerId);
      gesture.current = { dragging: false, edge, x0: event.clientX, y0: event.clientY };
    },
    [clip.id, clip.source.stream, clip.start, edit, store]
  );

  const endGesture = useCallback(() => {
    gesture.current = null;
    rangeAnchor.current = null;
    setLaneOffset(0);
    store.setPreview(null);
  }, [store]);

  const handlePointerMove = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      const anchor = rangeAnchor.current;
      if (anchor !== null) {
        const state = store.getSnapshot();
        const laneLeft = event.currentTarget.getBoundingClientRect().left - ticksToPx(clip.start, state.pps);
        store.setSpan(
          spanBetween(
            state.document,
            { end: clipEnd(clip), id: clip.id, start: clip.start },
            anchor,
            pxToTicks(event.clientX - laneLeft, state.pps)
          )
        );
        return;
      }
      const current = gesture.current;
      const dx = event.clientX - (current?.x0 ?? 0);
      if (!current || (!current.dragging && Math.hypot(dx, event.clientY - current.y0) < DRAG_THRESHOLD_PX)) {
        return;
      }
      current.dragging = true;
      let laneTrackId: string | null = null;
      let offset = 0;
      if (current.edge === 'move') {
        // The dragged clip stays in its own lane's subtree and may paint above the target lane: look through it
        // only, so a ruler or header covering a lane still blocks the drop.
        const clipElement = event.currentTarget;
        const lane = clipElement.ownerDocument
          .elementsFromPoint(event.clientX, event.clientY)
          .find((element) => !clipElement.contains(element))
          ?.closest<HTMLElement>('[data-timeline-lane]');
        const ownLane = event.currentTarget.parentElement;
        if (lane && ownLane && lane.dataset.trackKind === clip.source.stream && lane.dataset.timelineLane) {
          laneTrackId = lane.dataset.timelineLane;
          offset = lane.getBoundingClientRect().top - ownLane.getBoundingClientRect().top;
        }
      }
      setLaneOffset(offset);
      store.setPreview(gesturePreview(store.getSnapshot(), { clipId: clip.id, edge: current.edge }, dx, laneTrackId));
    },
    [clip, store]
  );

  const handlePointerUp = useCallback(() => {
    const preview = store.getSnapshot().preview;
    endGesture();
    if (!preview || preview.clipId !== clip.id || (preview.delta === 0 && preview.trackId === clip.trackId)) {
      return;
    }
    const { delta, edge, trackId } = preview;
    const alone = !store.getSnapshot().linkedSelection;
    edit((doc) =>
      edge === 'move'
        ? moveClip(doc, clip.id, clip.start + delta, trackId, alone)
        : trimClip(doc, clip.id, edge, clip.source[edge] + delta, alone)
    );
  }, [clip, edit, endGesture, store]);

  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      if (event.target !== event.currentTarget || event.metaKey || event.ctrlKey) {
        return;
      }
      const { document, linkedSelection, mediaTicks } = store.getSnapshot();
      const alone = !linkedSelection;
      const frame = frameTicks(document);
      const step = event.key === 'ArrowLeft' ? -frame : event.key === 'ArrowRight' ? frame : 0;
      const vertical = event.key === 'ArrowUp' ? -1 : event.key === 'ArrowDown' ? 1 : 0;
      if (event.key === 'Escape' && gesture.current) {
        endGesture();
      } else if (event.key === 'Enter') {
        store.select(clip.id);
      } else if (step !== 0 && event.altKey) {
        const edge = event.shiftKey ? 'out' : 'in';
        const range = trimRange(document, clip, edge, mediaTicks, alone);
        const delta = Math.min(range.max, Math.max(range.min, step));
        // At the limit the key is still ours: unhandled, Alt+Left navigates the browser back.
        if (delta !== 0) {
          edit((doc) => trimClip(doc, clip.id, edge, clip.source[edge] + delta, alone));
        }
      } else if (step !== 0 && !event.shiftKey) {
        const partner = alone ? undefined : partnerOf(document.clips, clip);
        const start = Math.max(clip.start + step, clip.start - Math.min(clip.start, partner?.start ?? clip.start));
        edit((doc) => moveClip(doc, clip.id, start, undefined, alone));
      } else if (vertical !== 0 && event.altKey) {
        const trackId = adjacentTrackId(document, clip, vertical);
        const scroller = event.currentTarget.closest('[data-timeline-scroller]');
        if (trackId) {
          // The clip remounts in its new lane; keep keyboard focus on it.
          flushSync(() => edit((doc) => moveClip(doc, clip.id, clip.start, trackId, alone)));
          scroller?.querySelector<HTMLElement>(`[data-clip-id="${clip.id}"]`)?.focus();
        }
      } else {
        return;
      }
      event.preventDefault();
    },
    [clip, edit, endGesture, store]
  );

  const handleFocus = useCallback(() => store.select(clip.id), [clip.id, store]);

  const openMenu = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      event.preventDefault();
      store.select(clip.id);
      const target = event.currentTarget;
      menu.open({ ...getContextMenuPoint(event), restoreFocus: () => target.focus() });
    },
    [clip.id, menu, store]
  );

  return (
    <>
      <Box
        aria-label={t('widgets.timeline.clipLabel', {
          end: formatTimecode(geometry.start + geometry.out - geometry.in, fps),
          name,
          start: formatTimecode(geometry.start, fps),
          track: trackName,
        })}
        aria-pressed={isSelected}
        bg={clip.source.stream === 'video' ? 'blue.muted' : 'green.muted'}
        bottom={collapsed ? '0.5' : '1'}
        css={CLIP_CSS}
        cursor={locked ? 'not-allowed' : 'grab'}
        data-clip-id={clip.id}
        data-partner-selected={isPartnerSelected || undefined}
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
        onFocus={handleFocus}
        onKeyDown={handleKeyDown}
        onLostPointerCapture={endGesture}
        onPointerCancel={endGesture}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        {frames.tiles.map((tile) => (
          <ClipFrame
            key={`${tile.left}:${tile.at}:${isPreviewing}`}
            at={tile.at}
            frame={frames.frame}
            left={tile.left}
            request={!isPreviewing}
            tilePx={frames.tilePx}
            videoName={name}
          />
        ))}
        {drawsWave ? (
          <ClipWaveform
            fadeIn={blend.fadeIn ?? clip.fadeIn}
            fadeOut={blend.fadeOut ?? clip.fadeOut}
            gainDb={clip.gainDb}
            peaks={peaks}
            wave={wave}
          />
        ) : null}
        {clip.hideName && clip.linkId === null ? null : (
          <HStack
            bg={frames.tiles.length > 0 || drawsWave ? 'bg.panel/80' : undefined}
            gap="1"
            maxW="full"
            minW="0"
            mx="-1"
            position="relative"
            px="1"
            rounded="xs"
            w="fit-content"
          >
            {clip.linkId !== null ? <Icon as={Link2Icon} boxSize="3" color="fg.muted" flex="none" /> : null}
            {clip.hideName ? null : (
              <Text color="fg" fontSize={collapsed ? 'xs' : 'sm'} lineHeight={collapsed ? '1.2' : '1.6'} truncate>
                {name}
              </Text>
            )}
          </HStack>
        )}
        {collapsed ? null : (
          <>
            <Box data-handle="" left="0" cursor="ew-resize" />
            <Box data-handle="" right="0" cursor="ew-resize" />
          </>
        )}
      </Box>
      {trimmedEdge ? (
        <ResizeReadout
          edgePx={trimmedEdge === 'in' ? left : left + width}
          fps={fps}
          ticks={geometry.out - geometry.in}
        />
      ) : null}
      {shownAnchor ? (
        <ClipMenu
          anchor={shownAnchor}
          clip={clip}
          isOpen={menu.anchor !== null}
          onClose={menu.close}
          onExitComplete={releaseMenu}
        />
      ) : null}
    </>
  );
};

export const ClipFrame = ({
  at,
  frame,
  left,
  request,
  tilePx,
  videoName,
}: {
  at: number;
  frame: number;
  left: number;
  /** False shows the picture only once grabbed for another reason. */
  request: boolean;
  tilePx: number;
  videoName: string;
}) => {
  const grabber = useClipFrameGrabber();
  const peek = useCallback(() => grabber.peek(videoName, at), [at, grabber, videoName]);
  const url = useSyncExternalStore(grabber.subscribe, peek);
  useMountEffect(() => {
    const release = grabber.hold(videoName, at);
    const withdraw = request ? grabber.request(videoName, at, frame) : undefined;
    return () => {
      release();
      withdraw?.();
    };
  });
  const style = useMemo(() => ({ left, width: tilePx }), [left, tilePx]);

  return url ? (
    <Image
      alt=""
      draggable={false}
      fit="cover"
      h="full"
      pointerEvents="none"
      position="absolute"
      src={url}
      style={style}
      top="0"
    />
  ) : null;
};

// Browser zoom and moving to another screen change the pixel ratio; both resize the window.
const subscribeResize = (onChange: () => void) => {
  window.addEventListener('resize', onChange);
  return () => window.removeEventListener('resize', onChange);
};
const readDevicePixelRatio = () => window.devicePixelRatio || 1;
// Root data-theme and the light/dark class carry the theme.
const subscribeTheme = (onChange: () => void) => {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, { attributeFilter: ['class', 'data-theme'] });
  return () => observer.disconnect();
};
const readTheme = () => `${document.documentElement.dataset.theme ?? ''} ${document.documentElement.className}`;

const ClipWaveform = ({
  fadeIn,
  fadeOut,
  gainDb,
  peaks,
  wave,
}: {
  fadeIn: number | undefined;
  fadeOut: number | undefined;
  gainDb: number | undefined;
  peaks: GalleryVideoAudioPeaks;
  wave: WaveWindow;
}) => {
  const devicePixelRatio = useSyncExternalStore(subscribeResize, readDevicePixelRatio);
  const theme = useSyncExternalStore(subscribeTheme, readTheme);
  const draw = useCallback(
    (canvas: HTMLCanvasElement | null) => {
      const context = canvas?.getContext('2d');
      if (!canvas || !context) {
        return;
      }
      // Peaks are the loudest of all channels, so a source with more than two draws louder than the stereo render.
      const columns = waveformColumns(
        peaks.peaks,
        peaks.peaksPerSecond,
        { fadeIn, fadeOut, gainDb, in: wave.in, length: wave.length },
        { devicePixelRatio, fromPx: wave.fromPx, pps: wave.pps, toPx: wave.toPx }
      );
      canvas.width = columns.length;
      canvas.height = Math.round(FRAME_TILE_HEIGHT * devicePixelRatio);
      context.fillStyle = getComputedStyle(canvas).color;
      const middle = canvas.height / 2;
      // A centre line tells loaded silence from a waveform still loading or failed.
      const line = Math.max(1, Math.round(devicePixelRatio));
      context.fillRect(0, Math.round(middle - line / 2), canvas.width, line);
      columns.forEach((level, x) => context.fillRect(x, middle * (1 - level), 1, middle * level * 2));
    },
    [devicePixelRatio, fadeIn, fadeOut, gainDb, peaks, wave]
  );
  const style = useMemo(() => ({ left: wave.fromPx, width: wave.toPx - wave.fromPx }), [wave]);

  return (
    // The colour is read once per draw: a new canvas per theme repaints it; other inputs redraw through `draw`.
    <chakra.canvas
      key={theme}
      ref={draw}
      color="green.fg"
      data-waveform=""
      h="full"
      pointerEvents="none"
      position="absolute"
      style={style}
      top="0"
    />
  );
};

const ClipMenu = ({
  anchor,
  clip,
  isOpen,
  onClose,
  onExitComplete,
}: {
  anchor: { x: number; y: number };
  clip: Clip;
  isOpen: boolean;
  onClose: () => void;
  onExitComplete: () => void;
}) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const candidates = useTimeline((state) =>
    state.document.clips.filter(
      (other) =>
        other.source.stream !== clip.source.stream &&
        (clip.linkId === null || other.linkId !== clip.linkId) &&
        other.start < clipEnd(clip) &&
        clip.start < clipEnd(other)
    )
  );
  const canSplit = useTimeline((state) => clip.start < state.playhead && state.playhead < clipEnd(clip));
  const transitionBlocker = useTimeline((state) => {
    const next = state.document.clips.find((other) => other.trackId === clip.trackId && other.start === clipEnd(clip));
    if (!next) {
      if (state.document.regions.some((region) => region.trackId === clip.trackId && region.start === clipEnd(clip))) {
        return 'transitionNextIsRegion';
      }
      // A clip starting on another video track during or just after this one is usually the one meant.
      const elsewhere = state.document.clips.some(
        (other) =>
          other.source.stream === 'video' &&
          other.trackId !== clip.trackId &&
          other.start > clip.start &&
          other.start <= clipEnd(clip) + TICKS_PER_SECOND
      );
      return elsewhere ? 'transitionNextOnOtherTrack' : 'transitionNeedsNext';
    }
    if (
      state.document.transitions.some(
        (transition) => transition.fromClipId === clip.id || transition.toClipId === next.id
      )
    ) {
      return 'transitionTaken';
    }
    return defaultTransitionTicks(state.document, clip, next) > 0 ? null : 'transitionTooShort';
  });
  const trackNames = useTimeline((state) =>
    Object.fromEntries(state.document.tracks.map((track) => [track.id, track.name]))
  );
  const positioning = useMemo(
    () => ({
      getAnchorRect: () => ({ height: 1, width: 1, x: anchor.x, y: anchor.y }),
      placement: 'bottom-start' as const,
    }),
    [anchor]
  );
  const handleOpenChange = useCallback(
    ({ open }: { open: boolean }) => {
      if (!open) {
        onClose();
      }
    },
    [onClose]
  );
  const split = useCallback(
    () => edit((doc) => splitClip(doc, clip.id, store.getSnapshot().playhead)),
    [clip.id, edit, store]
  );
  // Its bridges go with it; their runs still queued stop quietly.
  const removingEdit = useRegionRemovingEdit();
  const remove = useCallback(
    () => removingEdit((doc) => removeClip(doc, clip.id, !store.getSnapshot().linkedSelection)),
    [clip.id, removingEdit, store]
  );
  const markSelection = useCallback(
    () => edit((doc) => setInOut(doc, { end: clipEnd(clip), start: clip.start })),
    [clip, edit]
  );
  const hasRoomAfter = useTimeline((state) => roomAt(state.document, clip.trackId, clipEnd(clip)) > 0);
  const lockedTrack = useTimeline((state) => {
    const track = state.document.tracks.find((candidate) => candidate.id === clip.trackId);
    return track?.locked ? track.name : null;
  });
  const generateAfterClip = useGenerateAfterClip();
  const generateAfter = useCallback(() => void generateAfterClip(clip), [clip, generateAfterClip]);
  const extender = useExtendClip();
  const extendPlan = useTimeline((state) => extender.plan(state.document, clip));
  const extend = useCallback(() => void extender.run(clip), [clip, extender]);
  const soundtrack = useSoundtrackGenerate();
  const soundtrackBlocker = useTimeline((state) => soundtrack.blocker(state.document, clip));
  const generateSoundtrack = useCallback(() => void soundtrack.run(clip.id), [clip.id, soundtrack]);
  const doc = useTimeline((state) => state.document);
  const canUnlink = useMemo(() => clip.linkId === null || unlinkClip(doc, clip.id).ok, [clip, doc]);
  const unlink = useCallback(() => edit((doc) => unlinkClip(doc, clip.id)), [clip.id, edit]);
  const toggleName = useCallback(
    () => edit((doc) => setClipAppearance(doc, clip.id, { hideName: !clip.hideName })),
    [clip.hideName, clip.id, edit]
  );
  const defaultFrames = useTimeline((state) => state.clipFrames);
  const pickFrames = useCallback(
    ({ value }: { value: string }) => {
      const frames = CLIP_FRAMES_MODES.find((mode) => mode === value);
      edit((doc) => setClipAppearance(doc, clip.id, { frames }));
    },
    [clip.id, edit]
  );

  return (
    <Menu.Root
      lazyMount
      open={isOpen}
      positioning={positioning}
      unmountOnExit
      onExitComplete={onExitComplete}
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="12rem">
            <MenuActionItem
              icon={ScissorsIcon}
              label={t('widgets.timeline.clipMenu.split')}
              unavailableReason={canSplit ? undefined : t('widgets.timeline.clipMenu.splitNeedsPlayhead')}
              value="split"
              onSelect={split}
            />
            {clip.linkId !== null ? (
              <MenuActionItem
                icon={Link2OffIcon}
                label={t('widgets.timeline.clipMenu.unlink')}
                unavailableReason={canUnlink ? undefined : t('widgets.timeline.clipMenu.unlinkBlended')}
                value="unlink"
                onSelect={unlink}
              />
            ) : null}
            {clip.source.stream === 'video' ? (
              <MenuActionItem
                icon={SparklesIcon}
                label={t('widgets.timeline.clipMenu.generateAfter')}
                unavailableReason={
                  lockedTrack !== null
                    ? t('widgets.timeline.notices.locked', { track: lockedTrack })
                    : hasRoomAfter
                      ? undefined
                      : t('widgets.timeline.clipMenu.generateAfterNoRoom')
                }
                value="generateAfter"
                onSelect={generateAfter}
              />
            ) : null}
            {clip.source.stream === 'video' ? (
              <MenuActionItem
                icon={FastForwardIcon}
                label={t('widgets.timeline.clipMenu.extend')}
                unavailableReason={'reason' in extendPlan ? extendPlan.reason : undefined}
                value="extend"
                onSelect={extend}
              />
            ) : null}
            {clip.source.stream === 'video' ? (
              <MenuActionItem
                icon={AudioLinesIcon}
                label={t('widgets.timeline.clipMenu.generateSoundtrack')}
                unavailableReason={soundtrackBlocker ?? undefined}
                value="generateSoundtrack"
                onSelect={generateSoundtrack}
              />
            ) : null}
            {clip.source.stream === 'video' ? (
              <MenuHeadingGroup label={t('widgets.timeline.clipMenu.addTransition')}>
                {BLENDING_TYPES.map((type) => (
                  <AddTransitionItem
                    key={type}
                    clipId={clip.id}
                    type={type}
                    unavailableReason={
                      transitionBlocker ? t(`widgets.timeline.clipMenu.${transitionBlocker}`) : undefined
                    }
                  />
                ))}
                <GenerateTransitionItem
                  clipId={clip.id}
                  unavailableReason={
                    transitionBlocker ? t(`widgets.timeline.clipMenu.${transitionBlocker}`) : undefined
                  }
                />
              </MenuHeadingGroup>
            ) : null}
            {clip.source.stream === 'video' ? (
              <MenuHeadingGroup label={t('widgets.timeline.clipFrames.label')}>
                <Menu.RadioItemGroup value={clip.frames ?? 'default'} onValueChange={pickFrames}>
                  <Menu.RadioItem value="default">
                    <Menu.ItemIndicator />
                    <Menu.ItemText>
                      {t('widgets.timeline.clipFrames.timelineDefault', {
                        mode: t(`widgets.timeline.clipFrames.${defaultFrames}`),
                      })}
                    </Menu.ItemText>
                  </Menu.RadioItem>
                  {CLIP_FRAMES_MODES.map((mode) => (
                    <Menu.RadioItem key={mode} value={mode}>
                      <Menu.ItemIndicator />
                      <Menu.ItemText>{t(`widgets.timeline.clipFrames.${mode}`)}</Menu.ItemText>
                    </Menu.RadioItem>
                  ))}
                </Menu.RadioItemGroup>
              </MenuHeadingGroup>
            ) : null}
            <MenuActionItem
              icon={BracketsIcon}
              label={t('widgets.timeline.markSelection')}
              value="markSelection"
              onSelect={markSelection}
            />
            <MenuActionItem
              icon={clip.hideName ? EyeIcon : EyeOffIcon}
              label={t(clip.hideName ? 'widgets.timeline.clipMenu.showName' : 'widgets.timeline.clipMenu.hideName')}
              value="toggleName"
              onSelect={toggleName}
            />
            {candidates.map((other) => (
              <LinkMenuItem key={other.id} clipId={clip.id} other={other} trackName={trackNames[other.trackId] ?? ''} />
            ))}
            <Menu.Separator />
            <MenuActionItem
              icon={Trash2Icon}
              label={t('widgets.timeline.clipMenu.delete')}
              tone="danger"
              value="delete"
              onSelect={remove}
            />
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

const LinkMenuItem = ({ clipId, other, trackName }: { clipId: string; other: Clip; trackName: string }) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const link = useCallback(() => edit((doc) => linkClips(doc, clipId, other.id)), [clipId, edit, other.id]);

  return (
    <MenuActionItem
      icon={Link2Icon}
      label={t('widgets.timeline.clipMenu.linkWith', { name: other.source.videoName, track: trackName })}
      value={`link:${other.id}`}
      onSelect={link}
    />
  );
};

const AddTransitionItem = ({
  clipId,
  type,
  unavailableReason,
}: {
  clipId: string;
  type: BlendingType;
  unavailableReason: string | undefined;
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  // shortcut: always the default duration; take one from a duration field here once users need to set it.
  const add = useCallback(() => edit((doc) => addTransition(doc, clipId, type)), [clipId, edit, type]);

  return (
    <MenuActionItem
      icon={BlendIcon}
      label={t(`widgets.timeline.transitionTypes.${type}`)}
      unavailableReason={unavailableReason}
      value={`transition:${type}`}
      onSelect={add}
    />
  );
};

const GenerateTransitionItem = ({ clipId, unavailableReason }: { clipId: string; unavailableReason?: string }) => {
  const { t } = useTranslation();
  const { blocker, run } = useGenerateTransition();
  const doc = useTimeline((state) => state.document, Object.is);
  // A dry run of the edit: only when the document changes, not on every timeline update while the menu is open.
  const generateBlocker = useMemo(
    () => (unavailableReason ? null : blocker(doc, { clipId })),
    [blocker, clipId, doc, unavailableReason]
  );
  const generate = useCallback(() => void run({ clipId }), [clipId, run]);

  return (
    <MenuActionItem
      icon={SparklesIcon}
      label={t('widgets.timeline.transitionTypes.generate')}
      unavailableReason={unavailableReason ?? generateBlocker ?? undefined}
      value="transition:generate"
      onSelect={generate}
    />
  );
};
