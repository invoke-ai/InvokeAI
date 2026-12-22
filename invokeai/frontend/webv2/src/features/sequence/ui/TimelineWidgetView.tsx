import type { SequenceDocument } from '@features/sequence/core/document';
import type { KeyboardEvent } from 'react';

import { Box, Flex } from '@chakra-ui/react';
import { type DragEndEvent, useDndMonitor } from '@dnd-kit/core';
import { type GalleryItem, galleryItems, type GalleryItemRef } from '@features/gallery';
import { galleryImageUrls, isGalleryItemDragData, isSingleGalleryImageDragData } from '@features/gallery/utility';
import { clipEnd } from '@features/sequence/core/document';
import {
  type PlacedVideo,
  placeVideos,
  markInOut,
  removeClip,
  removeRegion,
  removeTransition,
  setInOut,
  setKeyframe,
  splitClip,
} from '@features/sequence/core/edits';
import { lastFrame } from '@features/sequence/core/monitor';
import {
  createTimelineProjectSync,
  type MeasureMedia,
  type SequenceProjectPort,
} from '@features/sequence/core/projectSync';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { pxToTicks } from '@features/sequence/core/timelineScale';
import { createTimelineStore } from '@features/sequence/core/timelineStore';
import { flushWorkbenchDrafts } from '@platform/react/draftRegistry';
import { useMountEffect } from '@platform/react/useMountEffect';
import { EmptyState } from '@platform/ui/EmptyState';
import { ResizeHandle } from '@platform/ui/ResizeHandle';
import { toaster } from '@platform/ui/toaster';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { createClipFrameGrabber } from './clipFrameGrabber';
import { createMonitorPlayer } from './monitorPlayer';
import { useRegionRemovingEdit } from './regionGeneration';
import { RefusedInvokeClaim, RegionStaging } from './RegionStaging';
import { SequenceMonitor } from './SequenceMonitor';
import { useSequenceProject } from './SequenceProjectContext';
import { TimelineBody } from './TimelineBody';
import {
  ClipFrameGrabberProvider,
  closeTimelineSession,
  TimelineStoreProvider,
  useTimeline,
  useTimelineEdit,
  useTimelineStore,
} from './TimelineContext';
import {
  isTimelineLaneDropData,
  isTimelineRegionDropData,
  TIMELINE_ITEM_ATTRIBUTE,
  TIMELINE_ORIGIN_ATTRIBUTE,
} from './timelineDnd';
import { TimelineInspector } from './TimelineInspector';
import { TimelineToolbar } from './TimelineToolbar';

/** The slice of the widget runtime the timeline registers its rebindable keys with. */
export interface TimelineRuntimeApi {
  commands: { register(command: { id: string; title: string; handler: () => unknown }): () => void };
  hotkeys: {
    register(hotkey: {
      id: string;
      commandId: string;
      defaultKeys: string[];
      title: string;
      ignoreRepeat?: boolean;
    }): () => void;
  };
}

const TIMELINE_HOTKEYS = [
  { defaultKeys: ['mod+z'], id: 'timeline.undo', titleKey: 'widgets.timeline.commands.undo' },
  { defaultKeys: ['mod+shift+z', 'mod+y'], id: 'timeline.redo', titleKey: 'widgets.timeline.commands.redo' },
  // A held Delete removes one item, not every item that takes focus after it.
  {
    defaultKeys: ['delete', 'backspace'],
    id: 'timeline.deleteClip',
    ignoreRepeat: true,
    titleKey: 'widgets.timeline.commands.deleteClip',
  },
  { defaultKeys: ['s'], id: 'timeline.split', titleKey: 'widgets.timeline.commands.split' },
  { defaultKeys: ['r'], id: 'timeline.rangeTool', titleKey: 'widgets.timeline.commands.rangeTool' },
  // Held, Space plays or pauses once rather than flickering between them.
  {
    defaultKeys: ['space'],
    id: 'timeline.playPause',
    ignoreRepeat: true,
    titleKey: 'widgets.timeline.commands.playPause',
  },
  { defaultKeys: ['k'], id: 'timeline.pause', titleKey: 'widgets.timeline.commands.pause' },
  // A focused playhead keeps Home and End: they move it to the timeline's start and end.
  { defaultKeys: ['home'], id: 'timeline.goToStart', titleKey: 'widgets.timeline.commands.goToStart' },
  { defaultKeys: ['end'], id: 'timeline.goToEnd', titleKey: 'widgets.timeline.commands.goToEnd' },
  { defaultKeys: ['i'], id: 'timeline.markIn', titleKey: 'widgets.timeline.commands.markIn' },
  { defaultKeys: ['o'], id: 'timeline.markOut', titleKey: 'widgets.timeline.commands.markOut' },
  { defaultKeys: ['alt+x'], id: 'timeline.clearMarks', titleKey: 'widgets.timeline.commands.clearMarks' },
  { defaultKeys: ['shift+l'], id: 'timeline.toggleLoop', titleKey: 'widgets.timeline.commands.toggleLoop' },
] as const;

type TimelineCommandId = (typeof TIMELINE_HOTKEYS)[number]['id'];

/** Session keys by port: each project has its own, so a project switch remounts on that project's sequence. */
const sessionKeys = new WeakMap<object, number>();
let nextSessionKey = 0;
const sessionKeyFor = (owner: object): number => {
  if (!sessionKeys.has(owner)) {
    sessionKeys.set(owner, (nextSessionKey += 1));
  }
  return sessionKeys.get(owner)!;
};

const measureVideo: MeasureMedia = (videoName) =>
  galleryItems
    .resolve({ kind: 'video', name: videoName })
    .then((item) => (item.kind === 'video' ? Math.round(item.durationSeconds * TICKS_PER_SECOND) : null))
    .catch(() => null);

/** The monitor's default share of the widget's height, in percent. */
const MONITOR_DEFAULT_PCT = 45;
const MONITOR_MIN_PCT = 20;
const MONITOR_MAX_PCT = 75;

const videoUrl = (videoName: string) =>
  galleryItems
    .resolve({ kind: 'video', name: videoName })
    .then((item) => (item.kind === 'video' ? item.fullUrl : null));

/** The store lives as long as the view shows one project; the project holds the sequence itself. */
export const TimelineWidgetView = ({ runtime }: { runtime: TimelineRuntimeApi }) => {
  const port = useSequenceProject();
  return <TimelineSession key={sessionKeyFor(port)} port={port} runtime={runtime} />;
};

const TimelineSession = ({ port, runtime }: { port: SequenceProjectPort; runtime: TimelineRuntimeApi }) => {
  const [session] = useState(() => {
    const store = createTimelineStore();
    return { store, sync: createTimelineProjectSync(store, port, measureVideo) };
  });
  useMountEffect(() => {
    const stop = session.sync.start();
    // Before sync stops: this cleanup runs before its children's, and typing still in a draft is a timeline edit.
    return () => {
      flushWorkbenchDrafts();
      stop();
      closeTimelineSession(session.store);
    };
  });

  return (
    <TimelineStoreProvider value={session.store}>
      <TimelineContent runtime={runtime} />
    </TimelineStoreProvider>
  );
};

const TimelineContent = ({ runtime }: { runtime: TimelineRuntimeApi }) => {
  const refusal = useTimeline((state) => state.refusal, Object.is);
  const workflow = useTimeline((state) => state.blockingWorkflow, Object.is);
  const { t } = useTranslation();
  return refusal ? (
    <>
      <RefusedInvokeClaim reason={t(`widgets.timeline.notices.${refusal}`)} />
      <EmptyState
        bg="bg.panel"
        description={t(`widgets.timeline.notices.${refusal}Description`, { workflow })}
        h="full"
        title={t(`widgets.timeline.notices.${refusal}`)}
      />
    </>
  ) : (
    <TimelineEditor runtime={runtime} />
  );
};

/** The first unlocked video track with room for `length` ticks at `start`, or null for a new one. */
const freeVideoTrack = (doc: SequenceDocument, start: number, length: number): string | null =>
  doc.tracks.find(
    (track) =>
      track.kind === 'video' &&
      !track.locked &&
      !doc.clips.some((clip) => clip.trackId === track.id && clip.start < start + length && start < clipEnd(clip))
  )?.id ?? null;

export const TimelineEditor = ({ runtime }: { runtime: TimelineRuntimeApi }) => {
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const removingEdit = useRegionRemovingEdit();
  const { i18n, t } = useTranslation();
  const rootRef = useRef<HTMLDivElement>(null);
  const [frameGrabber] = useState(() => createClipFrameGrabber(videoUrl));
  useMountEffect(() => frameGrabber.reset);
  const [player] = useState(() =>
    createMonitorPlayer(store, {
      imageUrl: galleryImageUrls.full,
      videoUrl: async (name) => {
        const video = await galleryItems.resolve({ kind: 'video', name });
        if (video.kind !== 'video') {
          return null;
        }
        // Sound the gallery has not ruled out counts, as when a take is accepted.
        store.rememberMedia(name, Math.round(video.durationSeconds * TICKS_PER_SECOND), video.hasAudio !== false);
        return video.fullUrl;
      },
    })
  );
  const monitorRef = useRef<HTMLDivElement>(null);
  const [monitorPct, setMonitorPct] = useState(MONITOR_DEFAULT_PCT);

  const place = useCallback(
    async (refs: readonly GalleryItemRef[], trackId: string | null, start: number) => {
      const videos: PlacedVideo[] = [];
      for (const ref of refs) {
        const video = await galleryItems.resolve(ref).catch(() => null);
        if (!video) {
          toaster.create({ title: t('widgets.timeline.notices.loadFailed', { name: ref.name }), type: 'error' });
          continue;
        }
        if (video.kind !== 'video') {
          continue;
        }
        if (video.fps === undefined && !store.getSnapshot().document.format && videos.length === 0) {
          toaster.create({
            description: t('widgets.timeline.notices.unknownFpsDescription'),
            title: t('widgets.timeline.notices.unknownFps', { name: video.name }),
            type: 'warning',
          });
          continue;
        }
        store.rememberMedia(video.name, Math.round(video.durationSeconds * TICKS_PER_SECOND));
        videos.push({
          // A video saved before the backend recorded sound (hasAudio unknown) gets a linked audio clip, which the
          // user unlinks and deletes if it is silent.
          audio: video.mediaOrigin === 'audio_upload' ? 'only' : video.hasAudio === false ? 'none' : 'linked',
          durationSeconds: video.durationSeconds,
          fps: video.fps ?? Number.NaN,
          height: video.height,
          name: video.name,
          width: video.width,
        });
      }
      if (videos.length > 0) {
        edit((document) => placeVideos(document, videos, { start, trackId }));
      }
    },
    [edit, store, t]
  );

  const handleDragEnd = useCallback(
    (event: DragEndEvent) => {
      const target = event.over?.data.current;
      const dragged = event.active.data.current;
      const origin = rootRef.current?.querySelector(`[${TIMELINE_ORIGIN_ATTRIBUTE}]`);
      if (!origin || !event.over) {
        return;
      }
      // A pointer drop lands under the pointer; a keyboard drop has no pointer, so it lands at the dragged item's edge.
      const activator = event.activatorEvent;
      const dropX =
        activator instanceof MouseEvent
          ? activator.clientX + event.delta.x
          : (event.active.rect.current.translated?.left ?? event.over.rect.left);
      const x = dropX - origin.getBoundingClientRect().left;
      if (isTimelineRegionDropData(target) && isSingleGalleryImageDragData(dragged)) {
        const { document, pps } = store.getSnapshot();
        const region = document.regions.find((candidate) => candidate.id === target.regionId);
        if (region) {
          const edge = pxToTicks(x, pps) - region.start < region.duration / 2 ? 'start' : 'end';
          edit((doc) => setKeyframe(doc, region.id, edge, { imageName: dragged.items[0].name }));
        }
        return;
      }
      if (!isTimelineLaneDropData(target) || !isGalleryItemDragData(dragged)) {
        return;
      }
      const videos = dragged.items.filter((item) => item.kind === 'video');
      void place(videos, target.trackId, pxToTicks(Math.max(0, x), store.getSnapshot().pps));
    },
    [edit, place, store]
  );
  useDndMonitor({ onDragEnd: handleDragEnd });

  const addAtPlayhead = useCallback(
    (item: GalleryItem) => {
      const { document, playhead } = store.getSnapshot();
      const length = item.kind === 'video' ? Math.round(item.durationSeconds * TICKS_PER_SECOND) : 0;
      void place([item], freeVideoTrack(document, playhead, length), playhead);
    },
    [place, store]
  );

  const runCommand = useCallback(
    (id: TimelineCommandId) => {
      // The workbench still routes keys here while focus is in one of the timeline's portalled menus or pickers.
      const active = rootRef.current?.ownerDocument.activeElement;
      if (active !== rootRef.current?.ownerDocument.body && !rootRef.current?.contains(active ?? null)) {
        return;
      }
      const { document, linkedSelection, playhead, selectedId } = store.getSnapshot();
      const selected = document.clips.find((clip) => clip.id === selectedId);
      const transition = document.transitions.find((candidate) => candidate.id === selectedId);
      const region = document.regions.find((candidate) => candidate.id === selectedId);
      if (id === 'timeline.undo') {
        store.undo();
      } else if (id === 'timeline.redo') {
        store.redo();
      } else if (id === 'timeline.deleteClip' && selected) {
        removingEdit((doc) => removeClip(doc, selected.id, !linkedSelection));
      } else if (id === 'timeline.deleteClip' && region) {
        removingEdit((doc) => removeRegion(doc, region.id));
      } else if (id === 'timeline.deleteClip' && transition && !edit((doc) => removeTransition(doc, transition.id))) {
        // The chip is gone; focus the playhead, which selects nothing, so a held Delete cannot reach a clip.
        rootRef.current?.querySelector<HTMLElement>(`[${TIMELINE_ORIGIN_ATTRIBUTE}]`)?.focus();
      } else if (id === 'timeline.playPause') {
        player.toggle();
      } else if (id === 'timeline.pause') {
        player.pause();
      } else if (id === 'timeline.goToStart') {
        store.setPlayhead(0);
      } else if (id === 'timeline.goToEnd') {
        store.setPlayhead(lastFrame(document));
      } else if (id === 'timeline.markIn') {
        edit((doc) => markInOut(doc, 'start', playhead));
      } else if (id === 'timeline.markOut') {
        edit((doc) => markInOut(doc, 'end', playhead));
      } else if (id === 'timeline.clearMarks') {
        edit((doc) => setInOut(doc, null));
      } else if (id === 'timeline.toggleLoop') {
        store.setLoop(!store.getSnapshot().loop);
      } else if (id === 'timeline.rangeTool') {
        store.setTool(store.getSnapshot().tool === 'range' ? 'select' : 'range');
      } else if (id === 'timeline.split' && selected && selected.start < playhead && playhead < clipEnd(selected)) {
        edit((doc) => splitClip(doc, selected.id, playhead));
      }
    },
    [edit, player, removingEdit, store]
  );

  const handleKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      const target = event.target as Element;
      // Escape in a portalled menu closes the menu, not the span.
      if (event.key === 'Escape' && event.currentTarget.contains(target)) {
        const { audition, marking, span } = store.getSnapshot();
        if (marking) {
          event.stopPropagation();
          store.setMarking(null);
        } else if (audition) {
          event.stopPropagation();
          store.endAudition();
        } else if (span) {
          store.setSpan(null);
        }
      }
      // A focused clip, region or transition is a button, so the hotkey runtime leaves Space to it; as in other
      // editors, Space plays or pauses there too (Enter selects it).
      if (isBareSpaceOnItem(event)) {
        event.preventDefault();
        if (!event.repeat) {
          player.toggle();
        }
      }
    },
    [player, store]
  );

  return (
    <Flex
      ref={rootRef}
      aria-label={t('widgets.timeline.label')}
      bg="bg.panel"
      direction="column"
      h="full"
      minH="0"
      pt="var(--wb-center-chrome-inset, 0px)"
      role="region"
      w="full"
      onKeyDown={handleKeyDown}
    >
      {/* Remounted per language so titles and the captured `edit`'s toasts follow it. */}
      <TimelineHotkeys key={i18n.language} run={runCommand} runtime={runtime} />
      <Flex ref={monitorRef} flex={`0 0 ${monitorPct}%`} minH="0">
        <Box flex="1" minW="0">
          <SequenceMonitor player={player} />
        </Box>
        <TimelineInspector />
      </Flex>
      <ResizeHandle
        label={t('widgets.timeline.monitor.resize')}
        max={MONITOR_MAX_PCT}
        min={MONITOR_MIN_PCT}
        orientation="horizontal"
        pane="before"
        paneRef={monitorRef}
        sizeProperty="flexBasis"
        unit="%"
        value={monitorPct}
        onCommit={setMonitorPct}
      />
      <TimelineToolbar onAddVideo={addAtPlayhead} />
      <ClipFrameGrabberProvider value={frameGrabber}>
        <TimelineBody />
      </ClipFrameGrabberProvider>
      {/* Below the tracks, like the Canvas's staging bar. */}
      <RegionStaging />
    </Flex>
  );
};

const isBareSpaceOnItem = (event: KeyboardEvent<HTMLDivElement>) =>
  event.key === ' ' &&
  !event.altKey &&
  !event.ctrlKey &&
  !event.metaKey &&
  !event.shiftKey &&
  (event.target as Element).matches(`[${TIMELINE_ITEM_ATTRIBUTE}]`);

/** Registers the timeline's rebindable keys; the workbench routes them here only while a press is aimed at it. */
const TimelineHotkeys = ({ run, runtime }: { run: (id: TimelineCommandId) => void; runtime: TimelineRuntimeApi }) => {
  const { t } = useTranslation();
  useMountEffect(() => {
    const disposers = TIMELINE_HOTKEYS.flatMap((hotkey) => {
      const { defaultKeys, id, titleKey } = hotkey;
      const title = t(titleKey);
      const ignoreRepeat = 'ignoreRepeat' in hotkey ? { ignoreRepeat: hotkey.ignoreRepeat } : {};
      return [
        runtime.commands.register({ handler: () => run(id), id, title }),
        runtime.hotkeys.register({ commandId: id, defaultKeys: [...defaultKeys], id, title, ...ignoreRepeat }),
      ];
    });
    return () => disposers.forEach((dispose) => dispose());
  });
  return null;
};
