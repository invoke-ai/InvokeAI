import type { SequenceDocument } from '@features/sequence/core/document';

import { Flex } from '@chakra-ui/react';
import { type DragEndEvent, useDndMonitor } from '@dnd-kit/core';
import { type GalleryItem, galleryItems, type GalleryItemRef } from '@features/gallery';
import { isGalleryItemDragData } from '@features/gallery/utility';
import { clipEnd } from '@features/sequence/core/document';
import { type PlacedVideo, placeVideos, removeClip, splitClip } from '@features/sequence/core/edits';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { pxToTicks } from '@features/sequence/core/timelineScale';
import { createTimelineStore } from '@features/sequence/core/timelineStore';
import { useMountEffect } from '@platform/react/useMountEffect';
import { toaster } from '@platform/ui/toaster';
import { useCallback, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { TimelineBody } from './TimelineBody';
import { TimelineStoreProvider, useTimelineEdit, useTimelineStore } from './TimelineContext';
import { isTimelineLaneDropData, TIMELINE_ORIGIN_ATTRIBUTE } from './timelineDnd';
import { TimelineToolbar } from './TimelineToolbar';

/** The slice of the widget runtime the timeline registers its rebindable keys with. */
export interface TimelineRuntimeApi {
  commands: { register(command: { id: string; title: string; handler: () => unknown }): () => void };
  hotkeys: { register(hotkey: { id: string; commandId: string; defaultKeys: string[]; title: string }): () => void };
}

const TIMELINE_HOTKEYS = [
  { defaultKeys: ['mod+z'], id: 'timeline.undo', titleKey: 'widgets.timeline.commands.undo' },
  { defaultKeys: ['mod+shift+z', 'mod+y'], id: 'timeline.redo', titleKey: 'widgets.timeline.commands.redo' },
  { defaultKeys: ['delete', 'backspace'], id: 'timeline.deleteClip', titleKey: 'widgets.timeline.commands.deleteClip' },
  { defaultKeys: ['s'], id: 'timeline.split', titleKey: 'widgets.timeline.commands.split' },
] as const;

type TimelineCommandId = (typeof TIMELINE_HOTKEYS)[number]['id'];

/** Session keys by `runtime.state`, which the workbench rebuilds for each project the instance shows. */
const sessionKeys = new WeakMap<object, number>();
let nextSessionKey = 0;
const sessionKeyFor = (owner: object): number => {
  if (!sessionKeys.has(owner)) {
    sessionKeys.set(owner, (nextSessionKey += 1));
  }
  return sessionKeys.get(owner)!;
};

/**
 * The store lives as long as this view: the sequence is in memory until project persistence lands.
 * shortcut: unmounting the widget (closing it, switching presets) drops the sequence; the persistence PR owns it.
 */
export const TimelineWidgetView = ({ runtime }: { runtime: TimelineRuntimeApi & { state: object } }) => (
  // shortcut: a project switch remounts an empty sequence (the instance id is shared across projects); the
  // persistence PR replaces this with each project's own document.
  <TimelineSession key={sessionKeyFor(runtime.state)} runtime={runtime} />
);

const TimelineSession = ({ runtime }: { runtime: TimelineRuntimeApi }) => {
  const [store] = useState(() => createTimelineStore());

  return (
    <TimelineStoreProvider value={store}>
      <TimelineEditor runtime={runtime} />
    </TimelineStoreProvider>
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
  const { i18n, t } = useTranslation();
  const rootRef = useRef<HTMLDivElement>(null);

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
          // shortcut: the video record says nothing about sound, so every video but an audio upload gets a linked
          // audio clip; unlink and delete it for a silent video until the backend reports audio streams.
          audio: video.mediaOrigin === 'audio_upload' ? 'only' : 'linked',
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
      if (!isTimelineLaneDropData(target) || !isGalleryItemDragData(dragged) || !origin) {
        return;
      }
      // A pointer drop lands under the pointer; a keyboard drop has no pointer, so it lands at the dragged item's edge.
      const activator = event.activatorEvent;
      const dropX =
        activator instanceof MouseEvent
          ? activator.clientX + event.delta.x
          : (event.active.rect.current.translated?.left ?? event.over!.rect.left);
      const x = dropX - origin.getBoundingClientRect().left;
      const videos = dragged.items.filter((item) => item.kind === 'video');
      void place(videos, target.trackId, pxToTicks(Math.max(0, x), store.getSnapshot().pps));
    },
    [place, store]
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
      const { document, playhead, selectedClipId } = store.getSnapshot();
      const selected = document.clips.find((clip) => clip.id === selectedClipId);
      if (id === 'timeline.undo') {
        store.undo();
      } else if (id === 'timeline.redo') {
        store.redo();
      } else if (id === 'timeline.deleteClip' && selected) {
        edit((doc) => removeClip(doc, selected.id));
      } else if (id === 'timeline.split' && selected && selected.start < playhead && playhead < clipEnd(selected)) {
        edit((doc) => splitClip(doc, selected.id, playhead));
      }
    },
    [edit, store]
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
    >
      {/* Remounted per language so titles and the captured `edit`'s toasts follow it. */}
      <TimelineHotkeys key={i18n.language} run={runCommand} runtime={runtime} />
      <TimelineToolbar onAddVideo={addAtPlayhead} />
      <TimelineBody />
    </Flex>
  );
};

/** Registers the timeline's rebindable keys; the workbench routes them here only while a press is aimed at it. */
const TimelineHotkeys = ({ run, runtime }: { run: (id: TimelineCommandId) => void; runtime: TimelineRuntimeApi }) => {
  const { t } = useTranslation();
  useMountEffect(() => {
    const disposers = TIMELINE_HOTKEYS.flatMap(({ defaultKeys, id, titleKey }) => {
      const title = t(titleKey);
      return [
        runtime.commands.register({ handler: () => run(id), id, title }),
        runtime.hotkeys.register({ commandId: id, defaultKeys: [...defaultKeys], id, title }),
      ];
    });
    return () => disposers.forEach((dispose) => dispose());
  });
  return null;
};
