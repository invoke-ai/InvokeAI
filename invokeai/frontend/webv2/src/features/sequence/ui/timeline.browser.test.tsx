import type * as GalleryQueries from '@features/gallery/queries';
import type { ModelConfig } from '@features/models';
import type { SequenceDocument } from '@features/sequence/core/document';
import type { SequenceProjectPort } from '@features/sequence/core/projectSync';

/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import { ChakraProvider } from '@chakra-ui/react';
import { DndContext, KeyboardSensor, MouseSensor, useDraggable, useSensor, useSensors } from '@dnd-kit/core';
import { getGalleryItemDragData } from '@features/gallery/utility';
import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { addSegmentCandidates, type SegmentTarget } from '@features/sequence';
import { clipEnd } from '@features/sequence/core/document';
import {
  acceptCandidate,
  addClip,
  addRegion,
  addTrack,
  addTransition,
  createFreeRegion,
  extendClip,
  generateTransition,
  moveClip,
  moveTrack,
  placeVideo,
  removeClip,
  removeRegion,
  setInOut,
  setKeyframe,
  setRegionPrompt,
  setRegionSettings,
  trimClip,
  unlinkClip,
  updateTrack,
} from '@features/sequence/core/edits';
import { createTimelineStore, type TimelineStore } from '@features/sequence/core/timelineStore';
import { createDefaultVideoWidgetValues, type VideoRegionBinding } from '@features/video';
import { dragWithMouse } from '@platform/browser/mouseDrag.testing';
import { useRegisterDraftFlusher } from '@platform/react/draftRegistry';
import { createKeyedTransientStoreCore } from '@platform/state/externalStoreCore';
import { toaster } from '@platform/ui/toaster';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { applyThemeToRoot } from '@theme/applyTheme';
import { system } from '@theme/system';
import i18next from 'i18next';
import { act, type ReactNode } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { commands, userEvent } from 'vitest/browser';

import { stubGenerationPort } from './generation.testing';
import { useRegionRemovingEdit } from './regionGeneration';
import {
  type RunProgress,
  type SequenceGenerationPort,
  SequenceGenerationProvider,
  SequenceProjectProvider,
} from './SequenceProjectContext';
import { closeTimelineSession, TimelineStoreProvider } from './TimelineContext';
import { TRACK_HEADER_WIDTH } from './TimelineToolbar';
import { TimelineEditor, type TimelineRuntimeApi, TimelineWidgetView } from './TimelineWidgetView';

declare module 'vitest/browser' {
  interface BrowserCommands {
    mouseDragPath: (points: readonly { x: number; y: number }[], frameWidth: number) => Promise<void>;
    resetBrowserPointer: () => Promise<void>;
  }
}

const SECOND = 720_000;
const FOX = {
  boardId: 'none',
  category: 'general',
  createdAt: '2026-01-01T00:00:00Z',
  durationSeconds: 4,
  fps: 24,
  fullUrl: '',
  height: 720,
  isIntermediate: false,
  kind: 'video',
  name: 'fox.mp4',
  starred: false,
  thumbnailUrl: '',
  width: 1280,
};

/** What the gallery says of the dropped video's sound; unset, as for a video saved before it was recorded. */
const sound = vi.hoisted(() => ({
  fps: 24 as number | undefined,
  hasAudio: undefined as boolean | undefined,
  unreachable: false,
}));
const uploads = vi.hoisted(() => ({ count: 0 }));
/** Held open, frame grabs wait on it, so a test can edit the timeline while they run. */
const frameGate = vi.hoisted(() => ({ wait: Promise.resolve() as Promise<void> }));
/** The gallery's answer for an image, held the same way. */
const imageGate = vi.hoisted(() => ({ wait: Promise.resolve() as Promise<void> }));
/** The gallery's answer for a video, held the same way. */
const videoGate = vi.hoisted(() => ({ wait: Promise.resolve() as Promise<void> }));
/** The gallery's answer for a video's audio peaks: fox.mp4 at full scale throughout, unless a test holds it. */
const peaks = vi.hoisted(() => {
  const loud = (_videoName: string) => Promise.resolve({ peaks: new Uint8Array(400).fill(255), peaksPerSecond: 100 });
  return { fetch: loud, loud };
});
vi.mock('@features/gallery', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  galleryItems: {
    resolve: (ref: { name: string }) =>
      (sound.unreachable ? Promise.reject(new Error('offline')) : videoGate.wait).then(() => ({
        ...FOX,
        ...(sound.hasAudio === undefined ? {} : { hasAudio: sound.hasAudio }),
        fps: sound.fps,
        ...(ref.name === 'long.mp4' ? { durationSeconds: 20 } : {}),
        name: ref.name,
      })),
  },
  galleryImages: {
    resolve: async (imageName: string) => {
      await imageGate.wait;
      return { height: 720, imageName, width: 1280 };
    },
  },
  // Each kept frame gets the next name, so a test can tell the frame before a cut from the one after.
  galleryTransfers: {
    upload: () => Promise.resolve({ imageName: `frame-${(uploads.count += 1)}.png` }),
  },
}));
// The picker's own tests cover its view; here a search field stands in, without the Gallery's providers.
vi.mock('@features/gallery/ui/picker/GalleryPickerView', () => ({
  GalleryPickerView: ({ searchInputRef }: { searchInputRef: { current: HTMLInputElement | null } }) => (
    <input
      ref={(element) => {
        searchInputRef.current = element;
        element?.focus();
      }}
      aria-label="Search"
    />
  ),
}));
vi.mock('./grabVideoFrame', () => ({
  grabVideoFrames: async (_url: string, seconds: readonly number[]) => {
    await frameGate.wait;
    return seconds.map(() => new Blob(['png']));
  },
}));
vi.mock('@features/gallery/queries', async (importOriginal) => {
  const actual = await importOriginal<typeof GalleryQueries>();
  return {
    ...actual,
    galleryVideoAudioPeaksOptions: (...args: Parameters<typeof actual.galleryVideoAudioPeaksOptions>) => ({
      ...actual.galleryVideoAudioPeaksOptions(...args),
      queryFn: () => peaks.fetch(args[1]),
    }),
  };
});

// Every frame is already grabbed: a 1 px picture whose URL names the source time it shows.
vi.mock('./clipFrameGrabber', () => ({
  createClipFrameGrabber: () => ({
    hold: () => () => {},
    peek: (_videoName: string, at: number) => `data:image/gif;base64,R0lGODlhAQABAAAAACw=#${at}`,
    request: () => () => {},
    reset: () => {},
    subscribe: () => () => {},
  }),
}));

const i18n = i18next.createInstance();
await i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  interpolation: { escapeValue: false },
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});

let host: HTMLDivElement | null = null;
let root: Root | null = null;
let store: TimelineStore;
let queryClient: QueryClient;
let generation: SequenceGenerationPort;
const commandHandlers = new Map<string, () => unknown>();
const hotkeyKeys = new Map<string, string[]>();
const repeatIgnored = new Set<string>();
const runtime: TimelineRuntimeApi = {
  commands: {
    register: ({ handler, id }) => {
      commandHandlers.set(id, handler);
      return () => commandHandlers.delete(id);
    },
  },
  hotkeys: {
    register: ({ commandId, defaultKeys, ignoreRepeat }) => {
      hotkeyKeys.set(commandId, defaultKeys);
      if (ignoreRepeat) {
        repeatIgnored.add(commandId);
      }
      return () => hotkeyKeys.delete(commandId);
    },
  },
};
/** Runs a timeline command the way the workbench does when its key is pressed in the timeline. */
const run = (commandId: string) => act(() => void commandHandlers.get(commandId)!());
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const DraggedVideo = () => {
  const { listeners, setNodeRef } = useDraggable({
    data: getGalleryItemDragData([{ kind: 'video', name: 'fox.mp4' }]),
    id: 'video',
  });

  return (
    <button ref={setNodeRef} type="button" {...listeners}>
      fox
    </button>
  );
};

const DraggedImage = () => {
  const { listeners, setNodeRef } = useDraggable({
    data: getGalleryItemDragData([{ kind: 'image', name: 'key.png' }]),
    id: 'image',
  });

  return (
    <button ref={setNodeRef} type="button" {...listeners}>
      key
    </button>
  );
};

const Harness = ({ children }: { children?: ReactNode }) => {
  const sensors = useSensors(
    useSensor(MouseSensor, { activationConstraint: { distance: 6 } }),
    useSensor(KeyboardSensor)
  );

  return (
    <I18nextProvider i18n={i18n}>
      <ChakraProvider value={system}>
        <QueryClientProvider client={queryClient}>
          <DndContext sensors={sensors}>
            <SequenceGenerationProvider value={generation}>
              <DraggedVideo />
              <DraggedImage />
              <div style={{ display: 'flex', height: 640, width: 960 }}>
                {children ?? (
                  <TimelineStoreProvider value={store}>
                    <TimelineEditor runtime={runtime} />
                  </TimelineStoreProvider>
                )}
              </div>
            </SequenceGenerationProvider>
          </DndContext>
        </QueryClientProvider>
      </ChakraProvider>
    </I18nextProvider>
  );
};

const render = async () => {
  await act(() => root?.render(<Harness />));
};

/** A sequence with fox.mp4 on V1 and its linked sound on A1, both 0-4 s. */
const withFox = () => {
  const start = store.getSnapshot().document;
  const result = placeVideo(start, { ...FOX, audio: 'linked' }, { start: 0, trackId: start.tracks[0]!.id });
  if (!result.ok) {
    throw new Error(JSON.stringify(result.error));
  }
  store.load(result.document);
  store.rememberMedia('fox.mp4', 4 * SECOND);
  store.setSnap(false);
};

seedArchitectureCapabilities();
const WAN: ModelConfig = {
  base: 'wan',
  file_size: 1,
  format: 'diffusers',
  hash: 'wan-t2v-hash',
  key: 'wan-t2v_a14b-diffusers',
  name: 'Wan 2.2 t2v_a14b',
  path: 'wan-t2v_a14b-diffusers',
  source: 'wan-t2v_a14b-diffusers',
  source_type: 'path',
  type: 'main',
  variant: 't2v_a14b',
};

const doc = () => store.getSnapshot().document;
const clipsOf = (stream: 'video' | 'audio') => doc().clips.filter((clip) => clip.source.stream === stream);
/** A project holding `initial` as the workbench would: a write stores the object itself and notifies. */
const storedProject = (initial?: unknown) => {
  let value = initial;
  const listeners = new Set<() => void>();
  const replace = (next: unknown) => {
    value = next;
    listeners.forEach((listener) => listener());
  };
  const port: SequenceProjectPort = {
    blockingWorkflow: () => null,
    read: () => value,
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    write: replace,
  };
  return { port, replace };
};

const clipElements = () => [...host!.querySelectorAll<HTMLElement>('[data-clip-id]')];
const videoClip = () => host!.querySelector<HTMLElement>(`[data-clip-id="${clipsOf('video')[0]!.id}"]`)!;
const button = (name: string) => host!.querySelector<HTMLButtonElement>(`button[aria-label="${name}"]`)!;
const center = (element: Element) => {
  const rect = element.getBoundingClientRect();
  return { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 };
};
const dragBy = (from: { x: number; y: number }, dx: number, dy = 0) =>
  commands.mouseDragPath(
    [from, { x: from.x + dx / 2, y: from.y + dy / 2 }, { x: from.x + dx, y: from.y + dy }],
    window.innerWidth
  );
const playhead = () => host!.querySelector<HTMLElement>('[aria-label="Playhead"]')!;
const lane = (index: number) => host!.querySelector(`[data-timeline-lane="${doc().tracks[index]!.id}"]`)!;

beforeEach(() => {
  sound.hasAudio = undefined;
  sound.unreachable = false;
  sound.fps = 24;
  frameGate.wait = Promise.resolve();
  imageGate.wait = Promise.resolve();
  videoGate.wait = Promise.resolve();
  peaks.fetch = peaks.loud;
  queryClient = new QueryClient();
  generation = stubGenerationPort();
  store = createTimelineStore();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
  delete document.documentElement.dataset.theme;
  document.documentElement.classList.remove('dark', 'light');
  vi.restoreAllMocks();
});

describe('timeline', () => {
  it('places a dropped gallery video with its linked sound and takes its format', async () => {
    await render();
    expect(host!.textContent).toContain('No format');

    const lane = host!.querySelector(`[data-timeline-lane="${doc().tracks[0]!.id}"]`)!;
    await dragWithMouse(host!.querySelector('button')!, lane);

    await vi.waitFor(() => expect(clipElements()).toHaveLength(2));
    const [video, audio] = doc().clips;
    expect(video).toMatchObject({ source: { stream: 'video', videoName: 'fox.mp4' }, trackId: doc().tracks[0]!.id });
    expect(audio).toMatchObject({ linkId: video!.linkId, source: { stream: 'audio' }, trackId: doc().tracks[1]!.id });
    expect(host!.textContent).toContain('1280×720 · 24 fps');
  });

  it('places a dropped video the gallery knows is silent without a sound clip', async () => {
    sound.hasAudio = false;
    await render();

    await dragWithMouse(host!.querySelector('button')!, lane(0));

    await vi.waitFor(() => expect(clipElements()).toHaveLength(1));
    expect(doc().clips).toMatchObject([{ linkId: null, source: { stream: 'video' }, trackId: doc().tracks[0]!.id }]);
  });

  it('moves a clip and its linked sound by dragging, and undoes and redoes the move', async () => {
    withFox();
    await render();

    await dragBy(center(videoClip()), 80);

    expect(doc().clips.map((clip) => clip.start)).toEqual([2 * SECOND, 2 * SECOND]);

    expect(hotkeyKeys.get('timeline.undo')).toEqual(['mod+z']);
    await run('timeline.undo');
    expect(doc().clips.map((clip) => clip.start)).toEqual([0, 0]);
    await run('timeline.redo');
    expect(doc().clips.map((clip) => clip.start)).toEqual([2 * SECOND, 2 * SECOND]);
  });

  it.each([
    ['down', 0, 2],
    // Later tracks paint over earlier ones, so only a clip dragged up lies under the pointer, over its new track.
    ['up', 2, 0],
  ])('keeps a clip dragged %s to another track there while the pointer moves on', async (_direction, from, to) => {
    withFox();
    store.edit((document) => addTrack(document, 'video'));
    const trackIds = doc().tracks.map((track) => track.id);
    const clip = clipsOf('video')[0]!;
    store.edit((document) => moveClip(document, clip.id, 0, trackIds[from]));
    await render();
    const over: string[] = [];
    const unsubscribe = store.subscribe(() => {
      const trackId = store.getSnapshot().preview?.trackId;
      if (trackId && trackId !== over.at(-1)) {
        over.push(trackId);
      }
    });
    const start = center(videoClip());
    const { y } = center(lane(to));
    await commands.mouseDragPath([start, { x: start.x, y }, { x: start.x + 11, y: y + 3 }], window.innerWidth);
    unsubscribe();

    expect(over).toEqual([trackIds[from], trackIds[to]]);
    expect(clipsOf('video')[0]!.trackId).toBe(trackIds[to]);
  });

  it('leaves the sound where it is, drawn and dropped, when a picture is dragged with Linked selection off', async () => {
    withFox();
    await render();
    const sounds = new Set<string>();
    const soundClip = host!.querySelector<HTMLElement>(`[data-clip-id="${clipsOf('audio')[0]!.id}"]`)!;
    const unsubscribe = store.subscribe(() => sounds.add(soundClip.style.left));
    await act(() => button('Linked selection').click());
    await dragBy(center(videoClip()), 80);
    unsubscribe();
    expect([...sounds]).toEqual([soundClip.style.left]);
    expect([clipsOf('video')[0]!.start, clipsOf('audio')[0]!.start]).toEqual([2 * SECOND, 0]);

    await act(() => button('Linked selection').click());
    await dragBy(center(videoClip()), 40);
    expect([clipsOf('video')[0]!.start, clipsOf('audio')[0]!.start]).toEqual([3 * SECOND, SECOND]);
  });

  it('trims a clip end from its edge, never past the end of its source', async () => {
    withFox();
    await render();
    const rect = videoClip().getBoundingClientRect();

    await dragBy({ x: rect.right - 2, y: rect.top + rect.height / 2 }, -40);
    expect(clipsOf('video')[0]!.source).toMatchObject({ in: 0, out: 3 * SECOND });
    expect(clipsOf('audio')[0]!.source).toMatchObject({ in: 0, out: 3 * SECOND });

    const trimmed = videoClip().getBoundingClientRect();
    await dragBy({ x: trimmed.right - 2, y: trimmed.top + trimmed.height / 2 }, 200);
    expect(clipsOf('video')[0]!.source.out).toBe(4 * SECOND);
  });

  it('shows the length a trimmed clip covers while its edge is dragged', async () => {
    withFox();
    await render();
    const video = clipsOf('video')[0]!;
    expect(host!.querySelector('[data-resize-readout]')).toBeNull();

    // A move shows none; a trim of the end shows the clip's new length once, on the dragged clip only.
    await act(() => store.setPreview({ clipId: video.id, delta: SECOND, edge: 'move', trackId: video.trackId }));
    expect(host!.querySelector('[data-resize-readout]')).toBeNull();
    await act(() => store.setPreview({ clipId: video.id, delta: -SECOND, edge: 'out', trackId: video.trackId }));
    expect([...host!.querySelectorAll('[data-resize-readout]')].map((badge) => badge.textContent)).toEqual([
      '00:03.00',
    ]);
  });

  it('splits the selected clip at the playhead with S and deletes it with Delete', async () => {
    withFox();
    store.setPlayhead(SECOND);
    await render();

    await act(() => store.select(clipsOf('video')[0]!.id));
    await run('timeline.split');
    expect(clipsOf('video').map((clip) => [clip.start, clip.source.in, clip.source.out])).toEqual([
      [0, 0, SECOND],
      [SECOND, SECOND, 4 * SECOND],
    ]);
    expect(clipsOf('audio')).toHaveLength(2);

    await act(() => store.select(clipsOf('video')[0]!.id));
    await run('timeline.deleteClip');
    expect(clipsOf('video')).toHaveLength(1);
    expect(clipsOf('audio')).toHaveLength(1);
  });

  it('refuses edits on a locked track with a notice, and shows a hidden track as hidden', async () => {
    const notice = vi.spyOn(toaster, 'create');
    withFox();
    await render();

    await act(() => button('Lock V1').click());
    await dragBy(center(videoClip()), 80);
    expect(doc().clips.map((clip) => clip.start)).toEqual([0, 0]);
    expect(notice).toHaveBeenCalledWith(expect.objectContaining({ title: 'V1 is locked' }));

    await act(() => button('Hide V1').click());
    expect(button('Hide V1').getAttribute('aria-pressed')).toBe('true');
    expect(host!.querySelector(`[data-timeline-lane="${doc().tracks[0]!.id}"]`)!.hasAttribute('data-off')).toBe(true);
  });

  it('zooms with the buttons, the slider and Fit', async () => {
    withFox();
    store.edit((document) => moveClip(document, document.clips[0]!.id, 20 * SECOND));
    await render();
    const readout = () => host!.querySelector('[role="toolbar"]')!.textContent!;

    await act(() => button('Zoom in').click());
    expect(readout()).toContain('56 px/s');

    host!.querySelector<HTMLElement>('[role="slider"]')!.focus();
    await userEvent.keyboard('{End}');
    expect(readout()).toContain('200 px/s');

    await act(() => [...host!.querySelectorAll('button')].find((element) => element.textContent === 'Fit')!.click());
    const view = host!.querySelector('[data-timeline-scroller]')!.clientWidth;
    expect(store.getSnapshot().pps).toBeLessThan(40);
    expect(videoClip().getBoundingClientRect().right).toBeLessThanOrEqual(view);
  });

  it('seeks from an empty track, pans from the empty area below the tracks, and zooms about the pointer with Ctrl+wheel', async () => {
    withFox();
    store.edit((document) => moveClip(document, document.clips[0]!.id, 40 * SECOND));
    await render();
    const scroller = host!.querySelector<HTMLElement>('[data-timeline-scroller]')!;
    const laneRect = lane(0).getBoundingClientRect();

    // 40 px/s: 200 px into an empty stretch of V1 is 5 s.
    await dragBy({ x: laneRect.left + 200, y: laneRect.top + 10 }, 0);
    expect(store.getSnapshot().playhead).toBe(5 * SECOND);
    expect(doc().clips).toHaveLength(2);

    const below = { x: scroller.getBoundingClientRect().left + 400, y: scroller.getBoundingClientRect().bottom - 30 };
    await dragBy(below, -100, -10);
    expect(scroller.scrollLeft).toBe(100);
    expect(store.getSnapshot().playhead).toBe(5 * SECOND);

    // At the far end, so the anchored position lies past the old scroll range.
    scroller.scrollLeft = scroller.scrollWidth;
    const x = 200;
    const seconds = (scroller.scrollLeft + x) / 40;
    const clientX = scroller.getBoundingClientRect().left + TRACK_HEADER_WIDTH + x;
    const wheel = (init: WheelEventInit) =>
      act(
        () =>
          void scroller.dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, clientX, ...init }))
      );
    await wheel({ deltaY: 100 });
    expect(store.getSnapshot().pps).toBe(40);
    await wheel({ ctrlKey: true, deltaY: -100 });
    const { pps } = store.getSnapshot();
    expect(pps).toBeGreaterThan(40);
    expect((scroller.scrollLeft + x) / pps).toBeCloseTo(seconds, 1);
  });

  it('runs a clip menu item clicked with the mouse without moving the playhead', async () => {
    withFox();
    store.setPlayhead(SECOND);
    await render();

    await userEvent.click(videoClip(), { button: 'right', position: { x: 150, y: 10 } });
    const split = await vi.waitFor(() => {
      const item = [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((element) =>
        element.textContent?.includes('Split at playhead')
      );
      expect(item).toBeDefined();
      return item!;
    });
    await userEvent.click(split);

    await vi.waitFor(() => expect(clipsOf('video')).toHaveLength(2));
    expect(store.getSnapshot().playhead).toBe(SECOND);
  });

  it('adds, changes and removes a dissolve from the menus, sliding the next clip and its sound, with undo', async () => {
    withFox();
    store.edit((document) =>
      placeVideo(document, { ...FOX, audio: 'linked' }, { start: 4 * SECOND, trackId: document.tracks[0]!.id })
    );
    await render();
    const chooseFrom = async (element: Element, label: string) => {
      // A menu still leaving can lie over the next one and take its click.
      await vi.waitFor(() => expect(document.querySelector('[role="menu"]')).toBeNull());
      await userEvent.click(element, { button: 'right' });
      const item = await vi.waitFor(() => {
        // The open menu's item: the previous menu can still be leaving, with the same labels.
        const found = [
          ...document.querySelectorAll<HTMLElement>(
            '[role="menu"][data-state="open"] :is([role="menuitem"], [role="menuitemradio"])'
          ),
        ].find((candidate) => candidate.textContent === label);
        expect(found).toBeDefined();
        return found!;
      });
      await userEvent.click(item);
    };
    const starts = () => doc().clips.map((clip) => clip.start);
    const chip = () => host!.querySelector<HTMLElement>('[data-transition-id]');

    await chooseFrom(videoClip(), 'Dissolve');
    await vi.waitFor(() => expect(starts()).toEqual([0, 0, 3 * SECOND, 3 * SECOND]));
    expect(chip()!.getAttribute('aria-label')).toBe('Dissolve from fox.mp4 to fox.mp4, 00:03.00 to 00:04.00');

    await chooseFrom(chip()!, 'Wipe');
    await vi.waitFor(() => expect(doc().transitions[0]!.type).toBe('wipe'));
    await userEvent.click(chip()!, { button: 'right' });
    const checked = await vi.waitFor(() => {
      const found = document.querySelector<HTMLElement>('[role="menuitemradio"][aria-checked="true"]');
      expect(found).not.toBeNull();
      return found!;
    });
    expect(checked.textContent).toBe('Wipe');
    await userEvent.keyboard('{Escape}');

    await chooseFrom(chip()!, 'Remove transition');
    await vi.waitFor(() => expect(starts()).toEqual([0, 0, 4 * SECOND, 4 * SECOND]));
    expect(chip()).toBeNull();
    // Focus lands on the playhead, which selects nothing for a held Delete to remove.
    await vi.waitFor(() => expect(document.activeElement).toBe(playhead()));
    expect(store.getSnapshot().selectedId).not.toBe(videoClip().dataset.clipId);

    await run('timeline.undo');
    expect(starts()).toEqual([0, 0, 3 * SECOND, 3 * SECOND]);
    expect(chip()).not.toBeNull();
  });

  it('says why a pair cannot be unlinked while a transition blends its sound', async () => {
    withFox();
    store.edit((document) =>
      placeVideo(document, { ...FOX, audio: 'linked' }, { start: 4 * SECOND, trackId: document.tracks[0]!.id })
    );
    expect(store.edit((document) => addTransition(document, clipsOf('video')[0]!.id, 'dissolve'))).toBeNull();
    await render();
    await act(() => videoClip().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    const unlink = await vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((candidate) =>
        candidate.textContent?.startsWith('Unlink')
      );
      expect(found).toBeDefined();
      return found!;
    });
    expect(unlink.getAttribute('aria-disabled')).toBe('true');
    expect(unlink.textContent).toContain('turn off Linked selection');
  });

  it('links an unlinked video with its sound again from the clip menu', async () => {
    withFox();
    store.edit((document) => unlinkClip(document, document.clips[0]!.id));
    await render();

    await act(() => videoClip().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    const link = await vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
        (candidate) => candidate.textContent?.startsWith('Link with')
      );
      expect(found).toBeDefined();
      return found!;
    });
    await userEvent.click(link);

    await vi.waitFor(() => expect(clipsOf('video')[0]!.linkId).not.toBeNull());
    expect(clipsOf('audio')[0]!.linkId).toBe(clipsOf('video')[0]!.linkId);
  });

  it('says so when the next clip is on another track', async () => {
    withFox();
    // A drop below the tracks puts the second video on V2, starting before the first one ends.
    store.edit((document) => placeVideo(document, { ...FOX, audio: 'none' }, { start: 2 * SECOND, trackId: null }));
    await render();

    await act(() => videoClip().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    const dissolve = await vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
        (candidate) => candidate.textContent?.startsWith('Dissolve')
      );
      expect(found).toBeDefined();
      return found!;
    });
    expect(dissolve.getAttribute('aria-disabled')).toBe('true');
    expect(dissolve.textContent).toContain('The next clip is on another track');
  });

  it('deletes an empty track from its menu, and says why a track with clips stays', async () => {
    withFox();
    store.edit((document) => addTrack(document, 'video'));
    await render();
    const openMenu = async (name: string) => {
      await userEvent.click(button(`Track menu for ${name}`));
      return vi.waitFor(() => {
        const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
          (candidate) => candidate.textContent?.startsWith('Delete track')
        );
        expect(found).toBeDefined();
        return found!;
      });
    };

    const keep = await openMenu('V1');
    expect(keep.getAttribute('aria-disabled')).toBe('true');
    expect(keep.textContent).toContain('Move or delete its clips first');
    await userEvent.keyboard('{Escape}');

    await userEvent.click(await openMenu('V2'));
    await vi.waitFor(() => expect(doc().tracks.map((track) => track.name)).toEqual(['V1', 'A1']));
  });

  it('deletes an empty track from the trash button on its header, focusing the next grip, and one undo brings it back', async () => {
    withFox();
    store.edit((document) => addTrack(document, 'video'));
    store.edit((document) => moveTrack(document, document.tracks[2]!.id, 1));
    await render();

    expect(button('Delete V1').getAttribute('aria-disabled')).toBe('true');
    await userEvent.click(button('Delete V2'));
    expect(doc().tracks.map((track) => track.name)).toEqual(['V1', 'A1']);
    expect(document.activeElement).toBe(button('Track menu for A1'));
    await run('timeline.undo');
    expect(doc().tracks.map((track) => track.name)).toEqual(['V1', 'V2', 'A1']);
  });

  it('moves a track dragged by its grip as one edit, and still opens the menu on a click', async () => {
    withFox();
    store.edit((document) => addTrack(document, 'video'));
    await render();
    const past = store.getSnapshot().past.length;
    const grip = center(button('Track menu for V2'));
    const top = host!.querySelector('[role="listitem"]')!.getBoundingClientRect().top;

    await dragBy(grip, 0, top + 4 - grip.y);
    expect(doc().tracks.map((track) => track.name)).toEqual(['V2', 'V1', 'A1']);
    expect(store.getSnapshot().past).toHaveLength(past + 1);
    expect(document.querySelector('[role="menu"]')).toBeNull();
    await run('timeline.undo');
    expect(doc().tracks.map((track) => track.name)).toEqual(['V1', 'A1', 'V2']);

    await userEvent.click(button('Track menu for A1'));
    await vi.waitFor(() => expect(document.querySelector('[role="menuitem"]')).not.toBeNull());
  });

  it('opens the menu from a keyboard-style click on the grip after a drag down', async () => {
    withFox();
    store.edit((document) => addTrack(document, 'video'));
    await render();
    const grip = center(button('Track menu for V1'));
    const bottom = [...host!.querySelectorAll('[role="listitem"]')].at(-1)!.getBoundingClientRect().bottom;

    await dragBy(grip, 0, bottom - 4 - grip.y);
    expect(doc().tracks.map((track) => track.name)).toEqual(['A1', 'V2', 'V1']);
    await new Promise((resolve) => {
      setTimeout(resolve, 0);
    });
    await act(() => button('Track menu for V1').click());
    await vi.waitFor(() => expect(document.querySelector('[role="menuitem"]')).not.toBeNull());
  });

  it('offers no transition between clips too short for one frame of it', async () => {
    const frame = { ...FOX, audio: 'none' as const, durationSeconds: 1 / 24 };
    store.edit((document) => placeVideo(document, frame, { start: 0, trackId: document.tracks[0]!.id }));
    store.edit((document) => placeVideo(document, frame, { start: SECOND / 24, trackId: document.tracks[0]!.id }));
    await render();

    // A frame is under a pixel wide at this zoom, so the menu opens as a context-menu event would open it.
    await act(() => videoClip().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    const dissolve = await vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
        (candidate) => candidate.textContent?.startsWith('Dissolve')
      );
      expect(found).toBeDefined();
      return found!;
    });
    expect(dissolve.getAttribute('aria-disabled')).toBe('true');
    expect(dissolve.textContent).toContain('too short for a transition');
  });

  it('removes the selected transition with Delete, keeping focus on its clip, and says why a blocked one stays', async () => {
    const notice = vi.spyOn(toaster, 'create');
    withFox();
    store.edit((document) =>
      placeVideo(document, { ...FOX, audio: 'linked' }, { start: 4 * SECOND, trackId: document.tracks[0]!.id })
    );
    store.edit((document) => addTransition(document, clipsOf('video')[0]!.id, 'dissolve'));
    await render();
    const chip = () => host!.querySelector<HTMLElement>('[data-transition-id]');

    await act(() => chip()!.focus());
    await run('timeline.deleteClip');
    expect(doc().transitions).toEqual([]);
    expect(document.activeElement).toBe(playhead());
    // A held key's auto-repeat does not run Delete again on whatever is selected next.
    expect(repeatIgnored).toContain('timeline.deleteClip');
    expect(clipsOf('video')).toHaveLength(2);

    // The second sound now ends at 7 s; an unlinked sound there is where it would slide back to.
    await run('timeline.undo');
    store.edit((document) =>
      addClip(
        document,
        {
          id: 'y',
          linkId: null,
          source: { in: 0, out: SECOND, stream: 'audio', videoName: 'fox.mp4' },
          start: 7 * SECOND,
          trackId: clipsOf('audio')[0]!.trackId,
        },
        { fps: 24, height: 720, width: 1280 }
      )
    );
    await act(() => chip()!.focus());
    await run('timeline.deleteClip');
    expect(doc().transitions).toHaveLength(1);
    expect(notice).toHaveBeenCalledWith(
      expect.objectContaining({ description: 'Something now sits where the clips would slide back to. Move it first.' })
    );
  });

  it('drops a gallery video from the keyboard past the start of the lane', async () => {
    await render();
    const source = host!.querySelector('button')!;
    const from = source.getBoundingClientRect();
    const to = lane(0).getBoundingClientRect();
    const origin = lane(0).getBoundingClientRect().left;

    source.focus();
    await userEvent.keyboard(' ');
    for (let step = 0; step < Math.round((to.top + to.height / 2 - from.top - from.height / 2) / 25); step += 1) {
      await userEvent.keyboard('{ArrowDown}');
    }
    for (let step = 0; step < Math.ceil((origin - from.left) / 25) + 2; step += 1) {
      await userEvent.keyboard('{ArrowRight}');
    }
    await userEvent.keyboard(' ');

    await vi.waitFor(() => expect(clipsOf('video')).toHaveLength(1));
    expect(clipsOf('video')[0]!.start).toBeGreaterThan(0);
    expect(clipsOf('video')[0]!.trackId).toBe(doc().tracks[0]!.id);
  });

  it('keeps dragging a clip across tracks and drops it on the track under the pointer', async () => {
    withFox();
    store.edit((document) => addTrack(document, 'video'));
    await render();
    // Past the audio lane between them.
    const target = lane(2).getBoundingClientRect();
    const from = center(videoClip());

    await dragBy(from, 40, target.top + target.height / 2 - from.y);

    expect(clipsOf('video')[0]).toMatchObject({ start: SECOND, trackId: doc().tracks[2]!.id });
    expect(store.getSnapshot().preview).toBeNull();
  });

  it('drops a clip on a track above its own', async () => {
    withFox();
    store.edit((document) => addTrack(document, 'video'));
    store.edit((document) => moveClip(document, clipsOf('video')[0]!.id, 0, document.tracks[1]!.id));
    await render();
    const target = lane(0).getBoundingClientRect();
    const from = center(videoClip());

    await dragBy(from, 40, target.top + target.height / 2 - from.y);

    expect(clipsOf('video')[0]).toMatchObject({ start: SECOND, trackId: doc().tracks[0]!.id });
  });

  it('keeps Alt+arrow from the browser when a trim is already at its limit', async () => {
    withFox();
    await render();
    const key = new KeyboardEvent('keydown', { altKey: true, bubbles: true, cancelable: true, key: 'ArrowLeft' });

    await act(() => void videoClip().dispatchEvent(key));

    expect(key.defaultPrevented).toBe(true);
    expect(store.getSnapshot().past).toHaveLength(0);
  });

  it('ignores a click that jitters a few pixels', async () => {
    withFox();
    await render();

    await dragBy(center(videoClip()), 3);

    expect(clipsOf('video')[0]!.start).toBe(0);
    expect(store.getSnapshot().past).toHaveLength(0);
  });

  it('cancels a drag with Escape without committing it', async () => {
    withFox();
    await render();
    const from = center(videoClip());

    const pointer = (type: string, x: number) =>
      act(() => {
        videoClip().dispatchEvent(
          new PointerEvent(type, { bubbles: true, button: 0, clientX: x, clientY: from.y, pointerId: 1 })
        );
      });

    // A real press focuses the clip, which then takes Escape.
    videoClip().focus();
    await pointer('pointerdown', from.x);
    await pointer('pointermove', from.x + 40);
    expect(store.getSnapshot().preview).toMatchObject({ delta: SECOND });
    await userEvent.keyboard('{Escape}');
    expect(store.getSnapshot().preview).toBeNull();
    await pointer('pointermove', from.x + 80);
    await pointer('pointerup', from.x + 80);

    expect(clipsOf('video')[0]!.start).toBe(0);
  });

  it('draws the linked partner of a dragged clip with it', async () => {
    withFox();
    await render();
    const audio = () => host!.querySelector<HTMLElement>(`[data-clip-id="${clipsOf('audio')[0]!.id}"]`)!;

    await act(() =>
      store.setPreview({ clipId: clipsOf('video')[0]!.id, delta: SECOND, edge: 'move', trackId: doc().tracks[0]!.id })
    );

    expect(audio().style.left).toBe('40px');
  });

  it('edits the focused clip and the playhead from the keyboard', async () => {
    withFox();
    store.edit((document) => addTrack(document, 'video'));
    store.edit((document) => moveClip(document, document.clips[0]!.id, SECOND));
    await render();
    const frame = SECOND / 24;

    videoClip().focus();
    await userEvent.keyboard('{Enter}');
    expect(store.getSnapshot().selectedId).toBe(clipsOf('video')[0]!.id);

    await userEvent.keyboard('{ArrowRight}');
    expect(clipsOf('video')[0]!.start).toBe(SECOND + frame);
    await userEvent.keyboard('{ArrowLeft}{ArrowLeft}');
    expect(clipsOf('audio')[0]!.start).toBe(SECOND - frame);

    await userEvent.keyboard('{Alt>}{ArrowRight}{/Alt}');
    expect(clipsOf('video')[0]).toMatchObject({ source: { in: frame }, start: SECOND });
    await userEvent.keyboard('{Alt>}{Shift>}{ArrowLeft}{/Shift}{/Alt}');
    expect(clipsOf('video')[0]!.source.out).toBe(4 * SECOND - frame);

    // Down to the next video track, past the audio track between them.
    await userEvent.keyboard('{Alt>}{ArrowDown}{/Alt}');
    expect(clipsOf('video')[0]!.trackId).toBe(doc().tracks[2]!.id);
    expect(document.activeElement).toBe(videoClip());

    host!.querySelector<HTMLElement>('[aria-label="Playhead"]')!.focus();
    await userEvent.keyboard('{ArrowRight}');
    expect(store.getSnapshot().playhead).toBe(frame);
    await userEvent.keyboard('{Shift>}{ArrowRight}{/Shift}');
    expect(store.getSnapshot().playhead).toBe(SECOND + frame);
    await userEvent.keyboard('{Home}');
    expect(store.getSnapshot().playhead).toBe(0);
  });

  it('nudges a clip by a frame in a sequence holding only sound', async () => {
    const start = store.getSnapshot().document;
    const audioTrack = start.tracks.find((track) => track.kind === 'audio')!;
    const result = placeVideo(start, { ...FOX, audio: 'only' }, { start: 0, trackId: audioTrack.id });
    if (!result.ok) {
      throw new Error(JSON.stringify(result.error));
    }
    store.load(result.document);
    await render();
    expect(doc().format).toBeNull();

    host!.querySelector<HTMLElement>('[data-clip-id]')!.focus();
    await userEvent.keyboard('{ArrowRight}');

    expect(clipsOf('audio')[0]!.start).toBe(SECOND / 24);
  });

  it('leaves the selected clip alone when its keys are pressed with focus outside the timeline', async () => {
    withFox();
    await render();
    await act(() => store.select(clipsOf('video')[0]!.id));

    host!.querySelector<HTMLButtonElement>('button')!.focus();
    await run('timeline.deleteClip');
    expect(clipsOf('video')).toHaveLength(1);

    videoClip().focus();
    await run('timeline.deleteClip');
    expect(clipsOf('video')).toHaveLength(0);
  });

  it('saves to the project it shows, and moves its keys and sequence to the next one on a project switch', async () => {
    const registry = () => {
      const handlers = new Map<string, () => unknown>();
      const titles = new Map<string, string>();
      return {
        handlers,
        runtime: {
          commands: {
            register: ({ handler, id }: { handler: () => unknown; id: string }) => {
              handlers.set(id, handler);
              return () => handlers.delete(id);
            },
          },
          hotkeys: {
            register: ({ id, title }: { id: string; title: string }) => {
              titles.set(id, title);
              return () => titles.delete(id);
            },
          },
        },
        titles,
      };
    };
    const projectA = { ...registry(), ...storedProject() };
    const projectB = { ...registry(), ...storedProject() };
    const show = (project: typeof projectA) =>
      act(() =>
        root?.render(
          <Harness>
            <SequenceProjectProvider value={project.port}>
              <TimelineWidgetView runtime={project.runtime} />
            </SequenceProjectProvider>
          </Harness>
        )
      );

    await show(projectA);
    await dragWithMouse(host!.querySelector('button')!, host!.querySelector('[data-timeline-lane]')!);
    await vi.waitFor(() => expect(clipElements()).toHaveLength(2));
    expect(projectA.port.read()).toMatchObject({ clips: [{ source: { videoName: 'fox.mp4' } }, {}] });
    expect(projectA.titles.get('timeline.undo')).toBe('Timeline: Undo');

    await show(projectB);
    expect(clipElements()).toHaveLength(0);
    expect(projectB.port.read()).toBeUndefined();
    expect(projectA.handlers.size).toBe(0);
    expect([...projectB.handlers.keys()]).toContain('timeline.split');

    await show(projectA);
    expect(clipElements()).toHaveLength(2);
    // A server copy applied to this tab (conflict resolution, a load) emptied it: the timeline follows.
    await act(() => projectA.replace({ ...(projectA.port.read() as object), clips: [] }));
    expect(clipElements()).toHaveLength(0);
  });

  it("draws a video clip's first frame, following a trimmed start, and the frames the Clip frames menu picks", async () => {
    withFox();
    await render();
    const frameTimes = (clip: Element) => [...clip.querySelectorAll('img')].map((img) => Number(img.src.split('#')[1]));
    const pick = async (current: string, option: string) => {
      await userEvent.click(button(`Clip frames: ${current}`));
      await userEvent.click(document.querySelector(`[role="menuitemradio"][data-value="${option}"]`)!);
    };
    const audioClip = host!.querySelector(`[data-clip-id="${clipsOf('audio')[0]!.id}"]`)!;

    await vi.waitFor(() => expect(frameTimes(videoClip())).toEqual([0]));
    expect(frameTimes(audioClip)).toEqual([]);

    const rect = videoClip().getBoundingClientRect();
    await dragBy({ x: rect.left + 2, y: rect.top + rect.height / 2 }, 40);
    expect(frameTimes(videoClip())).toEqual([SECOND]);
    await run('timeline.undo');

    // The 4 s clip is 160 px wide at 40 px/s; a 16:9 tile is 76 px.
    await pick('Head', 'headTail');
    expect(frameTimes(videoClip())).toEqual([0, 4 * SECOND - SECOND / 24]);

    await pick('Head and tail', 'filmstrip');
    expect(frameTimes(videoClip())).toEqual([0, (45 * SECOND) / 24, (91 * SECOND) / 24]);
    expect(frameTimes(audioClip)).toEqual([]);

    await pick('Filmstrip', 'none');
    expect(frameTimes(videoClip())).toEqual([]);
  });

  it("draws an audio clip's waveform once its peaks arrive, tapered by a fade, and none on a collapsed track", async () => {
    const table = { peaks: new Uint8Array(1000).fill(255), peaksPerSecond: 100 };
    let arrive = (_table: typeof table) => {};
    const held = new Promise<typeof table>((resolve) => {
      arrive = resolve;
    });
    const fetchPeaks = vi.fn(() => held);
    peaks.fetch = fetchPeaks;
    withFox();
    // A second clip of the same sound shares its read.
    const [sound] = clipsOf('audio');
    store.load({ ...doc(), clips: [...doc().clips, { ...sound!, id: 'again', linkId: null, start: 5 * SECOND }] });
    await render();
    const audioClip = () => host!.querySelector(`[data-clip-id="${sound!.id}"]`)!;
    const waveform = () => audioClip().querySelector('canvas');
    /** Painted rows in the column `seconds` into the clip (40 px/s). */
    const height = (seconds: number) => {
      const canvas = waveform()!;
      const x = Math.floor(seconds * 40 * window.devicePixelRatio);
      const { data } = canvas.getContext('2d')!.getImageData(x, 0, 1, canvas.height);
      return data.filter((_, index) => index % 4 === 3 && data[index]! > 0).length;
    };
    expect(waveform()).toBeNull();

    await act(async () => {
      arrive(table);
      await held;
    });
    await vi.waitFor(() => expect(waveform()).not.toBeNull());
    expect(fetchPeaks).toHaveBeenCalledTimes(1);
    expect(host!.querySelectorAll('canvas[data-waveform]')).toHaveLength(2);
    const full = waveform()!.height;
    expect(height(0.5)).toBe(full);
    expect(height(2)).toBe(full);

    // green.fg: Chakra green.700 on light themes, green.300 on dark ones.
    const colour = () => Array.from(waveform()!.getContext('2d')!.getImageData(0, 0, 1, 1).data.slice(0, 3));
    await act(() => applyThemeToRoot('light'));
    expect(colour()).toEqual([0x11, 0x69, 0x32]);
    await act(() => applyThemeToRoot('classic'));
    expect(colour()).toEqual([0x86, 0xef, 0xac]);

    const fadeIn = {
      ...doc(),
      clips: doc().clips.map((clip) => (clip.id === sound!.id ? { ...clip, fadeIn: SECOND } : clip)),
    };
    await act(() => store.load(fadeIn));
    expect(Math.abs(height(0.5) - full / 2)).toBeLessThanOrEqual(2);
    expect(height(2)).toBe(full);

    await act(() => store.toggleCollapsed(sound!.trackId));
    expect(waveform()).toBeNull();
  });

  it('draws only the scrolled-to part of a long audio clip, where the clip shows it', async () => {
    // A minute of silence with one loud second, 30-31 s into the clip: 1200-1240 px from its left edge at 40 px/s.
    const table = { peaks: new Uint8Array(6000), peaksPerSecond: 100 };
    table.peaks.fill(255, 3000, 3100);
    peaks.fetch = () => Promise.resolve(table);
    const start = store.getSnapshot().document;
    const placed = placeVideo(
      start,
      { ...FOX, audio: 'linked', durationSeconds: 60 },
      { start: 10 * SECOND, trackId: start.tracks[0]!.id }
    );
    if (!placed.ok) {
      throw new Error(JSON.stringify(placed.error));
    }
    store.load(placed.document);
    store.rememberMedia('fox.mp4', 60 * SECOND);
    await render();
    const scroller = host!.querySelector<HTMLElement>('[data-timeline-scroller]')!;
    // The clip starts 400 px in, so its loud second sits 1600-1640 px into the timeline, just inside the left edge.
    await act(() => {
      scroller.scrollLeft = 1590;
      scroller.dispatchEvent(new Event('scroll'));
    });
    const clip = host!.querySelector(`[data-clip-id="${clipsOf('audio')[0]!.id}"]`)!;
    const canvas = await vi.waitFor(() => {
      const found = clip.querySelector('canvas');
      expect(found).not.toBeNull();
      return found!;
    });
    const canvasLeft = canvas.getBoundingClientRect().left - clip.getBoundingClientRect().left;
    expect(canvasLeft).toBeGreaterThan(0);
    expect(canvas.getBoundingClientRect().width).toBeLessThan(2400);
    /** Whether the row `y` of the canvas is painted `px` from the clip's left edge. */
    const painted = (px: number, y = 0) => {
      const x = Math.floor((px - canvasLeft) * window.devicePixelRatio);
      return canvas.getContext('2d')!.getImageData(x, y, 1, 1).data[3]! > 0;
    };
    expect(painted(1220)).toBe(true);
    expect(painted(1180)).toBe(false);
    expect(painted(1260)).toBe(false);
    // Silence still draws the centre line.
    expect(painted(1180, Math.floor(canvas.height / 2))).toBe(true);
  });

  it('gives one clip its own frames and hides its name from the clip menu', async () => {
    withFox();
    await render();
    const frameTimes = () => [...videoClip().querySelectorAll('img')].map((img) => Number(img.src.split('#')[1]));
    const chooseFromClipMenu = async (value: string) => {
      await userEvent.click(videoClip(), { button: 'right', position: { x: 150, y: 10 } });
      const item = await vi.waitFor(() => {
        const found = document.querySelector<HTMLElement>(`[role="menu"][data-state="open"] [data-value="${value}"]`);
        expect(found).not.toBeNull();
        return found!;
      });
      await userEvent.click(item);
      // The menu's exit animation can outlast the default wait on a loaded CI runner.
      await vi.waitFor(() => expect(document.querySelector('[role="menu"][data-state="open"]')).toBeNull(), {
        timeout: 5_000,
      });
    };
    await vi.waitFor(() => expect(frameTimes()).toEqual([0]));

    await chooseFromClipMenu('filmstrip');
    expect(clipsOf('video')[0]!.frames).toBe('filmstrip');
    expect(frameTimes()).toEqual([0, (45 * SECOND) / 24, (91 * SECOND) / 24]);

    await chooseFromClipMenu('default');
    expect(clipsOf('video')[0]).not.toHaveProperty('frames');
    expect(frameTimes()).toEqual([0]);

    await chooseFromClipMenu('toggleName');
    expect(videoClip().textContent).not.toContain('fox.mp4');
    expect(videoClip().getAttribute('aria-label')).toContain('fox.mp4');
    // The link mark stays: it is not part of the name.
    expect(videoClip().querySelector('svg[class*="link"]')).not.toBeNull();
    expect(clipsOf('audio')[0]).not.toHaveProperty('hideName');
  });

  it('keeps a sequence it cannot read out of reach, saying why', async () => {
    const project = storedProject({ schemaVersion: 2, tracks: 'newer' });
    let claimed: string | undefined;
    generation = stubGenerationPort({
      claimInvoke: (claim) => {
        claimed = claim.unavailableReason;
        return () => {};
      },
    });
    await act(() =>
      root?.render(
        <Harness>
          <SequenceProjectProvider value={project.port}>
            <TimelineWidgetView runtime={runtime} />
          </SequenceProjectProvider>
        </Harness>
      )
    );

    expect(host!.textContent).toContain('This sequence needs a newer version of Invoke');
    expect(host!.querySelector('[data-timeline-lane]')).toBeNull();
    expect(commandHandlers.size).toBe(0);
    expect(project.port.read()).toEqual({ schemaVersion: 2, tracks: 'newer' });
    // Invoke into the Video editor says why it cannot run, not that the Timeline is hidden.
    expect(claimed).toContain('This sequence needs a newer version of Invoke');
  });

  it('names the workflow that keeps the project from holding a sequence', async () => {
    const project = storedProject(undefined);
    await act(() =>
      root?.render(
        <Harness>
          <SequenceProjectProvider value={{ ...project.port, blockingWorkflow: () => 'Old upscale' }}>
            <TimelineWidgetView runtime={runtime} />
          </SequenceProjectProvider>
        </Harness>
      )
    );

    expect(host!.textContent).toContain('The workflow “Old upscale” repeats an item id');
    expect(host!.querySelector('[data-timeline-lane]')).toBeNull();
  });
});

describe('generation regions', () => {
  const regionElement = () => host!.querySelector<HTMLElement>('[data-region-id]')!;
  const menuItem = (text: string) =>
    vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
        (candidate) => candidate.textContent?.startsWith(text)
      );
      expect(found).toBeDefined();
      return found!;
    });
  const buttonNamed = (name: string) =>
    vi.waitFor(() => {
      const found = [...host!.querySelectorAll<HTMLButtonElement>('button')].find(
        (button) => button.textContent?.trim() === name || button.getAttribute('aria-label') === name
      );
      expect(found).toBeDefined();
      return found!;
    });
  /** fox.mp4 on V1 and A1 (0-4 s) and a region on V1 from 5 s; or, at 0, a 2 s region alone, in view. */
  const withRegion = (at = 5 * SECOND) => {
    if (at > 0) {
      withFox();
    }
    const region = createFreeRegion(doc().tracks[0]!.id, at, at > 0 ? 5 * SECOND : 2 * SECOND);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    return region.id;
  };

  it('adds a region from the menu of an empty spot on a video lane', async () => {
    withFox();
    await render();
    const lane = host!.querySelector<HTMLElement>(`[data-timeline-lane="${doc().tracks[0]!.id}"]`)!;
    const x = lane.getBoundingClientRect().left + (5 * SECOND * store.getSnapshot().pps) / SECOND;
    const y = lane.getBoundingClientRect().top + 4;

    await act(() =>
      lane.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, clientX: x, clientY: y }))
    );
    await userEvent.click(await menuItem('New generation region'));

    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    const [region] = doc().regions;
    expect(region).toMatchObject({ duration: 5 * SECOND, trackId: doc().tracks[0]!.id });
    expect(Math.abs(region!.start - 5 * SECOND)).toBeLessThan(SECOND / 10);
    expect(store.getSnapshot().selectedId).toBe(region!.id);
    expect(regionElement()).not.toBeNull();
  });

  it("adds a five-second region after the only video track's last clip from the toolbar's Add element menu", async () => {
    withFox();
    await render();
    const [video] = doc().tracks;
    const end = clipEnd(doc().clips.find((clip) => clip.trackId === video!.id)!);

    await userEvent.click(await buttonNamed('Add element'));
    await userEvent.click(await menuItem('Generation region'));

    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    expect(doc().regions[0]).toMatchObject({ duration: 5 * SECOND, start: end, trackId: video!.id });
    expect(store.getSnapshot().selectedId).toBe(doc().regions[0]!.id);
  });

  it('picks the track from a submenu when there are several video tracks', async () => {
    withFox();
    store.edit((current) => addTrack(current, 'video'));
    await render();
    const [first, , second] = doc().tracks;
    expect(second?.kind).toBe('video');

    await userEvent.click(await buttonNamed('Add element'));
    await userEvent.click(await menuItem('Generation region'));
    await userEvent.click(await menuItem(second!.name));

    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    // An empty track: from its start.
    expect(doc().regions[0]).toMatchObject({ duration: 5 * SECOND, start: 0, trackId: second!.id });

    await userEvent.click(await buttonNamed('Add element'));
    await userEvent.click(await menuItem('Generation region'));
    await userEvent.click(await menuItem(second!.name));

    // After the region just made, the track's last element.
    await vi.waitFor(() => expect(doc().regions).toHaveLength(2));
    expect(doc().regions[1]).toMatchObject({ start: 5 * SECOND, trackId: second!.id });
    expect(first!.id).not.toBe(second!.id);
  });

  it('opens the track submenu and leaves it again from the keyboard', async () => {
    withFox();
    store.edit((current) => addTrack(current, 'video'));
    await render();
    const second = doc().tracks[2]!;
    const highlighted = async (text: string) => {
      const item = await menuItem(text);
      await vi.waitFor(() => expect(item.hasAttribute('data-highlighted')).toBe(true));
      return item;
    };

    (await buttonNamed('Add element')).focus();
    await userEvent.keyboard('{Enter}');
    await menuItem('Generation region');
    await userEvent.keyboard('{End}');
    const trigger = await highlighted('Generation region');
    await userEvent.keyboard('{ArrowRight}');
    await highlighted(doc().tracks[0]!.name);
    expect(trigger.getAttribute('aria-expanded')).toBe('true');
    await userEvent.keyboard('{ArrowLeft}');
    await vi.waitFor(() => expect(trigger.getAttribute('aria-expanded')).toBe('false'));
    await userEvent.keyboard('{ArrowRight}');
    await highlighted(doc().tracks[0]!.name);
    await userEvent.keyboard('{ArrowDown}');
    await highlighted(second.name);
    await userEvent.keyboard('{Enter}');

    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    expect(doc().regions[0]).toMatchObject({ start: 0, trackId: second.id });
  });

  it("opens the Gallery picker from the toolbar's Import video item", async () => {
    await render();

    await userEvent.click(await buttonNamed('Add element'));
    await userEvent.click(await menuItem('Import video'));

    // It keeps focus once the menu has closed and handed focus back, so it stays open to pick from.
    await vi.waitFor(() =>
      expect(
        document.querySelector('[role="dialog"][aria-label="Import video"]')?.contains(document.activeElement)
      ).toBe(true)
    );
    await new Promise((resolve) => {
      setTimeout(resolve, 300);
    });
    expect(document.querySelector('[role="dialog"][aria-label="Import video"]')).not.toBeNull();
  });

  it('shows the length a region covers while its end is dragged', async () => {
    withRegion(0);
    await render();
    const handle = regionElement().querySelector('[data-handle]')!.getBoundingClientRect();
    const at = { clientX: handle.left + handle.width / 2, clientY: handle.top + handle.height / 2 };
    const pointer = (type: string, dx: number) =>
      act(() =>
        regionElement().dispatchEvent(
          new PointerEvent(type, {
            ...at,
            bubbles: true,
            button: 0,
            clientX: at.clientX + dx,
            isPrimary: true,
            pointerId: 1,
          })
        )
      );

    await pointer('pointerdown', 0);
    await pointer('pointermove', store.getSnapshot().pps);
    expect(host!.querySelector('[data-resize-readout]')!.textContent).toBe('00:03.00');
    await pointer('pointerup', store.getSnapshot().pps);
    expect(host!.querySelector('[data-resize-readout]')).toBeNull();
  });

  it('keys a region from an image dropped on it, then removes the keyframe from the menu its thumbnail opens', async () => {
    const regionId = withRegion(0);
    await render();

    // Dropped at the region's right edge, the image becomes its end keyframe.
    await dragWithMouse(await buttonNamed('key'), regionElement().querySelector('[data-handle]')!);
    await vi.waitFor(() =>
      expect(doc().regions[0]!.keyframes).toEqual([
        expect.objectContaining({ at: 2 * SECOND, image: { imageName: 'key.png' } }),
      ])
    );
    expect(host!.querySelector('[data-keyframe-id]')).not.toBeNull();

    // Right-clicking the keyframe's thumbnail opens the region's menu, not the browser's own.
    const rightClick = new MouseEvent('contextmenu', { bubbles: true, cancelable: true });
    await act(() => host!.querySelector('[data-keyframe-id]')!.dispatchEvent(rightClick));
    expect(rightClick.defaultPrevented).toBe(true);
    await userEvent.click(await menuItem('Remove end keyframe'));
    await vi.waitFor(() => expect(doc().regions.find((region) => region.id === regionId)!.keyframes).toEqual([]));
  });

  it('queues one run per segment, aimed at that segment, with the Video panel model', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({
      submit,
      videoValues: { ...createDefaultVideoWidgetValues([WAN]), positivePrompt: 'a fox runs' },
    });
    const regionId = withRegion();
    store.select(regionId);
    await render();

    await userEvent.click(await buttonNamed('Generate a video take'));

    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    const region = doc().regions[0]!;
    expect(submit.mock.calls[0]![0]).toEqual([
      {
        target: { regionId, segmentId: region.segments[0]!.id, sequenceId: doc().id },
        values: expect.objectContaining({ firstFrameImage: null, positivePrompt: 'a fox runs' }),
      },
    ]);
  });

  it('lends the main Invoke its Generate while selected, and takes it back once deselected', async () => {
    const submit = vi.fn();
    type Claim = Parameters<SequenceGenerationPort['claimInvoke']>[0];
    let claim: Claim | null = null;
    let claims = 0;
    generation = stubGenerationPort({
      claimInvoke: (next: Claim) => {
        claim = next;
        claims += 1;
        return () => {
          if (claim === next) {
            claim = null;
          }
        };
      },
      // What the panel holds now, ahead of the render's deferred values: Invoke flushes a draft and runs at once.
      readVideoValues: () => ({ ...createDefaultVideoWidgetValues([WAN]), positivePrompt: 'a fox jumps' }),
      submit,
      videoValues: { ...createDefaultVideoWidgetValues([WAN]), positivePrompt: 'a fox runs' },
    });
    const show = (value: SequenceGenerationPort) =>
      act(() =>
        root?.render(
          <Harness>
            <SequenceGenerationProvider value={value}>
              <TimelineStoreProvider value={store}>
                <TimelineEditor runtime={runtime} />
              </TimelineStoreProvider>
            </SequenceGenerationProvider>
          </Harness>
        )
      );
    const regionId = withRegion();
    store.select(regionId);
    await show(generation);

    await vi.waitFor(() => expect(claim).not.toBeNull());
    const held = claim as Claim | null;
    expect(held).toMatchObject({
      description: 'Invoke generates into the selected timeline region (Generate a video take).',
      unavailableReason: undefined,
    });
    await act(() => held!.run(true));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]).toEqual([
      [
        expect.objectContaining({
          target: expect.objectContaining({ regionId }),
          values: expect.objectContaining({ positivePrompt: 'a fox jumps' }),
        }),
      ],
      true,
    ]);

    // The same words keep the claim; other words publish a new one in its place.
    await show({ ...generation });
    expect(claims).toBe(1);
    // The run saved the panel's values on the region, so its own batch count now names its Generate.
    const region = doc().regions.find((candidate) => candidate.id === regionId)!;
    expect(region.settings).toMatchObject({ batchCount: 1 });
    await act(() =>
      store.edit((current) =>
        setRegionSettings(current, regionId, { ...(region.settings as object), batchCount: 2 }, region.prompt)
      )
    );
    expect(claims).toBe(2);
    expect((claim as Claim | null)?.description).toContain('Generate 2 video takes');

    await act(() => store.select(null));
    expect(claim).not.toBeNull();
    expect((claim as Claim | null)?.description).not.toBe(held!.description);
  });

  it('with nothing selected, lends the main Invoke a new region at the playhead, on a new video track', async () => {
    const submit = vi.fn();
    type Claim = Parameters<SequenceGenerationPort['claimInvoke']>[0];
    let claim: Claim | null = null;
    generation = stubGenerationPort({
      claimInvoke: (next: Claim) => {
        claim = next;
        return () => {
          if (claim === next) {
            claim = null;
          }
        };
      },
      submit,
      videoValues: { ...createDefaultVideoWidgetValues([WAN]), positivePrompt: 'a fox runs' },
    });
    // V1 holds the fox, so no video track is empty.
    withFox();
    store.setPlayhead(SECOND + 20_000);
    await render();

    await vi.waitFor(() => expect(claim).not.toBeNull());
    const held = claim as Claim | null;
    expect(held).toMatchObject({
      description: 'Invoke adds a timeline region at the playhead and generates into it.',
      unavailableReason: undefined,
    });
    await act(() => held!.run(true));

    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    const [region] = doc().regions;
    // On the 24 fps grid: 1 s and 20 000 ticks is nearest frame 25.
    expect(region).toMatchObject({ keyframes: [], kind: 'free', start: 25 * 30_000 });
    // After the last video track, above the sound.
    expect(doc().tracks.map((track) => track.name)).toEqual(['V1', 'V2', 'A1']);
    expect(doc().tracks[1]).toMatchObject({ id: region!.trackId, kind: 'video' });
    expect(store.getSnapshot().selectedId).toBe(region!.id);
    expect(submit.mock.calls[0]).toEqual([
      [
        expect.objectContaining({
          target: expect.objectContaining({ regionId: region!.id }),
          values: expect.objectContaining({ positivePrompt: 'a fox runs' }),
        }),
      ],
      true,
    ]);
    // The track and the region came in one edit.
    await act(() => store.undo());
    expect(doc().regions).toHaveLength(0);
    expect(doc().tracks.map((track) => track.name)).not.toContain('V2');
  });

  it('leaves the timeline as it was when a start image for the new region is gone', async () => {
    const notice = vi.spyOn(toaster, 'create');
    const submit = vi.fn();
    type Claim = Parameters<SequenceGenerationPort['claimInvoke']>[0];
    let claim: Claim | null = null;
    generation = stubGenerationPort({
      claimInvoke: (next: Claim) => {
        claim = next;
        return () => {};
      },
      submit,
      videoValues: {
        ...createDefaultVideoWidgetValues([WAN]),
        firstFrameImage: { height: 720, image_name: 'gone.png', width: 1280 },
      },
    });
    withFox();
    const before = doc();
    const gone = Promise.reject(new Error('gone'));
    gone.catch(() => {});
    imageGate.wait = gone;
    await render();

    await vi.waitFor(() => expect(claim).not.toBeNull());
    await act(() => (claim as Claim | null)!.run(false));

    expect(notice).toHaveBeenCalledWith(
      expect.objectContaining({ title: 'A keyframe image is no longer in the gallery' })
    );
    expect(doc()).toBe(before);
    expect(submit).not.toHaveBeenCalled();
  });

  it('publishes its claim anew only when its words change, on the latest panel, without dropping a run under way', async () => {
    const submit = vi.fn();
    const claims: Parameters<SequenceGenerationPort['claimInvoke']>[0][] = [];
    const released: string[] = [];
    const WAN_I2V_ONLY = { ...WAN, key: 'wan-i2v', variant: 'i2v_a14b' } as ModelConfig;
    const panel = (positivePrompt: string, model = WAN_I2V_ONLY) => ({
      ...createDefaultVideoWidgetValues([model]),
      firstFrameImage: { height: 720, image_name: 'start.png', width: 1280 },
      positivePrompt,
    });
    const port = (prompt: string, overrides: Partial<SequenceGenerationPort> = {}) =>
      stubGenerationPort({
        claimInvoke,
        submit,
        videoValues: panel(prompt),
        ...overrides,
      });
    const claimInvoke: SequenceGenerationPort['claimInvoke'] = (next) => {
      claims.push(next);
      return () => released.push(next.description);
    };
    const show = (value: SequenceGenerationPort) =>
      act(() =>
        root?.render(
          <Harness>
            <SequenceGenerationProvider value={value}>
              <TimelineStoreProvider value={store}>
                <TimelineEditor runtime={runtime} />
              </TimelineStoreProvider>
            </SequenceGenerationProvider>
          </Harness>
        )
      );
    withFox();
    await show(port('a fox runs'));
    await vi.waitFor(() => expect(claims).toHaveLength(1));

    // The same words: the claim held runs what the panel holds now.
    await show(port('a fox jumps'));
    expect(claims).toHaveLength(1);
    let release = () => {};
    imageGate.wait = new Promise<void>((resolve) => {
      release = resolve;
    });
    const running = claims[0]!.run(false);

    // Other words while its start image is looked up: a new claim, and the run goes on.
    await show(port('a fox jumps', { validate: () => ['no'] }));
    expect(claims).toHaveLength(2);
    expect(claims[1]!.unavailableReason).toBeDefined();
    await show(port('a fox jumps'));
    expect(claims).toHaveLength(3);
    expect(released).toHaveLength(2);
    await act(async () => {
      release();
      await running;
    });
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]![0][0].values.positivePrompt).toBe('a fox jumps');

    await act(() => root?.render(<div />));
    expect(released).toHaveLength(claims.length);
  });

  it('adds and queues nothing when the timeline closes while the new region’s start image is looked up', async () => {
    const submit = vi.fn();
    type Claim = Parameters<SequenceGenerationPort['claimInvoke']>[0];
    let claim: Claim | null = null;
    generation = stubGenerationPort({
      claimInvoke: (next: Claim) => {
        claim = next;
        return () => {};
      },
      submit,
      videoValues: {
        ...createDefaultVideoWidgetValues([{ ...WAN, key: 'wan-i2v', variant: 'i2v_a14b' } as ModelConfig]),
        firstFrameImage: { height: 720, image_name: 'start.png', width: 1280 },
      },
    });
    withFox();
    const before = doc();
    let release = () => {};
    imageGate.wait = new Promise<void>((resolve) => {
      release = resolve;
    });
    await render();
    await vi.waitFor(() => expect(claim).not.toBeNull());

    const running = (claim as Claim | null)!.run(false);
    await act(() => root?.render(<div />));
    await act(async () => {
      release();
      await running;
    });

    expect(doc()).toBe(before);
    expect(submit).not.toHaveBeenCalled();
  });

  it('stages a routed take, accepts it with its sound, and discards it again', async () => {
    withRegion();
    const project = storedProject(doc());
    await act(() =>
      root?.render(
        <Harness>
          <SequenceProjectProvider value={project.port}>
            <TimelineWidgetView runtime={runtime} />
          </SequenceProjectProvider>
        </Harness>
      )
    );
    const stored = () => project.port.read() as ReturnType<typeof doc>;
    const region = stored().regions[0]!;
    await act(() => regionElement().focus());

    // What the workbench does when the run's video arrives.
    project.replace(
      addSegmentCandidates(
        stored(),
        { regionId: region.id, segmentId: region.segments[0]!.id, sequenceId: stored().id },
        'queue-1',
        [{ index: 0, videoName: 'take.mp4' }],
        (index) => 7 + index
      )
    );
    await buttonNamed('Take 1, seed 7');
    expect(regionElement().textContent).toContain('1 staged');

    sound.hasAudio = true;
    await userEvent.click(await buttonNamed('Accept'));
    await vi.waitFor(() => expect(stored().regions[0]!.segments[0]!.acceptedCandidateId).toBe('candidate-take.mp4'));
    expect(stored().clips.filter((clip) => clip.source.videoName === 'take.mp4')).toEqual([
      expect.objectContaining({
        linkId: null,
        source: expect.objectContaining({ stream: 'audio' }),
        start: 5 * SECOND,
      }),
    ]);
    expect(regionElement().textContent).toContain('Accepted');

    await userEvent.click(await buttonNamed('Discard all'));
    await vi.waitFor(() => expect(stored().regions[0]!.segments[0]!.candidates).toEqual([]));
    expect(stored().regions[0]!.segments[0]!.acceptedCandidateId).toBeNull();
    expect(stored().clips.some((clip) => clip.source.videoName === 'take.mp4')).toBe(false);
  });

  it('previews the take that is double-clicked in the strip, accepting nothing', async () => {
    const regionId = withRegion();
    const segmentId = doc().regions.find((region) => region.id === regionId)!.segments[0]!.id;
    store.edit((current) => ({
      blockedRegionIds: [],
      document: addSegmentCandidates(
        current,
        { regionId, segmentId, sequenceId: current.id },
        'q',
        [
          { index: 0, videoName: 'a.mp4' },
          { index: 1, videoName: 'b.mp4' },
        ],
        (index) => 7 + index
      ) as ReturnType<typeof doc>,
      ok: true,
    }));
    store.select(regionId);
    await render();

    const before = doc();
    // Not the take shown by default, which is the newest.
    await userEvent.dblClick(await buttonNamed('Take 1, seed 7'));
    await vi.waitFor(() =>
      expect(store.getSnapshot().audition).toMatchObject({
        candidateId: 'candidate-a.mp4',
        document: { id: before.id },
      })
    );
    expect(doc()).toBe(before);
  });

  it('previews a region double-clicked low in the lanes, pressing nothing in the strip; not after a drag or on its edge', async () => {
    for (let count = 0; count < 4; count += 1) {
      store.edit((current) => addTrack(current, 'video'));
    }
    const region = createFreeRegion(doc().tracks[4]!.id, 0, 2 * SECOND);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    const segmentId = doc().regions[0]!.segments[0]!.id;
    store.edit((current) => ({
      blockedRegionIds: [],
      document: addSegmentCandidates(
        current,
        { regionId: region.id, segmentId, sequenceId: current.id },
        'q',
        [{ index: 0, videoName: 'a.mp4' }],
        () => 1
      ) as ReturnType<typeof doc>,
      ok: true,
    }));
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([WAN]) });
    await render();
    const before = doc();
    const audition = () => store.getSnapshot().audition;

    await userEvent.dblClick(regionElement().querySelector('[data-handle]')!);
    expect(audition()).toBeNull();

    await act(() => store.select(null));
    await userEvent.dblClick(regionElement());
    await vi.waitFor(() => expect(audition()?.document).toBeTruthy());
    expect(doc()).toBe(before);
    expect(submit).not.toHaveBeenCalled();

    // A click and a quick drag is a double-click to the browser.
    await act(() => store.endAudition());
    await userEvent.click(regionElement());
    const { x, y } = center(regionElement());
    const fire = (type: string, dx: number) =>
      act(
        () =>
          void regionElement().dispatchEvent(
            new PointerEvent(type, { bubbles: true, button: 0, clientX: x + dx, clientY: y, pointerId: 1 })
          )
      );
    await fire('pointerdown', 0);
    await fire('pointermove', 40);
    await fire('pointerup', 40);
    await fire('dblclick', 40);
    expect(doc().regions[0]!.start).toBeGreaterThan(0);
    expect(audition()).toBeNull();
  });

  it('converts a region whose take is accepted into a clip linked to its sound, and undoes back to the region', async () => {
    const regionId = withRegion();
    const segmentId = doc().regions[0]!.segments[0]!.id;
    store.edit((current) => ({
      blockedRegionIds: [],
      document: addSegmentCandidates(
        current,
        { regionId, segmentId, sequenceId: current.id },
        'q',
        [{ index: 0, videoName: 'take.mp4' }],
        () => 1
      ) as ReturnType<typeof doc>,
      ok: true,
    }));
    await render();
    const openMenu = () =>
      act(() => regionElement().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));

    await openMenu();
    const waiting = await menuItem('Convert to clip');
    expect(waiting.getAttribute('aria-disabled')).toBe('true');
    expect(waiting.textContent).toContain('Accept a take for every part first');
    await userEvent.keyboard('{Escape}');

    store.edit((current) => acceptCandidate(current, regionId, segmentId, 'candidate-take.mp4', 3 * SECOND));
    const before = doc();
    await openMenu();
    await userEvent.click(await menuItem('Convert to clip'));

    await vi.waitFor(() => expect(doc().regions).toEqual([]));
    const picture = clipsOf('video').find((clip) => clip.source.videoName === 'take.mp4')!;
    const takeSound = clipsOf('audio').find((clip) => clip.source.videoName === 'take.mp4')!;
    // The gallery says the take runs 4 s; the 5 s region showed all of it.
    expect(picture).toMatchObject({ source: { in: 0, out: 4 * SECOND }, start: 5 * SECOND });
    expect(picture.linkId).not.toBeNull();
    expect(takeSound.linkId).toBe(picture.linkId);
    expect(store.getSnapshot().selectedId).toBe(picture.id);

    await run('timeline.undo');
    expect(doc()).toEqual(before);
  });

  it('shows a running take’s preview and the queue’s message on its part, cut to fit, until the run ends', async () => {
    const regionId = withRegion();
    const segmentId = doc().regions.find((region) => region.id === regionId)!.segments[0]!.id;
    const runProgress = createKeyedTransientStoreCore<string, RunProgress>();
    runProgress.set('run-1', { fraction: null, image: null, message: null, waiting: true });
    const port = stubGenerationPort({ pending: [{ queueItemId: 'run-1', segmentId }], runProgress });
    // Its own provider: Harness reads `generation` once.
    const renderWith = (value: SequenceGenerationPort) =>
      act(() =>
        root?.render(
          <Harness>
            <SequenceGenerationProvider value={value}>
              <TimelineStoreProvider value={store}>
                <TimelineEditor runtime={runtime} />
              </TimelineStoreProvider>
            </SequenceGenerationProvider>
          </Harness>
        )
      );
    await renderWith(port);
    const badge = () => regionElement().querySelector<HTMLElement>('[data-segment-status]');
    expect(badge()!.textContent).toBe('Waiting to start');
    const fill = () => regionElement().querySelector<HTMLElement>('[data-segment-run]');
    expect(fill()).toBeNull();

    const message = 'Denoising step 12 of 40 on the high-noise expert with the long prompt still loading';
    const dataUrl = 'data:image/gif;base64,R0lGODlhAQABAIAAAP8AAP///ywAAAAAAQABAAACAkQBADs=';
    await act(() =>
      runProgress.set('run-1', { fraction: null, image: { dataUrl, height: 90, width: 160 }, message, waiting: false })
    );
    expect(badge()!.title).toBe(message);
    expect(fill()!.dataset.segmentRun).toBe('sweep');
    expect(getComputedStyle(fill()!).animationName).toBe('wb-status-sweep');
    document.documentElement.dataset.reduceMotion = 'true';
    expect(getComputedStyle(fill()!).animationName).toBe('none');
    delete document.documentElement.dataset.reduceMotion;
    const at = (fraction: number) =>
      act(() => runProgress.set('run-1', { fraction, image: null, message, waiting: false }));
    const part = regionElement().querySelector('[data-segment-fill]')!.getBoundingClientRect();
    await at(0.6);
    const growing = fill();
    await at(0.8);
    expect(fill()).toBe(growing);
    // Back to an earlier step in a new element: the old one would slide back.
    await at(0.5);
    expect(fill()).not.toBe(growing);
    expect(fill()!.dataset.segmentRun).toBe('fill');
    expect(fill()!.getBoundingClientRect().right - part.left).toBeCloseTo(part.width / 2, 0);
    await at(1);
    expect(fill()!.dataset.segmentRun).toBe('sweep');
    await act(() =>
      runProgress.set('run-1', { fraction: null, image: { dataUrl, height: 90, width: 160 }, message, waiting: false })
    );
    const text = badge()!.querySelector('p')!;
    expect(text.scrollWidth).toBeGreaterThan(text.clientWidth);
    expect(getComputedStyle(text).textOverflow).toBe('ellipsis');
    expect(regionElement().getAttribute('aria-describedby')).toBe(badge()!.id);
    expect(regionElement().querySelector<HTMLImageElement>('[data-segment-progress]')!.src).toBe(dataUrl);

    // The run finished: the queue no longer lists it.
    runProgress.delete('run-1');
    await renderWith({ ...port, pending: [] });
    expect(regionElement().querySelector('[data-segment-progress]')).toBeNull();
    expect(fill()).toBeNull();
    expect(badge()).toBeNull();
  });

  it('shows the run that is running when a newer one waits behind it', async () => {
    const regionId = withRegion();
    const segmentId = doc().regions.find((region) => region.id === regionId)!.segments[0]!.id;
    const runProgress = createKeyedTransientStoreCore<string, RunProgress>();
    runProgress.set('newer', { fraction: null, image: null, message: null, waiting: true });
    runProgress.set('older', { fraction: null, image: null, message: 'Denoising 5/30', waiting: false });
    // The queue lists the newest run first.
    generation = stubGenerationPort({
      pending: [
        { queueItemId: 'newer', segmentId },
        { queueItemId: 'older', segmentId },
      ],
      runProgress,
    });
    store.select(regionId);
    await render();

    expect(regionElement().querySelector('[data-segment-status]')!.textContent).toBe('Denoising 5/30');
    expect(host!.textContent).toContain('Denoising 5/30');
    expect(host!.textContent).not.toContain('Waiting to start');

    // The newer one starts while the older is still listed: the part follows it.
    await act(() =>
      runProgress.set('newer', { fraction: null, image: null, message: 'Denoising 1/30', waiting: false })
    );
    await act(() => runProgress.set('older', { fraction: null, image: null, message: null, waiting: true }));
    expect(regionElement().querySelector('[data-segment-status]')!.textContent).toBe('Denoising 1/30');
  });

  it('stops the region’s queued runs, quietly, once it is deleted or converted', async () => {
    const regionId = withRegion();
    const segmentId = doc().regions.find((region) => region.id === regionId)!.segments[0]!.id;
    store.edit((current) => ({
      blockedRegionIds: [],
      document: addSegmentCandidates(
        current,
        { regionId, segmentId, sequenceId: current.id },
        'q',
        [{ index: 0, videoName: 'take.mp4' }],
        () => 1
      ) as ReturnType<typeof doc>,
      ok: true,
    }));
    store.edit((current) => acceptCandidate(current, regionId, segmentId, 'candidate-take.mp4', null));
    const cancel = vi.fn();
    generation = stubGenerationPort({ cancel, pending: [{ queueItemId: 'run-1', segmentId }] });
    await render();
    const openMenu = () =>
      act(() => regionElement().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));

    await openMenu();
    await userEvent.click(await menuItem('Convert to clip'));
    await vi.waitFor(() => expect(cancel).toHaveBeenCalledExactlyOnceWith(['run-1'], true));

    await run('timeline.undo');
    cancel.mockClear();
    await openMenu();
    await userEvent.click(await menuItem('Delete region'));
    await vi.waitFor(() => expect(cancel).toHaveBeenCalledExactlyOnceWith(['run-1'], true));
  });

  it("draws an accepted take's frames in the Clip frames mode, as a clip does", async () => {
    const regionId = withRegion();
    offerAndAccept(regionId);
    await render();
    const frameTimes = () =>
      [...regionElement().querySelectorAll('img')]
        .filter((img) => img.src.includes('#'))
        .map((img) => Number(img.src.split('#')[1]));

    await vi.waitFor(() => expect(frameTimes()).toEqual([0]));
    // The 5 s region is 200 px wide at 40 px/s; a 16:9 tile is 76 px.
    await act(() => store.setClipFrames('headTail'));
    await vi.waitFor(() => expect(frameTimes()).toEqual([0, 5 * SECOND - SECOND / 24]));
    await act(() => store.setClipFrames('filmstrip'));
    await vi.waitFor(() => expect(frameTimes()).toEqual([0, (45 * SECOND) / 24, (91 * SECOND) / 24]));
    await act(() => store.setClipFrames('none'));
    await vi.waitFor(() => expect(frameTimes()).toEqual([]));
  });

  it('says Accept stops the segment’s takes still generating, and stops them quietly when it accepts', async () => {
    const regionId = withRegion();
    const segmentId = doc().regions.find((region) => region.id === regionId)!.segments[0]!.id;
    store.edit((current) => ({
      blockedRegionIds: [],
      document: addSegmentCandidates(
        current,
        { regionId, segmentId, sequenceId: current.id },
        'q',
        [{ index: 0, videoName: 'take.mp4' }],
        () => 1
      ) as ReturnType<typeof doc>,
      ok: true,
    }));
    const cancel = vi.fn();
    generation = stubGenerationPort({
      cancel,
      pending: [
        { queueItemId: 'run-1', segmentId },
        { queueItemId: 'run-2', segmentId },
        { queueItemId: 'other', segmentId: 'another-segment' },
      ],
    });
    store.select(regionId);
    await render();

    const accept = await buttonNamed('Accept');
    const description = document.getElementById(accept.getAttribute('aria-describedby') ?? '');
    expect(description?.textContent).toBe('Accepting stops the 2 takes still generating');
    await userEvent.click(accept);
    await vi.waitFor(() => expect(doc().regions[0]!.segments[0]!.acceptedCandidateId).toBe('candidate-take.mp4'));
    expect(cancel).toHaveBeenCalledExactlyOnceWith(['run-1', 'run-2'], true);
    // The runs are still listed here, but an accepted take's Accept is disabled and stops nothing.
    const accepted = await vi.waitFor(async () => {
      const button = await buttonNamed('Accept');
      expect(button.disabled).toBe(true);
      return button;
    });
    expect(accepted.hasAttribute('aria-describedby')).toBe(false);
  });

  describe('a keyframe’s pinned preview', () => {
    const removeShown = () =>
      [...document.querySelectorAll('button')].some((button) => button.textContent?.trim() === 'Remove');
    const settle = () =>
      new Promise<void>((resolve) => {
        // Past the hover card's open and close delays.
        setTimeout(resolve, 600);
      });
    const withKeyframe = async () => {
      const region = createFreeRegion(doc().tracks[0]!.id, 0, 2 * SECOND, [
        { at: 0, id: 'k0', image: { imageName: 'a.png' }, link: null, sourceChanged: false },
      ]);
      store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
      await render();
      return buttonNamed('Keyframe at 00:00.00');
    };

    it('opens from the keyboard with focus on Remove, stays, and closes on Escape back to the keyframe', async () => {
      const keyframe = await withKeyframe();

      await act(() => keyframe.focus());
      await userEvent.keyboard('{Enter}');
      await vi.waitFor(() => expect(document.activeElement?.textContent?.trim()).toBe('Remove'));
      expect(document.querySelector('[role="dialog"][data-state="open"]')).not.toBeNull();
      expect(document.activeElement!.closest('[role="dialog"]')?.getAttribute('aria-label')).toBe(
        'Keyframe at 00:00.00'
      );
      await settle();
      expect(document.activeElement?.textContent?.trim()).toBe('Remove');
      // Pinned, the hover preview (focus opened it) gives way: one preview, one Remove.
      expect([...document.querySelectorAll('button')].filter((b) => b.textContent?.trim() === 'Remove')).toHaveLength(
        1
      );

      await userEvent.keyboard('{Escape}');
      await vi.waitFor(() => expect(document.activeElement).toBe(keyframe));
      // Focus back on the keyframe shows the hover preview again, but no longer pinned.
      await vi.waitFor(() => expect(document.querySelector('[role="dialog"][data-state="open"]')).toBeNull());

      await userEvent.keyboard(' ');
      const remove = await vi.waitFor(() => {
        expect(document.activeElement?.textContent?.trim()).toBe('Remove');
        return document.activeElement as HTMLButtonElement;
      });
      await userEvent.keyboard('{Enter}');
      await vi.waitFor(() => expect(doc().regions[0]!.keyframes).toEqual([]));
      expect(remove.isConnected).toBe(false);
      expect(document.activeElement).toBe(regionElement());
    });

    it('closes on a click outside once the pointer has left it', async () => {
      await userEvent.click(await withKeyframe());
      await vi.waitFor(() => expect(removeShown()).toBe(true));
      await commands.resetBrowserPointer();
      await settle();
      expect(removeShown()).toBe(true);

      await userEvent.click(document.body, { position: { x: 5, y: 5 } } as never);
      await vi.waitFor(() => expect(removeShown()).toBe(false));
    });

    it('closes once focus leaves it, so Escape there acts on what has focus', async () => {
      await userEvent.click(await withKeyframe());
      await vi.waitFor(() => expect(removeShown()).toBe(true));
      await commands.resetBrowserPointer();
      await settle();

      await act(() => regionElement().focus());
      await userEvent.keyboard('{Escape}');
      await vi.waitFor(() => expect(removeShown()).toBe(false));
      expect(document.activeElement).toBe(regionElement());
    });
  });

  it('says to convert a region that follows a clip before adding a transition to it', async () => {
    withRegion(4 * SECOND);
    await render();

    await act(() => videoClip().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    const dissolve = await menuItem('Dissolve');
    expect(dissolve.getAttribute('aria-disabled')).toBe('true');
    expect(dissolve.textContent).toContain('Convert the generation region to a clip to add a transition.');
  });
});

describe('range spans', () => {
  const field = (name: string) => host!.querySelector<HTMLInputElement>(`input[aria-label="${name}"]`);
  const typeInto = async (name: string, text: string) => {
    await userEvent.clear(field(name)!);
    await userEvent.type(field(name)!, `${text}{Enter}`);
  };

  it('selects part of a clip with the range tool, shows and takes its exact edges, and lets Escape clear it', async () => {
    withFox();
    await render();
    await userEvent.click(button('Range'));
    const rect = videoClip().getBoundingClientRect();
    const pps = store.getSnapshot().pps;
    await dragBy({ x: rect.left + pps, y: rect.top + rect.height / 2 }, pps);

    await vi.waitFor(() =>
      expect(store.getSnapshot().span).toEqual({ itemId: clipsOf('video')[0]!.id, end: 2 * SECOND, start: SECOND })
    );
    expect(doc().clips).toHaveLength(2);
    expect(field('Selection start')!.value).toBe('00:01.00');
    expect(field('Selection end')!.value).toBe('00:02.00');

    await typeInto('Selection end', '00:02.12');
    await vi.waitFor(() => expect(store.getSnapshot().span?.end).toBe(2.5 * SECOND));
    expect(field('Selection end')!.value).toBe('00:02.12');
    await typeInto('Selection end', 'soon');
    expect(store.getSnapshot().span?.end).toBe(2.5 * SECOND);
    expect(field('Selection end')!.value).toBe('00:02.12');
    expect(store.getSnapshot().past).toHaveLength(0);

    await act(() => videoClip().focus());
    await userEvent.keyboard('{Escape}');
    expect(store.getSnapshot().span).toBeNull();
    expect(field('Selection start')).toBeNull();
  });

  it('marks in to out with a range drag on the ruler or an empty spot, as one undoable edit; a click only seeks', async () => {
    withFox();
    await render();
    const { pps } = store.getSnapshot();
    const ruler = playhead().getBoundingClientRect();
    const onRuler = (seconds: number) => ({ x: ruler.left + seconds * pps, y: ruler.top + 12 });
    const onLane = (seconds: number) => ({ x: ruler.left + seconds * pps, y: center(lane(0)).y });

    await dragBy(onRuler(1), pps);
    expect(store.getSnapshot().playhead).toBe(2 * SECOND);
    expect(doc().inOut).toBeNull();

    await userEvent.click(button('Range'));
    await dragBy(onRuler(1), 2);
    expect(store.getSnapshot()).toMatchObject({ document: { inOut: null }, playhead: SECOND });

    await dragBy(onRuler(1), 2 * pps);
    expect(store.getSnapshot()).toMatchObject({ playhead: SECOND, span: null });
    expect(doc().inOut).toEqual({ end: 3 * SECOND, start: SECOND });
    expect(store.getSnapshot().past).toHaveLength(1);

    // Wholly past the content there is nothing to mark.
    await dragBy(onRuler(5), pps);
    expect(doc().inOut).toEqual({ end: 3 * SECOND, start: SECOND });

    // Backwards from past the last clip: the range stops at the content's end.
    await dragBy(onLane(5), -3 * pps);
    expect(doc().inOut).toEqual({ end: 4 * SECOND, start: 2 * SECOND });
    await act(() => store.undo());
    expect(doc().inOut).toEqual({ end: 3 * SECOND, start: SECOND });

    await dragBy(onLane(1), pps);
    expect(store.getSnapshot().span).toMatchObject({ end: 2 * SECOND, start: SECOND });
    expect(doc().inOut).toEqual({ end: 3 * SECOND, start: SECOND });
  });

  it('previews a range drag over the lanes until Escape, a lost release or a tool switch cancels it', async () => {
    withFox();
    await render();
    await userEvent.click(button('Range'));
    const { pps } = store.getSnapshot();
    const target = lane(0) as HTMLElement;
    const { left } = target.getBoundingClientRect();
    const tint = () => host!.querySelector('[data-testid="timeline-in-out-tint"]');
    const pointer = (type: string, seconds: number, buttons = 1) =>
      act(
        () =>
          void target.dispatchEvent(
            new PointerEvent(type, { bubbles: true, buttons, clientX: left + seconds * pps, pointerId: 1 })
          )
      );
    const cancels = [
      () => userEvent.keyboard('{Escape}'),
      () => pointer('pointermove', 8, 0),
      () => act(() => store.setTool('split')),
    ];
    for (const cancelDrag of cancels) {
      // A real press focuses the lane, which then takes Escape.
      target.focus();
      await pointer('pointerdown', 5);
      await pointer('pointermove', 2);
      expect(tint()!.getBoundingClientRect().width).toBeCloseTo(2 * pps);
      await cancelDrag();
      expect(tint()).toBeNull();
      await pointer('pointermove', 1);
      expect(tint()).toBeNull();
      await pointer('pointerup', 1, 0);
    }
    expect(doc().inOut).toBeNull();
    expect(store.getSnapshot().past).toHaveLength(0);
  });

  it('takes both a typed region start and the handle drag whose press commits it', async () => {
    const region = createFreeRegion(doc().tracks[0]!.id, 5 * SECOND, 2 * SECOND);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    store.edit((current) => setInOut(current, { end: 4 * SECOND, start: SECOND }));
    store.select(region.id);
    await render();
    const start = field('Region start')!;
    await userEvent.clear(start);
    await userEvent.type(start, '00:06.00');
    const handle = host!.querySelector('[data-edge="end"]')!;
    await dragBy(center(handle), -store.getSnapshot().pps);
    expect(doc().regions[0]!.start).toBe(6 * SECOND);
    expect(doc().inOut!.start).toBe(SECOND);
    expect(Math.abs(doc().inOut!.end - 3 * SECOND)).toBeLessThan(SECOND / 10);
  });

  it('regenerates the selection: the picture is cut, the sound kept, and a take in it brings no sound', async () => {
    withFox();
    const audio = clipsOf('audio')[0]!;
    const video = clipsOf('video')[0]!;
    store.setSpan({ itemId: video.id, end: 2 * SECOND, start: SECOND });
    await render();
    const first = uploads.count;
    const notice = vi.spyOn(toaster, 'create');

    await act(() =>
      host!
        .querySelector('[data-span]')!
        .dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }))
    );
    const item = await vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
        (candidate) => candidate.textContent?.startsWith('Regenerate selection')
      );
      expect(found).toBeDefined();
      return found!;
    });
    await userEvent.click(item);

    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    // The sound plays on as it was, unlinked so neither picture piece carries it off.
    expect(clipsOf('audio')).toEqual([{ ...audio, linkId: null }]);
    const [left, right] = clipsOf('video');
    expect(left).toMatchObject({ id: video.id, linkId: null, source: { in: 0, out: SECOND } });
    expect(right).toMatchObject({ linkId: null, source: { in: 2 * SECOND, out: 4 * SECOND }, start: 2 * SECOND });
    const region = doc().regions[0]!;
    expect(region).toMatchObject({
      duration: SECOND,
      keepsSound: true,
      keyframes: [
        { at: 0, link: { clipId: video.id, edge: 'last' } },
        { at: SECOND, link: { clipId: right!.id, edge: 'first' } },
      ],
      start: SECOND,
    });
    expect(region.keyframes.map((keyframe) => keyframe.image.imageName).sort()).toEqual([
      `frame-${first + 1}.png`,
      `frame-${first + 2}.png`,
    ]);
    expect(store.getSnapshot().span).toBeNull();
    expect(store.getSnapshot().selectedId).toBe(region.id);
    // With no model the run cannot start: a notice says why, and the region stays for its Generate.
    await vi.waitFor(() =>
      expect(notice).toHaveBeenCalledWith(
        expect.objectContaining({ description: 'Choose a model in the Video panel first' })
      )
    );
    // The cut and its region are one step.
    await run('timeline.undo');
    expect(doc().regions).toEqual([]);
    expect(clipsOf('video')).toEqual([video]);
    await run('timeline.redo');

    store.edit((current) => ({
      blockedRegionIds: [],
      document: addSegmentCandidates(
        current,
        { regionId: region.id, segmentId: region.segments[0]!.id, sequenceId: current.id },
        'queue-1',
        [{ index: 0, videoName: 'take.mp4' }],
        (index) => 1 + index
      ) as ReturnType<typeof doc>,
      ok: true,
    }));
    sound.hasAudio = true;
    await act(() => store.select(region.id));
    const accept = await vi.waitFor(() => {
      const found = [...host!.querySelectorAll<HTMLButtonElement>('button')].find(
        (candidate) => candidate.textContent?.trim() === 'Accept'
      );
      expect(found).toBeDefined();
      return found!;
    });
    await userEvent.click(accept);
    await vi.waitFor(() => expect(doc().regions[0]!.segments[0]!.acceptedCandidateId).toBe('candidate-take.mp4'));
    expect(clipsOf('audio')).toEqual([{ ...audio, linkId: null }]);
  });

  it('moves either edge of a selected region from its field', async () => {
    store.edit((current) =>
      addRegion(current, createFreeRegion(current.tracks[0]!.id, SECOND, 2 * SECOND), {
        fps: 24,
        height: 720,
        width: 1280,
      })
    );
    store.select(doc().regions[0]!.id);
    await render();

    await typeInto('Region end', '00:04.00');
    await vi.waitFor(() => expect(doc().regions[0]).toMatchObject({ duration: 3 * SECOND, start: SECOND }));
    await typeInto('Region start', '00:00.12');
    await vi.waitFor(() => expect(doc().regions[0]).toMatchObject({ duration: 3.5 * SECOND, start: SECOND / 2 }));
    await run('timeline.undo');
    expect(doc().regions[0]).toMatchObject({ duration: 3 * SECOND, start: SECOND });
  });
});

describe('edits made while frames are read', () => {
  const hold = (gate: { wait: Promise<void> }) => {
    let release = () => {};
    gate.wait = new Promise<void>((resolve) => {
      release = resolve;
    });
    return () => release();
  };
  const menuItem = (text: string) =>
    vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
        (candidate) => candidate.textContent?.startsWith(text)
      );
      expect(found).toBeDefined();
      return found!;
    });

  it('regenerates nothing when the clip moved during the grab, and ignores a second request meanwhile', async () => {
    withFox();
    const video = clipsOf('video')[0]!;
    store.setSpan({ itemId: video.id, end: 2 * SECOND, start: SECOND });
    await render();
    const release = hold(frameGate);
    const uploaded = uploads.count;
    const span = () => host!.querySelector('[data-span]')!;

    await act(() => span().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    await userEvent.click(await menuItem('Regenerate selection'));
    await act(() => span().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    await userEvent.click(await menuItem('Regenerate selection'));
    await act(() => void store.edit((current) => moveClip(current, video.id, 10 * (SECOND / 24))));
    await act(() => release());

    await vi.waitFor(() => expect(uploads.count).toBe(uploaded + 2));
    await new Promise((resolve) => {
      setTimeout(resolve, 50);
    });
    expect(doc().regions).toEqual([]);
    expect(clipsOf('video')).toHaveLength(1);
  });

  it.each([
    [
      'a keyframe',
      (regionId: string) => (current: SequenceDocument) =>
        setKeyframe(current, regionId, 'start', { imageName: 'b.png' }),
    ],
    ['its prompt', (regionId: string) => (current: SequenceDocument) => setRegionPrompt(current, regionId, 'a hen')],
  ])('queues nothing when %s changed while its keyframe images were looked up', async (_, change) => {
    const submit = vi.fn();
    const i2v = { ...WAN, key: 'wan-i2v', variant: 'i2v_a14b' } as ModelConfig;
    generation = stubGenerationPort({
      submit,
      videoValues: { ...createDefaultVideoWidgetValues([i2v]), positivePrompt: 'p' },
    });
    const region = createFreeRegion(doc().tracks[0]!.id, 0, 2 * SECOND, [
      { at: 0, id: 'k0', image: { imageName: 'a.png' }, link: null, sourceChanged: false },
    ]);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    store.select(region.id);
    await render();
    const release = hold(imageGate);

    const generate = [...host!.querySelectorAll<HTMLButtonElement>('button')].find((candidate) =>
      candidate.textContent?.startsWith('Generate')
    )!;
    await userEvent.click(generate);
    await act(() => void store.edit(change(region.id)));
    await act(() => release());
    await new Promise((resolve) => {
      setTimeout(resolve, 50);
    });

    expect(submit).not.toHaveBeenCalled();
  });
});

describe('refusals said up front', () => {
  const menuItem = (text: string) =>
    vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
        (candidate) => candidate.textContent?.startsWith(text)
      );
      expect(found).toBeDefined();
      return found!;
    });

  it('offers no regeneration or extension on a locked track, saying why', async () => {
    withFox();
    store.edit((current) => updateTrack(current, current.tracks[0]!.id, { locked: true }));
    store.setSpan({ itemId: clipsOf('video')[0]!.id, end: 2 * SECOND, start: SECOND });
    await render();

    await act(() =>
      host!
        .querySelector('[data-span]')!
        .dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true }))
    );
    const regenerate = await menuItem('Regenerate selection');
    expect(regenerate.getAttribute('aria-disabled')).toBe('true');
    expect(regenerate.textContent).toContain('V1 is locked');
    await userEvent.keyboard('{Escape}');
    await act(() => videoClip().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    const after = await menuItem('New generation starting from last frame');
    expect(after.getAttribute('aria-disabled')).toBe('true');
    expect(after.textContent).toContain('V1 is locked');
  });
});

describe('accepting a take', () => {
  const offerTake = () => {
    const region = createFreeRegion(doc().tracks[0]!.id, 0, 2 * SECOND);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    const segmentId = doc().regions[0]!.segments[0]!.id;
    store.edit((current) => ({
      blockedRegionIds: [],
      document: addSegmentCandidates(
        current,
        { regionId: region.id, segmentId, sequenceId: current.id },
        'q',
        [{ index: 0, videoName: 'take.mp4' }],
        () => 1
      ) as ReturnType<typeof doc>,
      ok: true,
    }));
    store.select(region.id);
  };
  const acceptButton = () =>
    vi.waitFor(() => {
      const found = [...host!.querySelectorAll<HTMLButtonElement>('button')].find(
        (candidate) => candidate.textContent?.trim() === 'Accept'
      );
      expect(found).toBeDefined();
      return found!;
    });

  it('keeps the sound of a take the gallery has not said is silent', async () => {
    offerTake();
    await render();
    await userEvent.click(await acceptButton());
    await vi.waitFor(() => expect(doc().regions[0]!.segments[0]!.acceptedCandidateId).toBe('candidate-take.mp4'));
    expect(clipsOf('audio').map((clip) => clip.source.videoName)).toEqual(['take.mp4']);
  });

  it('accepts nothing, and says so, when the gallery cannot be reached', async () => {
    offerTake();
    sound.unreachable = true;
    const toast = vi.spyOn(toaster, 'create');
    await render();
    await userEvent.click(await acceptButton());
    await vi.waitFor(() => expect(toast).toHaveBeenCalledWith(expect.objectContaining({ type: 'error' })));
    expect(doc().regions[0]!.segments[0]!.acceptedCandidateId).toBeNull();
    toast.mockRestore();
  });
});

describe('edge fields', () => {
  it('apply a typed time to the region it was typed for, even once another is selected', async () => {
    store.edit((current) => addTrack(current, 'video'));
    const [v1, v2] = doc().tracks.filter((track) => track.kind === 'video');
    const first = createFreeRegion(v1!.id, SECOND, 2 * SECOND);
    const second = createFreeRegion(v2!.id, 2 * SECOND, SECOND);
    const format = { fps: 24, height: 720, width: 1280 };
    store.edit((current) => addRegion(current, first, format));
    store.edit((current) => addRegion(current, second, format));
    store.select(first.id);
    await render();

    const end = host!.querySelector<HTMLInputElement>('input[aria-label="Region end"]')!;
    await userEvent.clear(end);
    await userEvent.type(end, '00:04.00');
    // Both regions end at 3 s, so the field stays as typed while the selection moves.
    await act(() => store.select(second.id));
    await act(() => end.blur());

    const regionById = (id: string) => doc().regions.find((region) => region.id === id)!;
    expect(regionById(first.id)).toMatchObject({ duration: 3 * SECOND, start: SECOND });
    expect(regionById(second.id)).toMatchObject({ duration: SECOND, start: 2 * SECOND });
  });
});

describe('keyboard and nesting', () => {
  it('lets the keyboard reach the span menu, and keeps it and keyframes out of other controls', async () => {
    withFox();
    store.setSpan({ itemId: clipsOf('video')[0]!.id, end: 2 * SECOND, start: SECOND });
    const region = createFreeRegion(doc().tracks[0]!.id, 5 * SECOND, 2 * SECOND, [
      { at: 0, id: 'k0', image: { imageName: 'a.png' }, link: null, sourceChanged: false },
    ]);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    await render();

    const span = host!.querySelector<HTMLElement>('[data-span]')!;
    expect(span.parentElement!.closest('[role="button"]')).toBeNull();
    expect(host!.querySelector('[data-keyframe-id="k0"]')!.parentElement!.closest('[role="button"]')).toBeNull();
    await act(() => span.focus());
    expect(document.activeElement).toBe(span);
    // What the Context Menu key sends to the focused element.
    await act(() => span.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, button: -1, cancelable: true })));
    await vi.waitFor(() =>
      expect(
        [...document.querySelectorAll('[role="menuitem"]')].some((item) =>
          item.textContent?.startsWith('Regenerate selection')
        )
      ).toBe(true)
    );
  });
});

const WAN_I2V: ModelConfig = {
  ...WAN,
  hash: 'wan-i2v-hash',
  key: 'wan-i2v_a14b-diffusers',
  name: 'Wan 2.2 i2v_a14b',
  path: 'wan-i2v_a14b-diffusers',
  source: 'wan-i2v_a14b-diffusers',
  variant: 'i2v_a14b',
} as ModelConfig;
const anyMenuItem = (text: string) =>
  vi.waitFor(() => {
    const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
      (candidate) => candidate.textContent?.startsWith(text)
    );
    expect(found).toBeDefined();
    return found!;
  });
const anyButton = (name: string) =>
  vi.waitFor(() => {
    const found = [...document.querySelectorAll<HTMLButtonElement>('button')].find(
      (candidate) => candidate.textContent?.trim() === name || candidate.getAttribute('aria-label') === name
    );
    expect(found).toBeDefined();
    return found!;
  });
const rightClick = (element: Element) =>
  act(() => element.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
const offerAndAccept = (regionId: string, videoName = 'take.mp4', segment = 0) => {
  const segmentId = doc().regions.find((region) => region.id === regionId)!.segments[segment]!.id;
  store.edit((current) => ({
    blockedRegionIds: [],
    document: addSegmentCandidates(
      current,
      { regionId, segmentId, sequenceId: current.id },
      'q',
      [{ index: 0, videoName }],
      () => 1
    ) as ReturnType<typeof doc>,
    ok: true,
  }));
  store.edit((current) => acceptCandidate(current, regionId, segmentId, `candidate-${videoName}`, null));
};

describe('soundtracks', () => {
  const LTX2 = {
    ...WAN,
    base: 'ltx-2',
    format: 'checkpoint',
    key: 'ltx2-dev',
    name: 'LTX-2',
    variant: 'ltx2_dev',
  } as ModelConfig;

  it('says why a model without video-to-audio cannot make one', async () => {
    generation = stubGenerationPort({ videoValues: createDefaultVideoWidgetValues([WAN]) });
    withFox();
    await render();

    await rightClick(videoClip());
    const item = await anyMenuItem('Generate soundtrack');
    expect(item.getAttribute('aria-disabled')).toBe('true');
    expect(item.textContent).toContain("can't generate a soundtrack");
  });

  it('refuses a clip whose video has no known frame rate rather than guess its frames', async () => {
    const notice = vi.spyOn(toaster, 'create');
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([LTX2]) });
    sound.fps = undefined;
    withFox();
    const before = doc();
    await render();

    await rightClick(videoClip());
    await userEvent.click(await anyMenuItem('Generate soundtrack'));
    await vi.waitFor(() =>
      expect(notice).toHaveBeenCalledWith(expect.objectContaining({ title: expect.stringContaining('frame rate') }))
    );
    expect(submit).not.toHaveBeenCalled();
    expect(doc()).toEqual(before);
  });

  it('queues nothing when the timeline closed while the clip’s video was looked up', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([LTX2]) });
    withFox();
    const before = doc();
    await render();
    await rightClick(videoClip());
    const item = await anyMenuItem('Generate soundtrack');
    let release = () => {};
    videoGate.wait = new Promise<void>((resolve) => {
      release = resolve;
    });

    await userEvent.click(item);
    closeTimelineSession(store);
    await act(() => release());
    await new Promise((resolve) => {
      setTimeout(resolve, 50);
    });
    expect(submit).not.toHaveBeenCalled();
    expect(doc()).toBe(before);
  });

  it('queues a run for the clip, stages its takes, and accepts one in place of the clip’s linked sound', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([LTX2]) });
    withFox();
    const fox = clipsOf('video')[0]!;
    const before = clipsOf('audio')[0]!;
    await render();

    await rightClick(videoClip());
    await userEvent.click(await anyMenuItem('Generate soundtrack'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    const [request] = submit.mock.calls[0]![0] as { target: SegmentTarget; values: { conditioningClip: unknown } }[];
    const segmentId = doc().clips.find((clip) => clip.id === fox.id)!.soundtrack!.id;
    expect(request!.target).toEqual({
      regionId: fox.id,
      segmentId,
      sequenceId: doc().id,
      sourceIn: 0,
      sourceOut: 4 * SECOND,
    });
    expect(request!.values.conditioningClip).toMatchObject({ role: 'video', trim: { startFrame: 0 } });
    expect(store.getSnapshot().selectedId).toBe(fox.id);

    await act(() =>
      store.edit((current) => ({
        blockedRegionIds: [],
        document: addSegmentCandidates(
          current,
          request!.target,
          'q',
          [{ index: 0, videoName: 'take.mp4' }],
          () => 1
        ) as ReturnType<typeof doc>,
        ok: true,
      }))
    );
    await userEvent.click(await anyButton('Accept'));

    await vi.waitFor(() => expect(clipsOf('audio').map((clip) => clip.source.videoName)).toEqual(['take.mp4']));
    expect(clipsOf('audio')[0]).toMatchObject({ linkId: fox.linkId, start: 0, trackId: before.trackId });
    await run('timeline.undo');
    expect(clipsOf('audio')).toEqual([before]);
  });
});

describe('linked keyframes', () => {
  /** fox.mp4 at 0-4 s, and a 2 s region at 5 s keyed from its last frame, with an accepted take. */
  const keyedFromFox = () => {
    withFox();
    const fox = clipsOf('video')[0]!;
    const region = createFreeRegion(fox.trackId, 5 * SECOND, 2 * SECOND, [
      {
        at: 0,
        id: 'k0',
        image: { imageName: 'old.png' },
        link: { clipId: fox.id, edge: 'last', sourceAt: 4 * SECOND, videoName: 'fox.mp4' },
        sourceChanged: false,
      },
    ]);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    offerAndAccept(region.id);
    return { fox, regionId: region.id };
  };
  const keyframe = () => host!.querySelector<HTMLElement>('[data-keyframe-id="k0"]')!;

  it('flags a keyframe whose source changed, updates it from the source, and regenerates the part it outdated', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([WAN_I2V]) });
    const { fox, regionId } = keyedFromFox();
    store.edit((current) => trimClip(current, fox.id, 'out', 3 * SECOND));
    store.select(regionId);
    await render();
    const first = uploads.count;

    expect(keyframe().dataset.sourceChanged).toBe('true');
    await userEvent.hover(keyframe());
    await vi.waitFor(() => expect(document.body.textContent).toContain('Source changed'));
    await userEvent.click(await anyButton('Update from source'));

    await vi.waitFor(() =>
      expect(doc().regions[0]!.keyframes[0]).toMatchObject({
        image: { imageName: `frame-${first + 1}.png` },
        link: { sourceAt: 3 * SECOND },
        sourceChanged: false,
      })
    );
    expect(doc().regions[0]!.segments[0]!.outOfDate).toBe(true);
    expect(host!.querySelector('[data-region-id]')!.textContent).toContain('Out of date');

    await userEvent.click(await anyButton('Regenerate'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]![0]).toEqual([
      expect.objectContaining({ target: expect.objectContaining({ segmentId: doc().regions[0]!.segments[0]!.id }) }),
    ]);
  });

  it('says a keyframe’s source clip was deleted, and unlinks it keeping its image', async () => {
    const { fox } = keyedFromFox();
    store.edit((current) => removeClip(current, fox.id));
    await render();

    await userEvent.hover(keyframe());
    await vi.waitFor(() => expect(document.body.textContent).toContain('source clip was deleted'));
    // Clicked in place: moving the pointer onto the hover card while it animates in can close it on a loaded runner.
    const unlink = await anyButton('Unlink');
    await act(() => unlink.click());
    await vi.waitFor(() =>
      expect(doc().regions[0]!.keyframes[0]).toMatchObject({ image: { imageName: 'old.png' }, sourceChanged: false })
    );
  });

  it('names a changed keyframe as changed, marks it beyond colour even as a diamond, and reaches its actions by keyboard', async () => {
    withFox();
    const fox = clipsOf('video')[0]!;
    // A 1 s region's two keyframes, 40 px apart at the default zoom: both draw as diamonds.
    const region = createFreeRegion(fox.trackId, 5 * SECOND, SECOND, [
      {
        at: 0,
        id: 'k0',
        image: { imageName: 'old.png' },
        link: { clipId: fox.id, edge: 'last', sourceAt: 4 * SECOND, videoName: 'fox.mp4' },
        sourceChanged: false,
      },
      { at: SECOND, id: 'k1', image: { imageName: 'b.png' }, link: null, sourceChanged: false },
    ]);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    store.edit((current) => trimClip(current, fox.id, 'out', 3 * SECOND));
    await render();
    const other = host!.querySelector<HTMLElement>('[data-keyframe-id="k1"]')!;

    expect(keyframe().getAttribute('aria-label')).toBe('Keyframe at 00:00.00, source changed');
    expect(other.getAttribute('aria-label')).toBe('Keyframe at 00:01.00');
    expect(keyframe().querySelector('img')).toBeNull();
    expect(keyframe().querySelector('svg')).not.toBeNull();
    expect(other.querySelector('svg')).toBeNull();

    const focused = () => document.activeElement?.textContent?.trim();
    // Pinned, the fix comes first and Remove after it, both inside the preview.
    const reachByTab = async (action: string) => {
      await vi.waitFor(() => expect(focused()).toBe(action));
      expect(document.activeElement!.closest('[role="dialog"]')).not.toBeNull();
      await userEvent.keyboard('{Tab}');
      expect(focused()).toBe('Remove');
      await userEvent.keyboard('{Shift>}{Tab}{/Shift}');
      expect(focused()).toBe(action);
    };

    await act(() => keyframe().focus());
    await userEvent.keyboard('{Enter}');
    await reachByTab('Update from source');
    await userEvent.keyboard('{Enter}');
    // Its button goes once the keyframe is up to date: focus stays in the open preview, on Remove.
    expect(focused()).toBe('Remove');
    await vi.waitFor(() =>
      expect(doc().regions[0]!.keyframes[0]).toMatchObject({ link: { sourceAt: 3 * SECOND }, sourceChanged: false })
    );
    await vi.waitFor(() => expect(keyframe().getAttribute('aria-label')).toBe('Keyframe at 00:00.00'));
    expect(focused()).toBe('Remove');
    expect(document.activeElement!.closest('[role="dialog"]')).not.toBeNull();
    await userEvent.keyboard('{Escape}');

    await act(() => store.edit((current) => removeClip(current, fox.id)));
    await act(() => keyframe().focus());
    await userEvent.keyboard(' ');
    await reachByTab('Unlink');
    await userEvent.keyboard('{Enter}');
    await vi.waitFor(() => expect(focused()).toBe('Remove'));
    expect(document.activeElement!.closest('[role="dialog"]')).not.toBeNull();
    await vi.waitFor(() => expect(doc().regions[0]!.keyframes[0]).toMatchObject({ link: null, sourceChanged: false }));
  });

  it('says which attached region could not follow its clip', async () => {
    withFox();
    store.edit((current) => addTrack(current, 'video'));
    const fox = clipsOf('video')[0]!;
    const v2 = doc().tracks.filter((track) => track.kind === 'video')[1]!;
    const region = { ...createFreeRegion(v2.id, 4 * SECOND, SECOND), attach: { clipId: fox.id, edge: 'end' as const } };
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    store.edit((current) => setRegionPrompt(current, region.id, 'the fox leaps'));
    store.edit((current) => updateTrack(current, v2.id, { locked: true }));
    const notice = vi.spyOn(toaster, 'create');
    await render();

    await act(() => videoClip().focus());
    await userEvent.keyboard('{Alt>}{Shift>}{ArrowLeft}{/Shift}{/Alt}');

    await vi.waitFor(() =>
      expect(notice).toHaveBeenCalledWith(
        expect.objectContaining({ description: expect.stringContaining('the fox leaps'), type: 'warning' })
      )
    );
    expect(doc().regions[0]!.start).toBe(4 * SECOND);
    notice.mockRestore();
  });
});

describe('attached regions', () => {
  it('attaches the region generated after a clip, which follows the clip and detaches from its menu', async () => {
    withFox();
    generation = stubGenerationPort({ videoValues: createDefaultVideoWidgetValues([WAN_I2V]) });
    const fox = clipsOf('video')[0]!;
    await render();

    await rightClick(videoClip());
    await userEvent.click(await anyMenuItem('New generation starting from last frame'));
    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    expect(doc().regions[0]!.attach).toEqual({ clipId: fox.id, edge: 'end' });

    store.edit((current) => trimClip(current, fox.id, 'out', 3 * SECOND));
    expect(doc().regions[0]!.start).toBe(3 * SECOND);

    await rightClick(host!.querySelector('[data-region-id]')!);
    await userEvent.click(await anyMenuItem('Detach from clip'));
    await vi.waitFor(() => expect(doc().regions[0]!.attach).toBeNull());
    await userEvent.keyboard('{Escape}');
    await rightClick(host!.querySelector('[data-region-id]')!);
    await vi.waitFor(() =>
      expect(
        [...document.querySelectorAll('[role="menuitem"]')].some((item) => item.textContent?.startsWith('Detach'))
      ).toBe(false)
    );
  });
});

describe('extending a clip', () => {
  it('extends a trimmed clip from its out point, and queues the media up to there as the source', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([WAN_I2V]) });
    withFox();
    const fox = clipsOf('video')[0]!;
    store.edit((current) => trimClip(current, fox.id, 'out', 3 * SECOND));
    await render();

    await rightClick(videoClip());
    await userEvent.click(await anyMenuItem('Continue this clip'));
    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    const region = doc().regions[0]!;
    // The panel's 81 frames at 16 fps, 5.06 s, to the nearest length a run resampled to the media's 24 fps fills: 81
    // frames resample to floor(81 × 24 / 16 + 0.5) = 122, one spent by the join, so 121 frames (5.04 s).
    expect(region).toMatchObject({
      attach: { clipId: fox.id, edge: 'end' },
      duration: (121 / 24) * SECOND,
      keyframes: [],
      kind: 'extend',
      start: 3 * SECOND,
    });
    expect(store.getSnapshot().selectedId).toBe(region.id);
    // Not offered: the region exists to continue its clip.
    await rightClick(host!.querySelector('[data-region-id]')!);
    await anyMenuItem('Delete region');
    expect(
      [...document.querySelectorAll('[role="menuitem"]')].some((item) => item.textContent?.startsWith('Detach'))
    ).toBe(false);
    await userEvent.keyboard('{Escape}');

    await userEvent.click(await anyButton('Generate a video take'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]![0]).toEqual([
      {
        // The take starts on the run's 4th frame, the blend into the new clip's second; sourceOut dates it.
        target: {
          in: (3 / 24) * SECOND,
          regionId: region.id,
          segmentId: region.segments[0]!.id,
          sequenceId: doc().id,
          sourceOut: 3 * SECOND,
        },
        values: expect.objectContaining({
          firstFrameImage: null,
          // Wan runs at 16 fps: 121 new frames at 24 fps past the take need 81, resampled to 122.
          numFrames: 81,
          // 3 s of 24 fps media shows frames 0-71; the join reads the last 2 and the run keeps 2 more.
          sourceVideo: expect.objectContaining({ endFrame: 71, startFrame: 68, video_name: 'fox.mp4' }),
        }),
      },
    ]);
  });

  it('refuses to continue a clip whose video has no known frame rate, from its menu or Generate', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([WAN_I2V]) });
    const toast = vi.spyOn(toaster, 'create');
    withFox();
    await render();
    const refused = expect.objectContaining({
      title: "The clip's video has no known frame rate, so its last frame cannot be found to continue it",
    });

    sound.fps = undefined;
    await rightClick(videoClip());
    await userEvent.click(await anyMenuItem('Continue this clip'));
    await vi.waitFor(() => expect(toast).toHaveBeenCalledWith(refused));
    expect(doc().regions).toEqual([]);

    // Made while the rate was known, then Generate once the gallery no longer says it.
    sound.fps = 24;
    await rightClick(videoClip());
    await userEvent.click(await anyMenuItem('Continue this clip'));
    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    toast.mockClear();
    sound.fps = undefined;
    await userEvent.click(await anyButton('Generate a video take'));
    await vi.waitFor(() => expect(toast).toHaveBeenCalledWith(refused));
    expect(submit).not.toHaveBeenCalled();
    toast.mockRestore();
  });

  it('leaves the media’s frame count to the run: Generate stays available where the sequence’s rate finds too few', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([WAN_I2V]) });
    withFox();
    const fox = clipsOf('video')[0]!;
    // One frame at the sequence's 24 fps, too few for the join's two; the media's 30 fps shows two.
    sound.fps = 30;
    store.edit((current) => trimClip(current, fox.id, 'out', SECOND / 24));
    store.edit((current) => extendClip(current, fox.id, SECOND));
    store.select(doc().regions[0]!.id);
    await render();

    const generate = await anyButton('Generate a video take');
    expect(generate.disabled).toBe(false);
    await userEvent.click(generate);
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]![0][0].values.sourceVideo).toMatchObject({ endFrame: 1, startFrame: 0 });
  });

  it('says why a model without extension cannot extend', async () => {
    generation = stubGenerationPort({ videoValues: createDefaultVideoWidgetValues([WAN]) });
    withFox();
    await render();

    await rightClick(videoClip());
    const extend = await anyMenuItem('Continue this clip');
    expect(extend.getAttribute('aria-disabled')).toBe('true');
    expect(extend.textContent).toContain('cannot extend');
  });

  it('continues a clip with a model that extends by reference (H3 Ref2VA)', async () => {
    const REF2VA = { ...WAN, base: 'minimax-h3', format: 'checkpoint', key: 'h3-ref2va', variant: 'ref2va' };
    generation = stubGenerationPort({ videoValues: createDefaultVideoWidgetValues([REF2VA as ModelConfig]) });
    withFox();
    await render();

    await rightClick(videoClip());
    await userEvent.click(await anyMenuItem('Continue this clip'));
    await vi.waitFor(() => expect(doc().regions).toMatchObject([{ kind: 'extend' }]));
  });
});

describe('generated transitions', () => {
  /** fox.mp4 twice on V1 with its sound, joined by a 1 s dissolve: the second starts at 3 s. */
  const dissolved = () => {
    withFox();
    store.edit((document) =>
      placeVideo(document, { ...FOX, audio: 'linked' }, { start: 4 * SECOND, trackId: document.tracks[0]!.id })
    );
    store.edit((document) => addTransition(document, clipsOf('video')[0]!.id, 'dissolve'));
  };
  const chip = () => host!.querySelector<HTMLElement>('[data-transition-id]')!;
  const starts = () => doc().clips.map((clip) => clip.start);

  it('generates a transition in a gap the blend opens, undoes in one step, and blends again from its menu', async () => {
    dissolved();
    const blended = doc();
    await render();
    const first = uploads.count;

    await rightClick(chip());
    await userEvent.click(await anyMenuItem('Generate'));
    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    expect(starts()).toEqual([0, 0, 5 * SECOND, 5 * SECOND]);
    const [a, b] = clipsOf('video');
    expect(doc().regions[0]).toMatchObject({
      duration: SECOND,
      keyframes: [
        { image: { imageName: `frame-${first + 1}.png` }, link: { clipId: a!.id, edge: 'last' } },
        { image: { imageName: `frame-${first + 2}.png` }, link: { clipId: b!.id, edge: 'first' } },
      ],
      kind: 'bridge',
      start: 4 * SECOND,
    });
    expect(doc().transitions[0]).toMatchObject({ regionId: doc().regions[0]!.id, type: 'generate' });
    expect(chip().getAttribute('aria-label')).toContain('Generate');

    await run('timeline.undo');
    expect(doc()).toEqual(blended);
    await run('timeline.redo');

    await rightClick(chip());
    await userEvent.click(await anyMenuItem('Dip to black'));
    await vi.waitFor(() => expect(doc().regions).toEqual([]));
    expect(starts()).toEqual([0, 0, 3 * SECOND, 3 * SECOND]);
    expect(doc().transitions[0]).toMatchObject({ regionId: null, type: 'dip' });
  });

  it('deleting either clip of a generated transition stops its bridge’s queued runs and drops its take’s sound', async () => {
    dissolved();
    store.edit((current) =>
      generateTransition(current, current.transitions[0]!.id, { after: 'b.png', before: 'a.png' })
    );
    const bridge = doc().regions[0]!;
    const segmentId = bridge.segments[0]!.id;
    store.edit((current) => ({
      blockedRegionIds: [],
      document: addSegmentCandidates(
        current,
        { regionId: bridge.id, segmentId, sequenceId: current.id },
        'q',
        [{ index: 0, videoName: 'take.mp4' }],
        () => 1
      ) as ReturnType<typeof doc>,
      ok: true,
    }));
    // The take's sound lands on a free audio track where the bridge starts.
    store.edit((current) => acceptCandidate(current, bridge.id, segmentId, 'candidate-take.mp4', SECOND));
    const takeSound = () => doc().clips.filter((clip) => clip.source.videoName === 'take.mp4');
    expect(takeSound()).toHaveLength(1);
    const cancel = vi.fn();
    generation = stubGenerationPort({
      cancel,
      pending: [
        { queueItemId: 'run-1', segmentId },
        { queueItemId: 'other', segmentId: 'another-segment' },
      ],
    });
    await render();

    // From the first clip's menu.
    await rightClick(videoClip());
    await userEvent.click(await anyMenuItem('Delete'));
    await vi.waitFor(() => expect(doc().regions).toEqual([]));
    expect(takeSound()).toEqual([]);
    expect(cancel).toHaveBeenCalledExactlyOnceWith(['run-1'], true);

    // With Delete on the second, selected.
    await run('timeline.undo');
    expect(takeSound()).toHaveLength(1);
    cancel.mockClear();
    await act(() => store.select(clipsOf('video')[1]!.id));
    await run('timeline.deleteClip');
    expect(doc().regions).toEqual([]);
    expect(takeSound()).toEqual([]);
    expect(cancel).toHaveBeenCalledExactlyOnceWith(['run-1'], true);
  });

  it('generates a transition straight from a clip’s Add transition, undone in one step', async () => {
    withFox();
    store.edit((document) =>
      placeVideo(document, { ...FOX, audio: 'linked' }, { start: 4 * SECOND, trackId: document.tracks[0]!.id })
    );
    const apart = doc();
    await render();

    await rightClick(videoClip());
    const generate = await vi.waitFor(() => {
      const found = document.querySelector<HTMLElement>('[role="menuitem"][data-value="transition:generate"]');
      expect(found).not.toBeNull();
      return found!;
    });
    await userEvent.click(generate);
    await vi.waitFor(() => expect(doc().regions).toHaveLength(1));
    expect(starts()).toEqual([0, 0, 5 * SECOND, 5 * SECOND]);
    expect(doc().regions[0]).toMatchObject({ duration: SECOND, kind: 'bridge', start: 4 * SECOND });
    expect(doc().transitions).toMatchObject([{ regionId: doc().regions[0]!.id, type: 'generate' }]);
    expect(store.getSnapshot().selectedId).toBe(doc().regions[0]!.id);

    await run('timeline.undo');
    expect(doc()).toEqual(apart);
  });

  it('starts the bridge’s run as its Generate would, and Generate meanwhile queues it no second time', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([WAN_I2V]) });
    dissolved();
    await render();
    let release = () => {};
    imageGate.wait = new Promise<void>((resolve) => {
      release = resolve;
    });

    await rightClick(chip());
    await userEvent.click(await anyMenuItem('Generate'));
    // The automatic run waits on its keyframe images while the strip's Generate is clicked.
    await userEvent.click(await anyButton('Generate a video take'));
    release();
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    await new Promise((resolve) => {
      setTimeout(resolve, 50);
    });
    expect(submit).toHaveBeenCalledOnce();
    const region = doc().regions[0]!;
    expect(submit.mock.calls[0]![0]).toEqual([
      expect.objectContaining({
        target: expect.objectContaining({ regionId: region.id, segmentId: region.segments[0]!.id }),
      }),
    ]);
  });

  it('fits a bridge longer than the model makes as it opens, so one undo takes back the bridge and its fit', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([WAN_I2V]) });
    const long = { ...FOX, audio: 'linked' as const, durationSeconds: 30 };
    store.edit((document) => placeVideo(document, long, { start: 0, trackId: document.tracks[0]!.id }));
    store.edit((document) => placeVideo(document, long, { start: 30 * SECOND, trackId: document.tracks[0]!.id }));
    store.edit((document) => addTransition(document, clipsOf('video')[0]!.id, 'dissolve', 12 * SECOND));
    store.rememberMedia('fox.mp4', 30 * SECOND);
    const blended = doc();
    await render();

    await rightClick(chip());
    await userEvent.click(await anyMenuItem('Generate'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce(), { timeout: 5_000 });
    // Wan 2.2 makes at most 161 frames at 16 fps, about 10 s: the 12 s bridge is cut to that.
    expect(doc().regions[0]!.duration).toBeLessThan(12 * SECOND);

    await run('timeline.undo');
    expect(doc()).toEqual(blended);
  });

  it('says why a blend cannot open into a gap', async () => {
    dissolved();
    // Other sound right after the second clip's: it does not move, so that sound has nowhere to go.
    store.edit((current) =>
      placeVideo(current, { ...FOX, audio: 'only' }, { start: 7 * SECOND, trackId: clipsOf('audio')[1]!.trackId })
    );
    await render();

    await rightClick(chip());
    const generate = await anyMenuItem('Generate');
    expect(generate.getAttribute('aria-disabled')).toBe('true');
    expect(generate.textContent).toContain('no room');
  });
});

describe('regenerated selections', () => {
  it('starts the new region’s run as its Generate would', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({ submit, videoValues: createDefaultVideoWidgetValues([WAN_I2V]) });
    withFox();
    store.setSpan({ itemId: clipsOf('video')[0]!.id, end: 2 * SECOND, start: SECOND });
    await render();

    await rightClick(host!.querySelector('[data-span]')!);
    await userEvent.click(await anyMenuItem('Regenerate selection'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    const region = doc().regions[0]!;
    expect(submit.mock.calls[0]![0]).toEqual([
      expect.objectContaining({
        target: expect.objectContaining({ regionId: region.id, segmentId: region.segments[0]!.id }),
      }),
    ]);
  });
});

describe('range spans in regions', () => {
  /** fox.mp4 at 0-4 s and a 2 s region at 5 s. */
  const withRegionAt5 = () => {
    withFox();
    const region = createFreeRegion(doc().tracks[0]!.id, 5 * SECOND, 2 * SECOND);
    store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
    return region.id;
  };
  const openSpanMenu = async () => {
    await rightClick(host!.querySelector('[data-span]')!);
    return anyMenuItem('Regenerate selection');
  };

  it('regenerates a selection in a region’s accepted take: the take becomes clips cut around a new region, in one step', async () => {
    const regionId = withRegionAt5();
    offerAndAccept(regionId);
    const before = doc();
    await render();
    await userEvent.click(button('Range'));
    const rect = host!.querySelector(`[data-region-id="${regionId}"]`)!.getBoundingClientRect();
    const pps = store.getSnapshot().pps;
    await dragBy({ x: rect.left + pps / 2, y: rect.top + rect.height / 2 }, pps / 2);
    await vi.waitFor(() =>
      expect(store.getSnapshot().span).toEqual({ end: 6 * SECOND, itemId: regionId, start: 5.5 * SECOND })
    );

    await userEvent.click(await openSpanMenu());
    await vi.waitFor(() => expect(doc().regions.map((region) => region.id)).not.toContain(regionId));
    expect(doc().regions).toEqual([
      expect.objectContaining({ duration: 0.5 * SECOND, keepsSound: true, start: 5.5 * SECOND }),
    ]);
    expect(
      clipsOf('video')
        .filter((clip) => clip.source.videoName === 'take.mp4')
        .map((clip) => [clip.start, clip.source.in, clip.source.out])
    ).toEqual([
      [5 * SECOND, 0, 0.5 * SECOND],
      [6 * SECOND, SECOND, 2 * SECOND],
    ]);

    await run('timeline.undo');
    expect(doc()).toEqual(before);
  });

  it('stops the runs queued for a removed region by the time it is removed, for actions that ran past their render', async () => {
    const regionId = withRegionAt5();
    const segmentId = doc().regions[0]!.segments[0]!.id;
    const queue: { queueItemId: string; segmentId: string }[] = [];
    const cancel = vi.fn();
    generation = stubGenerationPort({ cancel, readPending: () => queue });
    // Kept from the first render, as an action that awaited frames or the gallery still holds it.
    let removingEdit: ReturnType<typeof useRegionRemovingEdit> | null = null;
    const Capture = () => {
      const current = useRegionRemovingEdit();
      removingEdit ??= current;
      return null;
    };
    const tree = () => (
      <Harness>
        <TimelineStoreProvider value={store}>
          <Capture />
        </TimelineStoreProvider>
      </Harness>
    );
    await act(() => root?.render(tree()));
    // Queued meanwhile, before any render.
    queue.push({ queueItemId: 'late', segmentId });

    await act(() => void removingEdit!((current) => removeRegion(current, regionId)));
    expect(doc().regions).toEqual([]);
    expect(cancel).toHaveBeenCalledExactlyOnceWith(['late'], true);
  });

  it('leaves a region’s queued runs alone when the timeline closed before the action that removes it', async () => {
    const regionId = withRegionAt5();
    const cancel = vi.fn();
    generation = stubGenerationPort({
      cancel,
      pending: [{ queueItemId: 'q', segmentId: doc().regions[0]!.segments[0]!.id }],
    });
    let removingEdit: ReturnType<typeof useRegionRemovingEdit> | null = null;
    const Capture = () => {
      const current = useRegionRemovingEdit();
      removingEdit ??= current;
      return null;
    };
    await act(() =>
      root?.render(
        <Harness>
          <TimelineStoreProvider value={store}>
            <Capture />
          </TimelineStoreProvider>
        </Harness>
      )
    );

    // The edit lands in a store nothing saves: the project still holds the region.
    closeTimelineSession(store);
    await act(() => void removingEdit!((current) => removeRegion(current, regionId)));
    expect(cancel).not.toHaveBeenCalled();
  });

  it('says why a part without an accepted take cannot be regenerated', async () => {
    const regionId = withRegionAt5();
    store.setSpan({ end: 6 * SECOND, itemId: regionId, start: 5.5 * SECOND });
    await render();

    const item = await openSpanMenu();
    expect(item.getAttribute('aria-disabled')).toBe('true');
    expect(item.textContent).toContain('Accept a take for this part');
  });

  it('regenerates a selection from the inspector on the settings of its region, while the region’s Generate says whole region', async () => {
    const submit = vi.fn();
    generation = stubGenerationPort({
      submit,
      videoValues: { ...createDefaultVideoWidgetValues([WAN_I2V]), positivePrompt: 'a fox runs', seed: 1 },
    });
    const regionId = withRegionAt5();
    const settings = { ...createDefaultVideoWidgetValues([WAN_I2V]), seed: 77 };
    store.edit((current) => setRegionSettings(current, regionId, settings, 'a fox leaps'));
    offerAndAccept(regionId);
    store.select(regionId);
    store.setSpan({ end: 6 * SECOND, itemId: regionId, start: 5.5 * SECOND });
    await render();
    expect(
      [...host!.querySelectorAll('button')].some((found) =>
        found.textContent?.startsWith('Generate a take of the whole region')
      )
    ).toBe(true);

    await userEvent.click(await anyButton('Regenerate selection'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    const region = doc().regions[0]!;
    expect(region).toMatchObject({ prompt: 'a fox leaps', settings: expect.objectContaining({ seed: 77 }) });
    expect(submit.mock.calls[0]![0]).toEqual([
      expect.objectContaining({
        target: expect.objectContaining({ regionId: region.id }),
        values: expect.objectContaining({ positivePrompt: 'a fox leaps', seed: 77 }),
      }),
    ]);
  });
});

describe('inspector', () => {
  const inspector = () =>
    host!.querySelector<HTMLElement>(
      '[role="group"]:is([aria-label="Clip"], [aria-label="Transition"], [aria-label="Region"])'
    );
  const inspectorField = (name: string) => inspector()!.querySelector<HTMLInputElement>(`input[aria-label="${name}"]`)!;
  const typeIn = async (name: string, text: string) => {
    await userEvent.clear(inspectorField(name));
    await userEvent.type(inspectorField(name), `${text}{Enter}`);
  };

  it("sets a picture's gain and fade on its linked sound as one edit each, and hides with its toggle", async () => {
    withFox();
    store.select(clipsOf('video')[0]!.id);
    await render();
    expect(inspector()!.getAttribute('aria-label')).toBe('Clip');

    await userEvent.click(inspector()!.querySelector<HTMLButtonElement>('button[data-part="value"]')!);
    await userEvent.type(inspector()!.querySelector<HTMLInputElement>('input[data-part="value"]')!, '-6{Enter}');
    await vi.waitFor(() => expect(clipsOf('audio')[0]!.gainDb).toBe(-6));
    await typeIn('Fade in', '00:00.12');
    await vi.waitFor(() => expect(clipsOf('audio')[0]!.fadeIn).toBe(SECOND / 2));
    expect(store.getSnapshot().past).toHaveLength(2);

    await userEvent.click(button('Inspector'));
    expect(inspector()).toBeNull();
  });

  it('gives a typed gain to the clip it was typed for when another clip is clicked first', async () => {
    withFox();
    store.edit((document) =>
      placeVideo(document, { ...FOX, audio: 'linked' }, { start: 4 * SECOND, trackId: document.tracks[0]!.id })
    );
    const [first, second] = clipsOf('video');
    store.select(first!.id);
    await render();

    await userEvent.click(inspector()!.querySelector<HTMLButtonElement>('button[data-part="value"]')!);
    await userEvent.type(inspector()!.querySelector<HTMLInputElement>('input[data-part="value"]')!, '-6');
    await userEvent.click(host!.querySelector(`[data-clip-id="${second!.id}"]`)!);
    await vi.waitFor(() => expect(store.getSnapshot().selectedId).toBe(second!.id));
    expect(clipsOf('audio').map((clip) => clip.gainDb)).toEqual([-6, undefined]);

    // A digit pressed on the focused slider opens the editor with it, and is kept the same way.
    await act(() => inspector()!.querySelector<HTMLElement>('[role="slider"]')!.focus());
    await userEvent.keyboard('6');
    await userEvent.click(host!.querySelector(`[data-clip-id="${first!.id}"]`)!);
    await vi.waitFor(() => expect(store.getSnapshot().selectedId).toBe(first!.id));
    expect(clipsOf('audio').map((clip) => clip.gainDb)).toEqual([-6, 6]);
  });

  it('changes a dissolve duration, sliding the next clip', async () => {
    withFox();
    store.edit((document) =>
      placeVideo(document, { ...FOX, audio: 'linked' }, { start: 4 * SECOND, trackId: document.tracks[0]!.id })
    );
    store.edit((document) => addTransition(document, clipsOf('video')[0]!.id, 'dissolve'));
    store.select(doc().transitions[0]!.id);
    await render();

    await typeIn('Duration', '00:02.00');
    await vi.waitFor(() => expect(doc().clips.map((clip) => clip.start)).toEqual([0, 0, 2 * SECOND, 2 * SECOND]));
  });

  it('says why a dissolve typed shorter stays where what follows blocks it', async () => {
    withFox();
    store.edit((document) =>
      placeVideo(document, { ...FOX, audio: 'linked' }, { start: 4 * SECOND, trackId: document.tracks[0]!.id })
    );
    store.edit((document) => addTransition(document, clipsOf('video')[0]!.id, 'dissolve'));
    // Right after the second sound, on its track.
    const sound = clipsOf('audio')[1]!;
    store.load({ ...doc(), clips: [...doc().clips, { ...sound, id: 'after', linkId: null, start: 7 * SECOND }] });
    store.select(doc().transitions[0]!.id);
    await render();
    const notice = vi.spyOn(toaster, 'create');

    await typeIn('Duration', '00:00.12');
    await vi.waitFor(() =>
      expect(notice).toHaveBeenCalledWith(
        expect.objectContaining({
          description: 'Something now sits where the clips would slide back to. Move it first.',
        })
      )
    );
    expect(doc().transitions[0]!.duration).toBe(SECOND);
    expect(inspectorField('Duration').value).toBe('00:01.00');

    // On a locked track the lock is why, not what sits there.
    await act(() => void store.edit((current) => updateTrack(current, current.tracks[0]!.id, { locked: true })));
    notice.mockClear();
    await typeIn('Duration', '00:00.12');
    await vi.waitFor(() => expect(notice).toHaveBeenCalledOnce());
    expect(notice.mock.calls[0]![0].title).toBe('V1 is locked');
    notice.mockRestore();
  });

  it("moves a selected region's end", async () => {
    store.edit((current) =>
      addRegion(current, createFreeRegion(current.tracks[0]!.id, SECOND, 2 * SECOND), {
        fps: 24,
        height: 720,
        width: 1280,
      })
    );
    store.select(doc().regions[0]!.id);
    await render();

    await typeIn('End', '00:04.00');
    await vi.waitFor(() => expect(doc().regions[0]).toMatchObject({ duration: 3 * SECOND, start: SECOND }));
  });

  it('commits a typed edge to the region it was typed for when another is selected first', async () => {
    for (const start of [0, 4 * SECOND]) {
      store.edit((current) =>
        addRegion(current, createFreeRegion(current.tracks[0]!.id, start, SECOND), {
          fps: 24,
          height: 720,
          width: 1280,
        })
      );
    }
    const [first, second] = doc().regions.map((region) => region.id);
    store.select(first!);
    await render();

    await userEvent.clear(inspectorField('End'));
    await userEvent.type(inspectorField('End'), '00:02.00');
    await act(() => store.select(second!));
    expect(doc().regions.map((region) => region.duration)).toEqual([2 * SECOND, SECOND]);

    // A document loaded under the typing (a reload from the project) takes none of it.
    await act(() => store.select(first!));
    const loaded = doc();
    await userEvent.clear(inspectorField('Start'));
    await userEvent.type(inspectorField('Start'), '00:00.12');
    await act(() => store.load(loaded));
    expect(doc()).toBe(loaded);
  });
});

/** Stands in for a panel field holding typed text until drafts are flushed. */
let flushDraft = () => {};
const Draft = () => {
  useRegisterDraftFlusher(() => flushDraft());
  return null;
};

describe('the Video panel’s region', () => {
  const panel = { ...createDefaultVideoWidgetValues([WAN, WAN_I2V]), positivePrompt: 'the panel’s prompt', seed: 1 };
  let bound: VideoRegionBinding | null;
  const valuesOf = () => bound!.read(panel, undefined)!.values;
  /** Two regions, the first with settings of its own: Wan i2v, seed 9, prompted "a fox". */
  const withRegions = () => {
    for (const start of [0, 4 * SECOND]) {
      store.edit((current) =>
        addRegion(current, createFreeRegion(current.tracks[0]!.id, start, SECOND), {
          fps: 24,
          height: 720,
          width: 1280,
        })
      );
    }
    const [first, second] = doc().regions.map((region) => region.id);
    const settings = { ...createDefaultVideoWidgetValues([WAN_I2V]), seed: 9 };
    store.edit((current) => setRegionSettings(current, first!, settings, 'a fox'));
    return [first!, second!] as const;
  };

  beforeEach(() => {
    bound = null;
    generation = stubGenerationPort({
      bindPanel: (binding) => {
        bound = binding;
      },
      videoValues: panel,
    });
  });

  it('is the selected region, with its own values over the panel’s, and none once deselected or deleted', async () => {
    const [first, second] = withRegions();
    await render();
    expect(bound).toBeNull();

    await act(() => store.select(first));
    expect(bound!.read(panel, undefined)!.name).toBe('a fox');
    expect(valuesOf()).toMatchObject({ model: { key: WAN_I2V.key }, positivePrompt: 'a fox', seed: 9 });
    await act(() => store.select(second));
    // A region without settings takes the panel's, its prompt too.
    expect(valuesOf()).toMatchObject({ model: { key: WAN.key }, positivePrompt: 'the panel’s prompt', seed: 1 });

    await act(() => bound!.release());
    expect(store.getSnapshot().selectedId).toBeNull();
    expect(bound).toBeNull();
    await act(() => store.select(first));
    await act(() => void store.edit((current) => removeRegion(current, first)));
    expect(bound).toBeNull();
  });

  it('saves edits into the region, a burst of them to one field as one undo step', async () => {
    const [first] = withRegions();
    store.select(first);
    await render();
    const before = doc();

    for (const prompt of ['a fox l', 'a fox le', 'a fox leaps']) {
      await act(() => bound!.write({ ...valuesOf(), positivePrompt: prompt }, ['positivePrompt']));
    }
    await act(() => bound!.write({ ...valuesOf(), seed: 5 }, ['seed']));
    expect(doc().regions[0]).toMatchObject({ prompt: 'a fox leaps', settings: { seed: 5 } });
    expect(valuesOf()).toMatchObject({ positivePrompt: 'a fox leaps', seed: 5 });

    await run('timeline.undo');
    expect(doc().regions[0]).toMatchObject({ prompt: 'a fox leaps', settings: { seed: 9 } });
    await run('timeline.undo');
    expect(doc()).toEqual(before);
  });

  it('resizes the region from Frames on its model’s grid, and says why when the timeline refuses', async () => {
    const notice = vi.spyOn(toaster, 'create');
    const [first] = withRegions();
    store.select(first);
    await render();
    const length = () => doc().regions.find((region) => region.id === first)!.duration;
    // Wan i2v runs at 16 fps on a 4n + 1 grid: the one-second region is 16 frames, which its run makes 17.
    expect(valuesOf().numFrames).toBe(17);

    await act(() => bound!.write({ ...valuesOf(), numFrames: 48 }, ['numFrames']));
    // 48 snaps to 49, 3.0625 s, half way between sequence frames 73 and 74.
    expect(length()).toBe((74 / 24) * SECOND);
    expect(valuesOf().numFrames).toBe(49);
    await run('timeline.undo');
    expect(length()).toBe(SECOND);

    // 81 frames would run into the region at 4 s.
    await act(() => bound!.write({ ...valuesOf(), numFrames: 81 }, ['numFrames']));
    expect(length()).toBe(SECOND);
    expect(valuesOf().numFrames).toBe(17);
    expect(notice).toHaveBeenCalledWith(expect.objectContaining({ title: 'That edit does not fit the sequence' }));
  });

  it('commits typing still in a draft to the region it was typed for before the next is selected', async () => {
    const [first, second] = withRegions();
    let typed: string | null = null;
    flushDraft = () => {
      if (typed !== null) {
        bound?.write({ ...valuesOf(), positivePrompt: typed }, ['positivePrompt']);
        typed = null;
      }
    };
    await act(() =>
      root?.render(
        <Harness>
          <Draft />
          <TimelineStoreProvider value={store}>
            <TimelineEditor runtime={runtime} />
          </TimelineStoreProvider>
        </Harness>
      )
    );

    await act(() => store.select(first));
    typed = 'a hen';
    await act(() => store.select(second));
    expect(doc().regions.map((region) => region.prompt)).toEqual(['a hen', '']);
    expect(valuesOf().positivePrompt).toBe('the panel’s prompt');
  });

  it('generates on the region’s values, and a new region from Invoke starts on the panel’s', async () => {
    const submit = vi.fn();
    type Claim = Parameters<SequenceGenerationPort['claimInvoke']>[0];
    let claim: Claim | null = null;
    const claimInvoke = (next: Claim) => {
      claim = next;
      return () => {};
    };
    generation = { ...generation, claimInvoke, submit };
    const [first] = withRegions();
    // Its own model, Wan i2v, makes it from a first frame; the panel's could not.
    store.edit((current) => setKeyframe(current, first, 'start', { imageName: 'a.png' }));
    store.select(first);
    await render();

    await userEvent.click(await anyButton('Generate a video take'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]![0]).toEqual([
      expect.objectContaining({ values: expect.objectContaining({ positivePrompt: 'a fox', seed: 9 }) }),
    ]);

    await act(() => store.select(null));
    await vi.waitFor(() => expect(claim?.description).toContain('adds a timeline region'));
    await act(() => claim!.run(false));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledTimes(2));
    const made = doc().regions[2]!;
    expect(made).toMatchObject({ prompt: 'the panel’s prompt', settings: { model: { key: WAN.key }, seed: 1 } });
    expect(submit.mock.calls[1]![0]).toEqual([
      expect.objectContaining({
        target: expect.objectContaining({ regionId: made.id }),
        values: expect.objectContaining({ positivePrompt: 'the panel’s prompt', seed: 1 }),
      }),
    ]);
  });

  it('runs a region on the references its model takes, and refuses them beside its keyframes', async () => {
    const REF2VA = {
      ...WAN,
      base: 'minimax-h3',
      format: 'checkpoint',
      key: 'h3-ref2va',
      name: 'MiniMax H3 Ref2VA',
      variant: 'ref2va',
    } as ModelConfig;
    const reference = {
      detail: 'match',
      image: { height: 1, image_name: 'ref.png', width: 1 },
      kind: 'image',
    } as const;
    const submit = vi.fn();
    generation = { ...generation, submit };
    const [first] = withRegions();
    const settings = { ...createDefaultVideoWidgetValues([REF2VA]), references: [reference] };
    store.edit((current) => setRegionSettings(current, first, settings, 'a fox'));
    store.select(first);
    await render();

    await userEvent.click(await anyButton('Generate a video take'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]![0]).toEqual([
      expect.objectContaining({ values: expect.objectContaining({ references: [reference] }) }),
    ]);

    await act(() => void store.edit((current) => setKeyframe(current, first, 'start', { imageName: 'a.png' })));
    const generate = [...host!.querySelectorAll('button')].find((button) =>
      button.textContent?.startsWith('Generate a video take')
    )!;
    expect(generate.getAttribute('aria-disabled')).toBe('true');
    expect(generate.textContent).toContain('takes references in place of keyframes');
  });

  it('hands the panel its track’s lock, which it shows, and runs a locked region without saving to it', async () => {
    const submit = vi.fn();
    generation = { ...generation, submit, videoValues: createDefaultVideoWidgetValues([WAN]) };
    const [, second] = withRegions();
    store.select(second);
    await render();
    const before = bound;
    expect(before!.read(panel, undefined)!.locked).toBe(false);

    await act(() => void store.edit((current) => updateTrack(current, current.tracks[0]!.id, { locked: true })));
    expect(bound).not.toBe(before);
    expect(bound!.read(panel, undefined)!.locked).toBe(true);

    // Without settings of its own it runs on the panel's, which a locked track keeps out of it.
    await userEvent.click(await anyButton('Generate a video take'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(doc().regions.find((region) => region.id === second)!.settings).toBeNull();
  });

  it('refuses to run a region whose missing model the panel’s could stand in for only by dropping what it holds', async () => {
    const REF2VA = {
      ...WAN,
      base: 'minimax-h3',
      format: 'checkpoint',
      key: 'h3-ref2va',
      variant: 'ref2va',
    } as ModelConfig;
    const reference = {
      detail: 'match',
      image: { height: 1, image_name: 'ref.png', width: 1 },
      kind: 'image',
    } as const;
    const submit = vi.fn();
    generation = { ...generation, models: [WAN], submit, videoValues: createDefaultVideoWidgetValues([WAN]) };
    const [first] = withRegions();
    const settings = { ...createDefaultVideoWidgetValues([REF2VA]), references: [reference] };
    store.edit((current) => setRegionSettings(current, first, settings, 'a fox'));
    store.select(first);
    await render();

    expect(bound!.read(panel, [WAN])!.lost).toEqual([{ count: 1, key: 'references' }]);
    const generate = [...host!.querySelectorAll('button')].find((button) =>
      button.textContent?.startsWith('Generate a video take')
    )!;
    expect(generate.getAttribute('aria-disabled')).toBe('true');
    expect(generate.textContent).toContain("the Video panel's model would drop its 1 reference");
    expect(doc().regions[0]!.settings).toMatchObject({ references: [reference] });
  });

  it.each(['before', 'during'] as const)(
    'refuses to regenerate part of a region whose settings the panel’s model cannot hold, found %s the run',
    async (found) => {
      const REF2VA = {
        ...WAN,
        base: 'minimax-h3',
        format: 'checkpoint',
        key: 'h3-ref2va',
        name: 'MiniMax H3 Ref2VA',
        variant: 'ref2va',
      } as ModelConfig;
      const OTHER_REF2VA = { ...REF2VA, key: 'h3-ref2va-2' } as ModelConfig;
      const reference = {
        detail: 'match',
        image: { height: 1, image_name: 'ref.png', width: 1 },
        kind: 'image',
      } as const;
      const submit = vi.fn();
      const onWan = createDefaultVideoWidgetValues([WAN]);
      generation = {
        ...generation,
        models: [WAN, OTHER_REF2VA],
        // Switched to Wan since the last render, the panel is found out only as the run reads it.
        readVideoValues: () => onWan,
        submit,
        videoValues: found === 'before' ? onWan : createDefaultVideoWidgetValues([OTHER_REF2VA]),
      };
      // Long enough for a run H3 makes.
      const region = createFreeRegion(doc().tracks[0]!.id, 0, 20 * SECOND);
      store.edit((current) => addRegion(current, region, { fps: 24, height: 720, width: 1280 }));
      const settings = { ...createDefaultVideoWidgetValues([REF2VA]), references: [reference] };
      store.edit((current) => setRegionSettings(current, region.id, settings, 'a fox'));
      offerAndAccept(region.id, 'long.mp4');
      store.setSpan({ end: 12 * SECOND, itemId: region.id, start: 2 * SECOND });
      await render();
      const before = doc();
      const notice = vi.spyOn(toaster, 'create');
      const lost = "the Video panel's model would drop its 1 reference";
      const regenerate = await vi.waitFor(() => {
        const button = [...host!.querySelectorAll('button')].find((candidate) =>
          candidate.textContent?.startsWith('Regenerate selection')
        );
        expect(button).toBeDefined();
        return button!;
      });

      if (found === 'before') {
        expect(regenerate.getAttribute('aria-disabled')).toBe('true');
        expect(regenerate.textContent).toContain(lost);
      } else {
        await userEvent.click(regenerate);
        await vi.waitFor(() =>
          expect(notice).toHaveBeenCalledWith(
            expect.objectContaining({ description: expect.stringContaining(lost), title: expect.any(String) })
          )
        );
      }
      expect(submit).not.toHaveBeenCalled();
      expect(doc()).toEqual(before);
      notice.mockRestore();
    }
  );

  it('counts the LoRAs a stand-in model cannot use as lost, but not those no longer installed', async () => {
    const lora = (key: string) =>
      ({ base: 'wan', key, name: key, type: 'lora', variant: 'a14b' }) as unknown as ModelConfig;
    const H3 = { ...WAN, base: 'minimax-h3', format: 'checkpoint', key: 'h3', variant: 'fl2va' } as ModelConfig;
    const [first] = withRegions();
    const settings = {
      ...createDefaultVideoWidgetValues([{ ...WAN, key: 'wan-gone' } as ModelConfig]),
      loras: ['installed', 'gone'].map((key) => ({ isEnabled: true, model: lora(key), weight: 0.8 })),
    };
    store.edit((current) => setRegionSettings(current, first, settings as never, 'a fox'));
    store.select(first);
    await render();

    const lost = (model: ModelConfig) =>
      bound!.read(createDefaultVideoWidgetValues([model]), [model, lora('installed')])!.lost;
    expect(lost(H3)).toEqual([{ count: 1, key: 'loras' }]);
    expect(lost(WAN)).toEqual([]);
  });

  it('refuses to regenerate part of a region whose model is gone with none to stand in', async () => {
    generation = { ...generation, models: [], videoValues: createDefaultVideoWidgetValues([]) };
    const [first] = withRegions();
    offerAndAccept(first);
    store.setSpan({ end: 0.75 * SECOND, itemId: first, start: 0.25 * SECOND });
    await render();

    const regenerate = [...host!.querySelectorAll('button')].find((candidate) =>
      candidate.textContent?.startsWith('Regenerate selection')
    )!;
    expect(regenerate.getAttribute('aria-disabled')).toBe('true');
    expect(regenerate.textContent).toContain('model');
  });

  it('runs an extension on its settings as they are once its source is read, not as they were before', async () => {
    const submit = vi.fn();
    generation = { ...generation, submit, videoValues: createDefaultVideoWidgetValues([WAN_I2V]) };
    withFox();
    const fox = clipsOf('video')[0]!;
    store.edit((current) => extendClip(current, fox.id, SECOND));
    const extension = doc().regions[0]!.id;
    store.select(extension);
    await render();
    let release!: () => void;
    videoGate.wait = new Promise((resolve) => {
      release = resolve;
    });

    await userEvent.click(await anyButton('Generate a video take'));
    await act(() => bound!.write({ ...valuesOf(), seed: 42 }, ['seed']));
    await act(() => release());
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]![0][0].values.seed).toBe(42);
    expect(doc().regions[0]!.settings).toMatchObject({ seed: 42 });
  });

  it('commits a draft to the region before the timeline closes and stops saving', async () => {
    const [first] = withRegions();
    const project = storedProject(doc());
    let typed: string | null = null;
    flushDraft = () => {
      if (typed !== null) {
        bound?.write({ ...valuesOf(), positivePrompt: typed }, ['positivePrompt']);
        typed = null;
      }
    };
    const show = (timeline: boolean) =>
      act(() =>
        root?.render(
          <Harness>
            <Draft />
            {timeline ? (
              <SequenceProjectProvider value={project.port}>
                <TimelineWidgetView runtime={runtime} />
              </SequenceProjectProvider>
            ) : null}
          </Harness>
        )
      );
    await show(true);
    await act(() => host!.querySelector<HTMLElement>(`[data-region-id="${first}"]`)!.focus());
    expect(bound).not.toBeNull();

    typed = 'a hen';
    const held = bound!;
    await show(false);
    expect((project.port.read() as SequenceDocument).regions[0]!.prompt).toBe('a hen');
    // A target the panel pinned before it closed now finds nothing, so a late write reports it gone.
    expect(held.read(panel, undefined)).toBeNull();
  });

  it('runs the prompt still in the panel’s draft, and leaves a region a refused run would change untouched', async () => {
    const submit = vi.fn();
    let refusal: string[] = [];
    generation = { ...generation, submit, validate: () => refusal };
    const [, second] = withRegions();
    let typed: string | null = null;
    flushDraft = () => {
      if (typed !== null) {
        bound?.write({ ...valuesOf(), positivePrompt: typed }, ['positivePrompt']);
        typed = null;
      }
    };
    store.select(second);
    await act(() =>
      root?.render(
        <Harness>
          <Draft />
          <TimelineStoreProvider value={store}>
            <TimelineEditor runtime={runtime} />
          </TimelineStoreProvider>
        </Harness>
      )
    );
    const notice = vi.spyOn(toaster, 'create');
    const before = () => doc().regions.find((region) => region.id === second)!;
    const untouched = before();

    // Refused only by the run's own check, after the claim offered it.
    const generate = await anyButton('Generate a video take');
    refusal = ['No room for this'];
    await userEvent.click(generate);
    await vi.waitFor(() =>
      expect(notice).toHaveBeenCalledWith(expect.objectContaining({ description: 'No room for this' }))
    );
    expect(submit).not.toHaveBeenCalled();
    expect(before()).toBe(untouched);

    refusal = [];
    typed = 'a hen';
    await userEvent.click(await anyButton('Generate a video take'));
    await vi.waitFor(() => expect(submit).toHaveBeenCalledOnce());
    expect(submit.mock.calls[0]![0][0].values.positivePrompt).toBe('a hen');
  });

  it('keeps the region it hands the panel through a language change', async () => {
    const [first] = withRegions();
    store.select(first);
    await render();
    const held = bound!;

    await act(() => i18n.changeLanguage('de'));
    await act(() => i18n.changeLanguage('en'));
    expect(bound).toBe(held);
    expect(held.read(panel, undefined)).not.toBeNull();
  });

  it('neither saves nor queues a run whose timeline closed during its lookups', async () => {
    const submit = vi.fn();
    generation = { ...generation, submit };
    const [first] = withRegions();
    store.edit((current) => setKeyframe(current, first, 'start', { imageName: 'a.png' }));
    const project = storedProject(doc());
    const show = (timeline: boolean) =>
      act(() =>
        root?.render(
          <Harness>
            {timeline ? (
              <SequenceProjectProvider value={project.port}>
                <TimelineWidgetView runtime={runtime} />
              </SequenceProjectProvider>
            ) : null}
          </Harness>
        )
      );
    await show(true);
    await act(() => host!.querySelector<HTMLElement>(`[data-region-id="${first}"]`)!.focus());
    let release!: () => void;
    imageGate.wait = new Promise((resolve) => {
      release = resolve;
    });

    await userEvent.click(await anyButton('Generate a video take'));
    const saved = project.port.read();
    await show(false);
    await act(() => release());
    await new Promise((resolve) => {
      setTimeout(resolve, 50);
    });
    expect(submit).not.toHaveBeenCalled();
    expect(project.port.read()).toBe(saved);
  });
});
