import type * as GalleryQueries from '@features/gallery/queries';
import type { SequenceProjectPort } from '@features/sequence/core/projectSync';

/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import { ChakraProvider } from '@chakra-ui/react';
import { DndContext, KeyboardSensor, MouseSensor, useDraggable, useSensor, useSensors } from '@dnd-kit/core';
import { getGalleryItemDragData } from '@features/gallery/utility';
import { addClip, addTrack, addTransition, moveClip, placeVideo, unlinkClip } from '@features/sequence/core/edits';
import { createTimelineStore, type TimelineStore } from '@features/sequence/core/timelineStore';
import { dragWithMouse } from '@platform/browser/mouseDrag.testing';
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

import { SequenceProjectProvider } from './SequenceProjectContext';
import { TimelineStoreProvider } from './TimelineContext';
import { TimelineEditor, type TimelineRuntimeApi, TimelineWidgetView } from './TimelineWidgetView';

declare module 'vitest/browser' {
  interface BrowserCommands {
    mouseDragPath: (points: readonly { x: number; y: number }[], frameWidth: number) => Promise<void>;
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
const sound = vi.hoisted(() => ({ hasAudio: undefined as boolean | undefined }));
/** The gallery's answer for a video's audio peaks: fox.mp4 at full scale throughout, unless a test holds it. */
const peaks = vi.hoisted(() => {
  const loud = (_videoName: string) => Promise.resolve({ peaks: new Uint8Array(400).fill(255), peaksPerSecond: 100 });
  return { fetch: loud, loud };
});
vi.mock('@features/gallery', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  galleryItems: {
    resolve: (ref: { name: string }) =>
      Promise.resolve({
        ...FOX,
        ...(sound.hasAudio === undefined ? {} : { hasAudio: sound.hasAudio }),
        name: ref.name,
      }),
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
            <DraggedVideo />
            <div style={{ display: 'flex', height: 360, width: 960 }}>
              {children ?? (
                <TimelineStoreProvider value={store}>
                  <TimelineEditor runtime={runtime} />
                </TimelineStoreProvider>
              )}
            </div>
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
  peaks.fetch = peaks.loud;
  queryClient = new QueryClient();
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
    expect(readout()).toContain('160 px/s');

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
    const clientX = scroller.getBoundingClientRect().left + 168 + x;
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
      await userEvent.click(element, { button: 'right' });
      const item = await vi.waitFor(() => {
        const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"], [role="menuitemradio"]')].find(
          (candidate) => candidate.textContent === label
        );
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

  it('links an unlinked video with its sound again from the clip menu', async () => {
    withFox();
    store.edit((document) => unlinkClip(document, document.clips[0]!.id));
    await render();

    await act(() => videoClip().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    const link = await vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((candidate) =>
        candidate.textContent?.startsWith('Link with')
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
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((candidate) =>
        candidate.textContent?.startsWith('Dissolve')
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
        const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((candidate) =>
          candidate.textContent?.startsWith('Delete track')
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

  it('offers no transition between clips too short for one frame of it', async () => {
    const frame = { ...FOX, audio: 'none' as const, durationSeconds: 1 / 24 };
    store.edit((document) => placeVideo(document, frame, { start: 0, trackId: document.tracks[0]!.id }));
    store.edit((document) => placeVideo(document, frame, { start: SECOND / 24, trackId: document.tracks[0]!.id }));
    await render();

    // A frame is under a pixel wide at this zoom, so the menu opens as a context-menu event would open it.
    await act(() => videoClip().dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true })));
    const dissolve = await vi.waitFor(() => {
      const found = [...document.querySelectorAll<HTMLElement>('[role="menuitem"]')].find((candidate) =>
        candidate.textContent?.startsWith('Dissolve')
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
    const target = lane(1).getBoundingClientRect();
    const from = center(videoClip());

    await dragBy(from, 40, target.top + target.height / 2 - from.y);

    expect(clipsOf('video')[0]).toMatchObject({ start: SECOND, trackId: doc().tracks[1]!.id });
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

    await userEvent.keyboard('{Alt>}{ArrowDown}{/Alt}');
    expect(clipsOf('video')[0]!.trackId).toBe(doc().tracks[1]!.id);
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
