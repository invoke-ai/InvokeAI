/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import { ChakraProvider } from '@chakra-ui/react';
import { DndContext } from '@dnd-kit/core';
import { markInOut, moveClip, setInOut } from '@features/sequence/core/edits';
import {
  FORMAT_24,
  FRAME_24,
  makeClip,
  makeDocument,
  makeRegion,
  SECOND,
} from '@features/sequence/core/sequence.testing';
import { createTimelineStore, type TimelineStore } from '@features/sequence/core/timelineStore';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import i18next from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import type { TimelineRuntimeApi } from './TimelineWidgetView';

import { stubGenerationPort } from './generation.testing';
import { SequenceGenerationProvider } from './SequenceProjectContext';
import { TimelineStoreProvider } from './TimelineContext';
import { TimelineEditor } from './TimelineWidgetView';

// One 1 s fixture serves every clip; the fragment keeps each clip's source distinct.
vi.mock('@features/gallery', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  galleryItems: {
    resolve: (ref: { name: string }) =>
      Promise.resolve({
        durationSeconds: 1,
        fullUrl: `/scripts/mock-assets/fixture-video.mp4#${ref.name}`,
        kind: 'video',
        name: ref.name,
      }),
  },
}));
vi.mock('./clipFrameGrabber', () => ({
  createClipFrameGrabber: () => ({
    hold: () => () => {},
    peek: () => null,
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
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const commands = new Map<string, () => unknown>();
const keys = new Map<string, string[]>();
const repeatIgnored = new Set<string>();
const runtime: TimelineRuntimeApi = {
  commands: {
    register: ({ handler, id }) => {
      commands.set(id, handler);
      return () => commands.delete(id);
    },
  },
  hotkeys: {
    register: ({ commandId, defaultKeys, ignoreRepeat }) => {
      keys.set(commandId, defaultKeys);
      if (ignoreRepeat) {
        repeatIgnored.add(commandId);
      }
      return () => keys.delete(commandId);
    },
  },
};

let host: HTMLDivElement;
let root: Root;
let store: TimelineStore;

beforeEach(async () => {
  // Two 1 s clips with half a second of nothing between them.
  store = createTimelineStore(
    makeDocument({
      clips: [
        makeClip('one', { source: { in: 0, out: SECOND, stream: 'video', videoName: 'one.mp4' } }),
        makeClip('two', { source: { in: 0, out: SECOND, stream: 'video', videoName: 'two.mp4' }, start: 1.5 * SECOND }),
      ],
      format: FORMAT_24,
    })
  );
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <QueryClientProvider client={new QueryClient()}>
            <DndContext>
              <SequenceGenerationProvider value={stubGenerationPort()}>
                <TimelineStoreProvider value={store}>
                  <div style={{ display: 'flex', height: 640, width: 960 }}>
                    <TimelineEditor runtime={runtime} />
                  </div>
                </TimelineStoreProvider>
              </SequenceGenerationProvider>
            </DndContext>
          </QueryClientProvider>
        </ChakraProvider>
      </I18nextProvider>
    )
  );
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

/** The picture element on show, or null for black. */
const shown = () =>
  [...host.querySelectorAll<HTMLVideoElement>('[data-monitor-picture]')].find(
    (video) => video.style.visibility === 'visible'
  ) ?? null;
const playhead = () => store.getSnapshot().playhead;
/** The shown element is playing the frame under the playhead, within a quarter second; `start` is its clip's. */
const tracksPlayhead = (start: number) => {
  const video = shown()!;
  expect(video.paused).toBe(false);
  expect(Math.abs(video.currentTime - (playhead() - start) / SECOND)).toBeLessThan(0.25);
};
const button = (name: string) => host.querySelector<HTMLButtonElement>(`button[aria-label="${name}"]`)!;

describe('sequence monitor', () => {
  it('plays across the cut into the next clip, shows black in the gap, and pauses where it is', async () => {
    await vi.waitFor(() => expect(shown()?.src).toMatch(/#one\.mp4$/));

    await act(() => button('Play').click());
    await vi.waitFor(() => expect(playhead()).toBeGreaterThan(1.1 * SECOND), { timeout: 3000 });
    await vi.waitFor(() => expect(shown()?.src).toMatch(/#two\.mp4$/), { timeout: 3000 });
    await vi.waitFor(() => tracksPlayhead(1.5 * SECOND));

    await act(() => button('Pause').click());
    const stopped = playhead();
    await new Promise((resolve) => {
      setTimeout(resolve, 200);
    });
    expect(playhead()).toBe(stopped);

    await act(() => store.setPlayhead(1.25 * SECOND));
    expect(shown()).toBeNull();
    expect(host.querySelector<HTMLImageElement>('[data-monitor-image]')!.style.visibility).toBe('hidden');
  });

  it('stops on the last frame with its picture up, and plays from there again from the start', async () => {
    const last = 2.5 * SECOND - FRAME_24;
    await act(() => store.setPlayhead(2.4 * SECOND));
    await act(() => button('Play').click());
    await vi.waitFor(() => expect(button('Play')).not.toBeNull(), { timeout: 3000 });
    // On the last frame: its start, or where the playhead already was within it.
    expect(playhead()).toBeGreaterThanOrEqual(last);
    expect(playhead()).toBeLessThan(2.5 * SECOND);
    await vi.waitFor(() => expect(shown()?.src).toMatch(/#two\.mp4$/));

    await act(() => button('Play').click());
    expect(playhead()).toBeLessThan(SECOND);
  });

  it('follows seeks made while playing', async () => {
    await act(() => button('Play').click());
    await vi.waitFor(() => expect(playhead()).toBeGreaterThan(0.1 * SECOND));
    await act(() => store.setPlayhead(0.6 * SECOND));
    await new Promise((resolve) => {
      setTimeout(resolve, 100);
    });
    await act(() => store.setPlayhead(0.2 * SECOND));
    await vi.waitFor(() => tracksPlayhead(0));
  });

  it('toggles playback with Space, a held one once, and from a focused clip', async () => {
    expect(keys.get('timeline.playPause')).toEqual(['space']);
    expect(repeatIgnored.has('timeline.playPause')).toBe(true);
    await act(() => void commands.get('timeline.playPause')!());
    expect(button('Pause')).not.toBeNull();
    await vi.waitFor(() => expect(playhead()).toBeGreaterThan(0));

    await act(() => void commands.get('timeline.playPause')!());
    expect(button('Play')).not.toBeNull();

    // A focused clip is a button, which the workbench leaves Space to: the timeline plays from it, Enter selects.
    host.querySelector<HTMLElement>('[data-clip-id="one"]')!.focus();
    await act(() => store.select(null));
    await userEvent.keyboard(' ');
    expect(button('Pause')).not.toBeNull();
    expect(store.getSnapshot().selectedId).toBeNull();
    await userEvent.keyboard('{Enter}');
    expect(store.getSnapshot().selectedId).toBe('one');
  });

  it('marks in to out with I and O, and loops over it with Loop on', async () => {
    expect([keys.get('timeline.markIn'), keys.get('timeline.markOut')]).toEqual([['i'], ['o']]);
    await act(() => store.setPlayhead(0.5 * SECOND));
    await act(() => void commands.get('timeline.markIn')!());
    await act(() => store.setPlayhead(0.9 * SECOND));
    await act(() => void commands.get('timeline.markOut')!());
    expect(store.getSnapshot().document.inOut).toEqual({ end: 22 * FRAME_24, start: 12 * FRAME_24 });
    expect(host.querySelector('[data-testid="timeline-in-out"]')).not.toBeNull();

    const loop = button('Loop playback');
    await act(() => loop.click());
    expect(loop.getAttribute('aria-pressed')).toBe('true');

    const seen: number[] = [];
    const unsubscribe = store.subscribe(() => seen.push(playhead()));
    // Outside the range, playback starts from in.
    await act(() => store.setPlayhead(0));
    seen.length = 0;
    await act(() => button('Play').click());
    await vi.waitFor(() => expect(seen.findIndex((t, index) => index > 0 && t < seen[index - 1]!)).toBeGreaterThan(0), {
      timeout: 3000,
    });
    unsubscribe();
    expect(Math.min(...seen)).toBeGreaterThanOrEqual(12 * FRAME_24);
    expect(Math.max(...seen)).toBeLessThan(22 * FRAME_24);
    expect(button('Pause')).not.toBeNull();
    await vi.waitFor(() => tracksPlayhead(0));
  });

  it('plays in to out once from outside it, then stops on its last frame, and plays on from a seek past out', async () => {
    const [start, end] = [12 * FRAME_24, 20 * FRAME_24];
    await act(() => store.edit((doc) => setInOut(doc, { end, start })));
    const playOnce = async () => {
      const seen: number[] = [];
      const unsubscribe = store.subscribe(() => seen.push(playhead()));
      await act(() => button('Play').click());
      await vi.waitFor(() => expect(button('Play')).not.toBeNull(), { timeout: 3000 });
      unsubscribe();
      expect(Math.min(...seen)).toBe(start);
      expect(playhead()).toBe(end - FRAME_24);
    };
    await playOnce();
    // From the frame it stopped on, the range plays again.
    await playOnce();
    await act(() => store.setPlayhead(2 * SECOND));
    await playOnce();

    await act(() => button('Play').click());
    await act(() => store.setPlayhead(1.6 * SECOND));
    await vi.waitFor(() => expect(playhead()).toBeGreaterThan(1.8 * SECOND), { timeout: 3000 });
    expect(button('Pause')).not.toBeNull();
  });

  it('plays on when out is marked at the playhead while playing', async () => {
    await act(() => button('Play').click());
    await vi.waitFor(() => expect(playhead()).toBeGreaterThan(0.2 * SECOND));
    await act(() => void commands.get('timeline.markOut')!());
    const { end } = store.getSnapshot().document.inOut!;
    await vi.waitFor(() => expect(playhead()).toBeGreaterThan(end + 0.2 * SECOND), { timeout: 3000 });
    expect(button('Pause')).not.toBeNull();
  });

  it('keeps playing a one-frame loop, lap after lap', async () => {
    await act(() => store.setPlayhead(0.5 * SECOND));
    await act(() => void commands.get('timeline.markIn')!());
    await act(() => void commands.get('timeline.markOut')!());
    expect(store.getSnapshot().document.inOut).toEqual({ end: 13 * FRAME_24, start: 12 * FRAME_24 });
    await act(() => button('Loop playback').click());
    // A lap is a wrap: the playhead steps back.
    let laps = 0;
    let last = playhead();
    const unsubscribe = store.subscribe(() => {
      laps += Number(playhead() < last);
      last = playhead();
    });
    await act(() => button('Play').click());
    await vi.waitFor(() => expect(laps).toBeGreaterThan(3), { timeout: 5000 });
    unsubscribe();
    expect(button('Pause')).not.toBeNull();
  });

  describe('previewing a take', () => {
    const START = 0.5 * SECOND;
    const END = 1.5 * SECOND;
    // On the take's last frame: its start, or where the playhead already was within it.
    const isOnLastFrame = () => {
      expect(playhead()).toBeGreaterThanOrEqual(END - FRAME_24);
      expect(playhead()).toBeLessThan(END);
    };
    const notice = () => host.querySelector('[data-testid="timeline-monitor"] [role="status"]')?.textContent ?? null;
    const named = (name: string) =>
      [...host.querySelectorAll('button')].find((candidate) => candidate.textContent?.trim() === name)!;
    const take = (id: string) => ({ id, queueItemId: 'q', seed: 1, videoName: `${id}.mp4` });
    // A region with two staged takes, under a track whose clip covers all of it, with in to out across its middle.
    beforeEach(async () => {
      const region = makeRegion('r', { duration: SECOND, start: START, trackId: 'v2' });
      const { document } = store.getSnapshot();
      await act(() =>
        store.load({
          ...document,
          clips: [makeClip('cover', { source: { in: 0, out: 2 * SECOND, stream: 'video', videoName: 'one.mp4' } })],
          inOut: { end: SECOND, start: 0.75 * SECOND },
          regions: [{ ...region, segments: [{ ...region.segments[0]!, candidates: [take('a'), take('b')] }] }],
          tracks: [document.tracks[0]!, { ...document.tracks[0]!, id: 'v2', name: 'V2' }, document.tracks[1]!],
        })
      );
    });

    it('plays the double-clicked take alone to its last frame, again on Play, until the playhead leaves it', async () => {
      const before = store.getSnapshot().document;
      await act(() => store.select('r'));
      await userEvent.dblClick(button('Candidate 1, seed 1'));
      await vi.waitFor(() => expect(shown()?.src).toMatch(/#a\.mp4$/), { timeout: 3000 });
      expect(notice()).toBe('Previewing take 1, not accepted');
      await vi.waitFor(() => tracksPlayhead(START));
      await vi.waitFor(() => expect(button('Play')).not.toBeNull(), { timeout: 5000 });
      isOnLastFrame();

      // From its last frame it plays the whole take again, rather than run on from there.
      await act(() => button('Play').click());
      await vi.waitFor(() => expect(playhead()).toBeGreaterThan(START + 0.2 * SECOND), { timeout: 3000 });
      expect(playhead()).toBeLessThan(START + 0.6 * SECOND);
      tracksPlayhead(START);
      await vi.waitFor(() => expect(button('Play')).not.toBeNull(), { timeout: 5000 });
      isOnLastFrame();
      expect(store.getSnapshot()).toMatchObject({ document: before, past: [] });

      await act(() => store.setPlayhead(START));
      expect(notice()).not.toBeNull();
      await act(() => store.setPlayhead(0));
      expect(notice()).toBeNull();
      await vi.waitFor(() => expect(shown()?.src).toMatch(/#one\.mp4$/));
    });

    it("stops where the take does when an edit adds content after it, over the sequence's sound", async () => {
      const { document } = store.getSnapshot();
      const regions = document.regions.map((region) => ({ ...region, keepsSound: true as const }));
      const source = { in: 0, out: SECOND, stream: 'video' as const, videoName: 'one.mp4' };
      await act(() => store.load({ ...document, clips: [makeClip('cover', { source })], regions }));
      await act(() => store.select('r'));
      await userEvent.click(named('Play take'));
      await vi.waitFor(() => tracksPlayhead(START), { timeout: 3000 });
      await act(() => store.edit((doc) => moveClip(doc, 'cover', 4 * SECOND)));
      await vi.waitFor(() => expect(button('Play')).not.toBeNull(), { timeout: 5000 });
      isOnLastFrame();
      expect(notice()).toBe('Previewing take 2, not accepted');
    });

    it('plays the highlighted take of a double-clicked region, and goes back to the sequence once it is accepted', async () => {
      await userEvent.dblClick(host.querySelector('[data-region-id="r"]')!);
      await vi.waitFor(() => expect(shown()?.src).toMatch(/#b\.mp4$/), { timeout: 3000 });
      await vi.waitFor(() => tracksPlayhead(START));
      expect(notice()).toBe('Previewing take 2, not accepted');

      await userEvent.click(named('Accept'));
      await vi.waitFor(() => expect(notice()).toBeNull());
      expect(button('Play')).not.toBeNull();
      await vi.waitFor(() => expect(shown()?.src).toMatch(/#one\.mp4$/));

      await userEvent.click(named('Play take'));
      await vi.waitFor(() => expect(notice()).toBe('Previewing take 2'));
      host.querySelector<HTMLElement>('[data-region-id="r"]')!.focus();
      await userEvent.keyboard('{Escape}');
      expect(notice()).toBeNull();
    });
  });

  it('drops a handle drag whose in to out was cleared before its release', async () => {
    await act(() => store.edit((doc) => setInOut(doc, { end: 21 * FRAME_24, start: 12 * FRAME_24 })));
    const outHandle = () => host.querySelector<HTMLElement>('[data-edge="end"]')!;
    const at = (x: number, buttons: number) => ({ bubbles: true, buttons, clientX: x, pointerId: 1 });
    const { left } = outHandle().getBoundingClientRect();
    await act(() => outHandle().dispatchEvent(new PointerEvent('pointerdown', { ...at(left, 1), button: 0 })));
    await act(() => store.edit((doc) => setInOut(doc, null)));
    await act(() => store.edit((doc) => markInOut(doc, 'start', 12 * FRAME_24)));
    const range = store.getSnapshot().document.inOut!;
    // Hovering, no button held, after the handles came back.
    await act(() => outHandle().dispatchEvent(new PointerEvent('pointermove', at(left + 200, 0))));
    await act(() => outHandle().dispatchEvent(new PointerEvent('pointermove', at(left + 200, 1))));
    expect(outHandle().getAttribute('aria-valuenow')).toBe(String(range.end));
    expect(store.getSnapshot().document.inOut).toEqual(range);
  });
});
