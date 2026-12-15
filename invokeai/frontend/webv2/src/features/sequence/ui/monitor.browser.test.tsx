/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import { ChakraProvider } from '@chakra-ui/react';
import { DndContext } from '@dnd-kit/core';
import { FORMAT_24, FRAME_24, makeClip, makeDocument, SECOND } from '@features/sequence/core/sequence.testing';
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
      Promise.resolve({ fullUrl: `/scripts/mock-assets/fixture-video.mp4#${ref.name}`, kind: 'video', name: ref.name }),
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
});
