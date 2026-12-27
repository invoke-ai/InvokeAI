import { ChakraProvider } from '@chakra-ui/react';
import { DndContext } from '@dnd-kit/core';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { expect, it, vi } from 'vitest';

import { PreviewFrame } from './PreviewFrame';
import {
  clearVideoSpanPlaybackState,
  consumeVideoSpanPlaybackRequest,
  getVideoSpanPlaybackRequest,
  getVideoSpanPlaybackState,
  requestVideoSpanPlayback,
} from './spanPlaybackRequest';

const playerModule = vi.hoisted(() => {
  let release = (): void => {};
  const loaded = new Promise<void>((resolve) => {
    release = resolve;
  });

  return { loaded, release: () => release() };
});

vi.mock('@platform/ui/video-player/VideoPlayer', async (importOriginal) => {
  await playerModule.loaded;

  return importOriginal();
});

vi.mock('@features/identity', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  refreshProtectedMediaCookie: () => Promise.resolve(false),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const i18n = createInstance();
void i18n.use(initReactI18next).init({ initAsync: false, lng: 'en', resources: { en: { translation: {} } } });

const POSTER = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';

const SOURCE = {
  itemKey: 'video:clip.mp4',
  kind: 'video',
  label: 'Video clip.mp4',
  poster: POSTER,
  src: '/scripts/mock-assets/fixture-video.mp4',
} as const;

it('counts the parked span TTL from the click timestamp rather than from lazy player mount', async () => {
  const host = document.body.appendChild(document.createElement('div'));
  const root = createRoot(host);
  const baseNow = Date.now();
  let fakeNow = baseNow;
  let mediaReadyState: number = HTMLMediaElement.HAVE_NOTHING;
  const nowSpy = vi.spyOn(Date, 'now').mockImplementation(() => fakeNow);
  // Keep metadata unloaded until the test explicitly delivers it at +16s, even when Chromium caches the fixture clip.
  const readyStateSpy = vi
    .spyOn(HTMLMediaElement.prototype, 'readyState', 'get')
    .mockImplementation(() => mediaReadyState);
  const blockTrustedLoadedMetadata = (event: Event): void => {
    if (event.isTrusted && event.target instanceof HTMLMediaElement) {
      event.stopImmediatePropagation();
    }
  };
  document.addEventListener('loadedmetadata', blockTrustedLoadedMetadata, true);

  try {
    // Request a span at t=0 while the lazy player chunk is still suspended.
    requestVideoSpanPlayback({ endSeconds: 2, itemKey: SOURCE.itemKey, startSeconds: 0.5 });

    await act(async () => {
      root.render(
        <I18nextProvider i18n={i18n}>
          <ChakraProvider value={system}>
            <DndContext>
              <PreviewFrame
                frameHeight={576}
                frameWidth={1024}
                isLive={false}
                shouldAntialiasLiveImage={false}
                source={SOURCE}
                variant="framed"
              />
            </DndContext>
          </ChakraProvider>
        </I18nextProvider>
      );
      await new Promise((resolve) => {
        setTimeout(resolve, 50);
      });
    });

    // The eager shell consumed the request while the lazy player is still blocked.
    expect(host.querySelector('video')).toBeNull();
    expect(getVideoSpanPlaybackRequest()).toBeNull();

    // Release the lazy player at +10s (still within the 15s TTL, so the player parks the span).
    fakeNow = baseNow + 10_000;
    playerModule.release();

    await vi.waitFor(
      async () => {
        await act(async () => {});
        expect(host.querySelector('video')).not.toBeNull();
      },
      { timeout: 10_000 }
    );
    expect(getVideoSpanPlaybackState()).toBeNull();

    const video = host.querySelector('video')!;
    const playSpy = vi.spyOn(video, 'play').mockResolvedValue(undefined);
    try {
      // Metadata arrives at +16s from the click (6s after mount, > 15s TTL from click) -> must not play.
      fakeNow = baseNow + 16_000;
      mediaReadyState = HTMLMediaElement.HAVE_METADATA;
      await act(() => {
        Object.defineProperty(video, 'duration', { configurable: true, value: 4 });
        video.dispatchEvent(new Event('loadedmetadata'));
      });
      expect(getVideoSpanPlaybackState()).toBeNull();
      expect(playSpy).not.toHaveBeenCalled();
    } finally {
      playSpy.mockRestore();
    }
  } finally {
    document.removeEventListener('loadedmetadata', blockTrustedLoadedMetadata, true);
    readyStateSpy.mockRestore();
    nowSpy.mockRestore();
    const request = getVideoSpanPlaybackRequest();
    if (request) {
      consumeVideoSpanPlaybackRequest(request.token);
    }
    const state = getVideoSpanPlaybackState();
    if (state) {
      clearVideoSpanPlaybackState(state.token);
    }
    await act(() => root.unmount());
    host.remove();
  }
});
