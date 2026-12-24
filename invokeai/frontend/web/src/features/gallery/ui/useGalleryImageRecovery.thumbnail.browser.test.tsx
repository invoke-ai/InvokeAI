import { ChakraProvider } from '@chakra-ui/react';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { commands } from 'vitest/browser';

import { GalleryThumbnailImage } from './useGalleryImageRecovery';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const routes = commands as typeof commands & {
  startThumbnailRoute: (pathnames: string[], options?: { failures?: number; status?: number }) => Promise<void>;
  stopThumbnailRoute: () => Promise<void>;
};

const i18n = createInstance();
void i18n.use(initReactI18next).init({
  initAsync: false,
  lng: 'en',
  resources: {
    en: { translation: { widgets: { gallery: { missingFile: { labelled: '{{label}}, file not found' } } } } },
  },
});

const GONE = '/api/v1/images/i/gone.png/thumbnail';
const HERE = '/api/v1/images/i/here.png/thumbnail';

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  accountLifecycle.activate('thumbnail-image-user');
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  vi.useFakeTimers({ shouldAdvanceTime: true, toFake: ['setTimeout', 'clearTimeout'] });
});

afterEach(async () => {
  vi.useRealTimers();
  await act(() => root.unmount());
  host.remove();
  await routes.stopThumbnailRoute();
  accountLifecycle.invalidate();
});

const renderImages = async (alt: string) => {
  await routes.startThumbnailRoute([GONE], { failures: 1_000, status: 410 });
  await act(() =>
    root.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <GalleryThumbnailImage alt={alt} url={GONE} />
          <GalleryThumbnailImage alt="kept" url={HERE} />
        </ChakraProvider>
      </I18nextProvider>
    )
  );
  await vi.waitFor(
    async () => {
      await act(() => vi.advanceTimersByTimeAsync(500));
      expect(host.querySelector('img[alt="kept"]')).not.toBeNull();
      expect(host.querySelectorAll('img[src*="gone.png"]')).toHaveLength(0);
    },
    { timeout: 10_000 }
  );
};

describe('GalleryThumbnailImage', () => {
  it('replaces an image whose file the server says is gone with a icon named after the image, and leaves other images alone', async () => {
    await renderImages('Item 1');

    const stand = host.querySelector('[role="img"]');
    expect(stand?.getAttribute('aria-label')).toBe('Item 1, file not found');
    expect(host.querySelectorAll('button')).toHaveLength(0);
  });

  it('hides the stand-in of a decorative thumbnail from assistive technology', async () => {
    await renderImages('');

    expect(host.querySelector('[role="img"]')).toBeNull();
    expect(host.querySelector('[aria-hidden="true"]:not(svg)')).not.toBeNull();
  });
});
