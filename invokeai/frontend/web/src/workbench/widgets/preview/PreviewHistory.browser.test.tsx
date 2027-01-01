/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import type * as GalleryBackendModule from '@features/gallery/data/backend';
import type { ImageActions } from '@workbench/image-actions';

import { ChakraProvider } from '@chakra-ui/react';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { PreviewHistory } from './PreviewHistory';

const backend = vi.hoisted(() => ({ resolve: vi.fn() }));

vi.mock('@features/gallery/data/backend', async (importOriginal) => ({
  ...(await importOriginal<typeof GalleryBackendModule>()),
  getGalleryItemByRef: backend.resolve,
}));

const i18n = createInstance();
void i18n.use(initReactI18next).init({
  initAsync: false,
  lng: 'en',
  resources: {
    en: {
      translation: {
        widgets: {
          preview: {
            history: {
              compare: 'Compare',
              gone: 'The original is no longer available.',
              loadFailed: 'Could not load the original.',
              open: 'Open',
              beforeAutoInpaint: 'Before auto inpaint',
            },
          },
          gallery: { missingFile: { labelled: '{{label}}, file not found' } },
        },
      },
    },
  },
});

const original = {
  boardId: 'none',
  category: 'general',
  createdAt: '2026-07-30T12:00:00Z',
  fullUrl: '/images/before.png',
  height: 768,
  isIntermediate: false,
  kind: 'image',
  name: 'before.png',
  sourceQueueItemId: 'queue',
  starred: false,
  thumbnailUrl: '/thumbnails/before.webp',
  width: 512,
};
const actions = { openImageInPreview: vi.fn(), selectForCompare: vi.fn() };

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const settle = (action: () => unknown = () => undefined): Promise<void> =>
  act(async () => {
    await action();
    await new Promise<void>((resolve) => {
      globalThis.setTimeout(resolve, 60);
    });
  });

const render = async () => {
  await settle(() =>
    root?.render(
      <QueryClientProvider client={new QueryClient()}>
        <ChakraProvider value={system}>
          <I18nextProvider i18n={i18n}>
            <PreviewHistory
              accountEpoch={1}
              actions={actions as unknown as ImageActions}
              metadata={{ auto_inpaint_original_image: { image_name: 'before.png' } }}
            />
          </I18nextProvider>
        </ChakraProvider>
      </QueryClientProvider>
    )
  );
  // The first act only commits; the read answers after it.
  await settle();
};

const press = async (name: string) => {
  const button = [...document.querySelectorAll('button')].find((element) => element.textContent === name);

  await settle(() => userEvent.click(button!));
};

beforeEach(() => {
  vi.clearAllMocks();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await settle(() => root?.unmount());
  host?.remove();
});

describe('PreviewHistory', () => {
  it('opens and compares a saved original', async () => {
    backend.resolve.mockResolvedValue(original);
    await render();

    await press('Compare');
    await press('Open');

    expect(actions.selectForCompare).toHaveBeenCalledWith(expect.objectContaining({ imageName: 'before.png' }));
    expect(actions.openImageInPreview).toHaveBeenCalledWith(expect.objectContaining({ imageName: 'before.png' }));
  });

  it('shows an intermediate original in a dialog instead of selecting it', async () => {
    backend.resolve.mockResolvedValue({ ...original, isIntermediate: true });
    await render();

    await press('Open');

    expect(document.querySelector('[role="dialog"] img')?.getAttribute('src')).toBe('/images/before.png');
    expect(actions.openImageInPreview).not.toHaveBeenCalled();
  });

  it('says when the original is gone', async () => {
    backend.resolve.mockRejectedValue(new ApiError('Not found', 404));
    await render();

    expect(host!.textContent).toContain('The original is no longer available.');
    expect(host!.querySelector('button')).toBeNull();
  });

  it('says the same, without a retry, when the original is not readable', async () => {
    backend.resolve.mockRejectedValue(new ApiError('Forbidden', 403));
    await render();

    expect(host!.textContent).toContain('The original is no longer available.');
    expect(host!.querySelector('button')).toBeNull();
  });

  it('shows the gallery placeholder for a missing file', async () => {
    accountLifecycle.activate('preview-history');
    const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(null, { status: 410 }));
    backend.resolve.mockResolvedValue({
      ...original,
      fullUrl: '/api/v1/images/i/before.png/full',
      thumbnailUrl: '/api/v1/images/i/before.png/thumbnail',
    });
    await render();

    // The shared probe asks a moment after the image fails.
    await vi.waitFor(
      async () => {
        await settle();
        expect(host!.querySelector('[role="img"]')?.getAttribute('aria-label')).toBe(
          'Before auto inpaint, file not found'
        );
      },
      { timeout: 10_000 }
    );
    expect(host!.querySelector('img')).toBeNull();
    fetch.mockRestore();
  });

  it('moves focus to the rebuilt details after Compare', async () => {
    backend.resolve.mockResolvedValue(original);
    // Entering a comparison replaces the stage, and the details panel with it.
    actions.selectForCompare.mockImplementationOnce(() => {
      const panel = document.querySelector('[data-preview-details]')!;
      const rebuilt = document.createElement('div');
      rebuilt.setAttribute('data-preview-details', '');
      rebuilt.innerHTML = '<button role="tab" aria-selected="true">Details</button>';
      panel.replaceWith(rebuilt);
    });
    await render();
    const region = document.createElement('div');
    region.setAttribute('data-focus-region', 'center');
    const panel = document.createElement('div');
    panel.setAttribute('data-preview-details', '');
    region.append(panel);
    document.body.append(region);
    panel.append(host!);

    const compare = [...host!.querySelectorAll('button')].find((element) => element.textContent === 'Compare')!;
    compare.focus();
    await settle(() => userEvent.keyboard('{Enter}'));
    await settle();

    expect(document.activeElement?.textContent).toBe('Details');
    region.remove();
  });

  it('offers a retry when the original cannot be read', async () => {
    backend.resolve.mockRejectedValueOnce(new ApiError('Broken', 500)).mockResolvedValue(original);
    await render();

    expect(host!.textContent).toContain('Could not load the original.');
    await settle(() => userEvent.click(host!.querySelector('button')!));
    await settle();

    expect(host!.textContent).toContain('Compare');
  });
});
