import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { GalleryMissingFileNotice } from './GalleryMissingFile';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const i18n = createInstance();
void i18n.use(initReactI18next).init({
  initAsync: false,
  lng: 'en',
  resources: {
    en: {
      translation: {
        widgets: {
          gallery: {
            missingFile: {
              maintenance: 'Open gallery maintenance',
              remove: 'Remove from gallery',
              title: 'File not found',
            },
          },
        },
      },
    },
  },
});

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const renderNotice = (props: { onOpenMaintenance: (() => void) | null; onRemove: (() => void) | null }) =>
  act(() =>
    root.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <GalleryMissingFileNotice name="gone.png" {...props} />
        </ChakraProvider>
      </I18nextProvider>
    )
  );
const button = (name: string) =>
  [...host.querySelectorAll('button')].find((candidate) => candidate.textContent === name);

describe('GalleryMissingFileNotice', () => {
  it('names the image and says its file was not found, without implying the image is gone for good', async () => {
    await renderNotice({ onOpenMaintenance: null, onRemove: null });

    expect(host.textContent).toContain('File not found');
    expect(host.textContent).toContain('gone.png');
    expect(host.querySelectorAll('button')).toHaveLength(0);
  });

  it('offers removal and, for an administrator, the maintenance link, each running its own action', async () => {
    const onRemove = vi.fn();
    const onOpenMaintenance = vi.fn();
    await renderNotice({ onOpenMaintenance, onRemove });

    await act(() => button('Remove from gallery')!.click());
    expect(onRemove).toHaveBeenCalledOnce();
    expect(onOpenMaintenance).not.toHaveBeenCalled();

    await act(() => button('Open gallery maintenance')!.click());
    expect(onOpenMaintenance).toHaveBeenCalledOnce();
  });

  it('leaves out the maintenance link for a caller who is not an administrator', async () => {
    await renderNotice({ onOpenMaintenance: null, onRemove: vi.fn() });

    expect(button('Remove from gallery')).toBeDefined();
    expect(button('Open gallery maintenance')).toBeUndefined();
  });
});
