import { ChakraProvider } from '@chakra-ui/react';
import { AppToaster, toaster } from '@platform/ui/toaster';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it } from 'vitest';

import { startProjectFileReport } from './projectFileToasts';

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

await createInstance()
  .use(initReactI18next)
  .init({
    initAsync: false,
    lng: 'en',
    resources: { en: { translation: { common: { dismissNotification: 'Close this notice' } } } },
  });

const toastNamed = (title: string): HTMLElement | null =>
  [...document.querySelectorAll<HTMLElement>('[data-part="root"][data-scope="toast"]')].find(
    (toast) => toast.querySelector('[data-part="title"]')?.textContent === title
  ) ?? null;

afterEach(async () => {
  await act(() => toaster.remove());
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

describe('project file notifications', () => {
  it('brings the completed transfer to the front of the collapsed toast stack', async () => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);

    await act(() => {
      root?.render(
        <ChakraProvider value={system}>
          <AppToaster />
        </ChakraProvider>
      );
    });

    let report!: ReturnType<typeof startProjectFileReport>;
    await act(() => {
      report = startProjectFileReport((key) => key, 'Exporting project');
    });

    await act(() => {
      for (const title of ['Image saved', 'Board created', 'Workflow saved']) {
        toaster.create({
          duration: Number.POSITIVE_INFINITY,
          title,
          type: 'success',
        });
      }
    });

    await expect
      .poll(
        () => {
          const loading = toastNamed('Exporting project');

          return loading !== null && Number(getComputedStyle(loading).opacity) === 0;
        },
        { timeout: 3000 }
      )
      .toBe(true);

    await act(() => {
      report.succeed('Project exported', {
        boardIssues: [],
        boardItemIssues: [],
        documentReferenceIssues: [],
      });
    });

    await expect
      .poll(
        () => {
          const result = toastNamed('Project exported');

          return {
            open: result?.dataset.state === 'open',
            overlapping: result?.hasAttribute('data-overlap'),
            background: result?.hasAttribute('data-sibling'),
            visible: result ? Number(getComputedStyle(result).opacity) > 0 : false,
            previousFront: toastNamed('Workflow saved')?.hasAttribute('data-sibling'),
            loadingGone: toastNamed('Exporting project')?.dataset.state !== 'open',
          };
        },
        { timeout: 3000 }
      )
      .toEqual({
        open: true,
        overlapping: true,
        background: false,
        visible: true,
        previousFront: true,
        loadingGone: true,
      });
  });
});
