import { ChakraProvider } from '@chakra-ui/react';
import { settleAnimations } from '@platform/browser/settleAnimations.testing';
import { AppToaster, configureConfirmationToasts, createActionToast, toaster } from '@platform/ui/toaster';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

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

const renderToaster = async () => {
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
};

const toastNamed = (title: string): HTMLElement | null =>
  [...document.querySelectorAll<HTMLElement>('[data-part="root"][data-scope="toast"]')].find(
    (toast) => toast.querySelector('[data-part="title"]')?.textContent === title
  ) ?? null;

/** A toast slides in from past the edge: a pointer put on it earlier is left outside once it settles. */
const settled = async (toast: HTMLElement) => {
  await expect.poll(() => toast.hasAttribute('data-mounted')).toBe(true);
  await settleAnimations(toast);
};

const isGone = (title: string) => toastNamed(title)?.getAttribute('data-state') !== 'open';

afterEach(async () => {
  configureConfirmationToasts(() => true);
  await act(() => toaster.remove());
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

describe('AppToaster', () => {
  it('shows only three collapsed toast layers and reveals all toasts on hover or focus', async () => {
    await renderToaster();

    const titles = Array.from({ length: 5 }, (_, index) => `Stack test ${index + 1}`);
    const ids: string[] = [];

    await act(() => {
      for (const title of titles) {
        ids.push(
          toaster.create({
            duration: Number.POSITIVE_INFINITY,
            title,
            type: 'success',
          })
        );
      }
    });

    const visibleTitles = () =>
      titles.filter((title) => {
        const toast = toastNamed(title);
        return toast?.dataset.state === 'open' && Number(getComputedStyle(toast).opacity) > 0;
      });

    await expect
      .poll(
        () => ({
          visible: visibleTitles(),
          hidden: titles.slice(0, 2).map((title) => {
            const toast = toastNamed(title);
            return {
              mounted: toast?.hasAttribute('data-mounted'),
              opacity: toast ? Number(getComputedStyle(toast).opacity) : null,
              pointerEvents: toast ? getComputedStyle(toast).pointerEvents : null,
            };
          }),
        }),
        { timeout: 3000 }
      )
      .toEqual({
        visible: titles.slice(-3),
        hidden: [
          { mounted: true, opacity: 0, pointerEvents: 'none' },
          { mounted: true, opacity: 0, pointerEvents: 'none' },
        ],
      });

    const front = toastNamed(titles[4]!)!;

    await settled(front);
    await act(() => userEvent.hover(front));
    await expect.poll(visibleTitles, { timeout: 3000 }).toEqual(titles);

    await act(() => userEvent.unhover(front));
    await expect.poll(visibleTitles, { timeout: 3000 }).toEqual(titles.slice(-3));

    await act(() => toaster.dismiss(ids[4]));
    await expect.poll(() => toastNamed(titles[4]!), { timeout: 3000 }).toBeNull();
    await expect.poll(visibleTitles, { timeout: 3000 }).toEqual(titles.slice(1, 4));

    await act(() => userEvent.keyboard('{Alt>}t{/Alt}'));
    await expect.poll(visibleTitles, { timeout: 3000 }).toEqual(titles.slice(0, 4));

    const oldest = toastNamed(titles[0]!)!;
    const close = oldest.querySelector<HTMLButtonElement>('[data-part="close-trigger"]')!;

    for (let i = 0; i < 8 && document.activeElement !== close; i++) {
      await act(() => userEvent.tab());
    }
    expect(document.activeElement).toBe(close);

    const newest = toastNamed(titles[3]!)!;
    await settled(newest);
    await act(() => userEvent.hover(newest));
    await act(() => userEvent.unhover(newest));

    await expect.poll(() => oldest.hasAttribute('data-stack')).toBe(true);
    expect(document.activeElement).toBe(close);
    await expect.poll(() => getComputedStyle(oldest).opacity).toBe('1');
    expect(getComputedStyle(oldest).overflowY).toBe('visible');
    expect(getComputedStyle(close.parentElement!).opacity).toBe('1');

    await act(() => userEvent.keyboard('{Enter}'));
    await expect.poll(() => isGone(titles[0]!)).toBe(true);
  });

  it('clips taller background toasts when overlapping and reveals their actions when expanded', async () => {
    await renderToaster();

    const onRetry = vi.fn();

    await act(() => {
      createActionToast({
        actions: [{ label: 'Retry', onClick: onRetry }],
        description:
          'The invocation could not be completed. Check the model configuration and available GPU memory before retrying the operation.',
        duration: Number.POSITIVE_INFINITY,
        title: 'Invocation failed',
        type: 'error',
      });
      toaster.create({
        duration: Number.POSITIVE_INFINITY,
        title: 'Saved',
        type: 'success',
      });
    });

    await expect.poll(() => toastNamed('Saved')?.hasAttribute('data-overlap')).toBe(true);
    await expect.poll(() => toastNamed('Invocation failed')?.hasAttribute('data-sibling')).toBe(true);

    const front = toastNamed('Saved')!;
    const back = toastNamed('Invocation failed')!;
    const retry = [...back.querySelectorAll<HTMLButtonElement>('button')].find(
      (button) => button.textContent === 'Retry'
    )!;

    await expect.poll(() => back.scrollHeight > back.clientHeight).toBe(true);
    expect(getComputedStyle(back).overflowY).toBe('hidden');
    expect([...back.children].every((child) => getComputedStyle(child).opacity === '0')).toBe(true);

    await settled(front);
    await act(() => userEvent.hover(front));

    await expect.poll(() => back.hasAttribute('data-stack')).toBe(true);
    expect(getComputedStyle(back).overflowY).toBe('visible');

    await settleAnimations(back);
    await act(() => userEvent.click(retry));

    expect(onRetry).toHaveBeenCalledOnce();
  });

  it('disables toast transitions when application reduced motion is enabled', async () => {
    const html = document.documentElement;
    const previous = html.getAttribute('data-reduce-motion');

    try {
      html.setAttribute('data-reduce-motion', 'true');
      await renderToaster();

      let id: string | undefined;
      await act(() => {
        id = toaster.create({
          duration: Number.POSITIVE_INFINITY,
          title: 'Reduced motion',
          type: 'success',
        });
      });

      await expect.poll(() => toastNamed('Reduced motion')?.hasAttribute('data-mounted')).toBe(true);
      const toast = toastNamed('Reduced motion')!;
      expect(getComputedStyle(toast).transitionProperty).toBe('none');

      await act(() => toaster.dismiss(id));
      await expect.poll(() => toast.getAttribute('data-state')).toBe('closed');
      expect(getComputedStyle(toast).transitionProperty).toBe('none');
    } finally {
      if (previous === null) {
        html.removeAttribute('data-reduce-motion');
      } else {
        html.setAttribute('data-reduce-motion', previous);
      }
    }
  });

  it('wraps unbroken model sources inside the toast', async () => {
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
    await act(() => {
      toaster.create({
        description:
          'stabilityai/stable-diffusion-xl-base-1.0::sd_xl_base_1.0_0.9vae_with_a_very_long_filename.safetensors',
        title: 'Model installed',
        type: 'success',
      });
    });
    await expect.poll(() => document.querySelector('[data-part="description"]')).not.toBeNull();
    const description = document.querySelector<HTMLElement>('[data-part="description"]')!;
    const toastRoot = description.closest<HTMLElement>('[data-part="root"]')!;

    expect(description.getBoundingClientRect().right).toBeLessThanOrEqual(toastRoot.getBoundingClientRect().right);
    expect(description.scrollWidth).toBeLessThanOrEqual(description.clientWidth);
  });

  it('offers its actions as matching buttons, each dismissing the toast before it acts', async () => {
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
    const calls: string[] = [];
    const dismiss = vi.spyOn(toaster, 'dismiss').mockImplementation((toastId) => {
      calls.push(`dismiss:${String(toastId)}`);
    });
    let id: string | null = null;
    await act(() => {
      id = createActionToast({
        actions: [
          { label: 'Retry', onClick: vi.fn() },
          { label: 'Show in Gallery', onClick: () => calls.push('show') },
        ],
        title: 'Saved to Gallery, but not to its board',
        type: 'warning',
      });
    });
    await expect.poll(() => document.querySelectorAll('[data-part="root"][data-scope="toast"] button').length).toBe(3);
    const buttons = [...document.querySelectorAll<HTMLButtonElement>('[data-part="root"][data-scope="toast"] button')];
    const retry = buttons.find((button) => button.textContent === 'Retry')!;
    const show = buttons.find((button) => button.textContent === 'Show in Gallery')!;

    expect(getComputedStyle(show).fontSize).toBe(getComputedStyle(retry).fontSize);
    expect(show.getBoundingClientRect().height).toBe(retry.getBoundingClientRect().height);

    await act(() => show.click());

    expect(calls).toEqual([`dismiss:${id}`, 'show']);
    dismiss.mockRestore();
  });

  it('keeps a toast without a timeout until its close button, while a timed one closes', async () => {
    await renderToaster();
    await act(() => {
      toaster.create({ duration: 200, title: 'Saved', type: 'success' });
      createActionToast({
        actions: [{ label: 'Retry', onClick: vi.fn() }],
        duration: Number.POSITIVE_INFINITY,
        title: 'Invocation failed',
        type: 'error',
      });
    });
    await expect.poll(() => toastNamed('Invocation failed')).not.toBeNull();

    await expect.poll(() => isGone('Saved'), { timeout: 3000 }).toBe(true);
    expect(toastNamed('Invocation failed')?.getAttribute('data-state')).toBe('open');

    const close = toastNamed('Invocation failed')!.querySelector<HTMLButtonElement>('[data-part="close-trigger"]')!;
    expect(close.getAttribute('aria-label')).toBe('Close this notice');
    await act(() => userEvent.click(close));
    await expect.poll(() => isGone('Invocation failed')).toBe(true);
  });

  it("anchors the close button's tooltip to the button", async () => {
    await renderToaster();
    await act(() => {
      toaster.create({ duration: Number.POSITIVE_INFINITY, title: 'Saved', type: 'success' });
    });
    await settled(toastNamed('Saved')!);
    const close = toastNamed('Saved')!.querySelector<HTMLButtonElement>('[data-part="close-trigger"]')!;

    await act(() => userEvent.hover(close));

    const gap = () => {
      const tip = document.querySelector('[data-scope="tooltip"][data-part="content"]')?.getBoundingClientRect();
      const button = close.getBoundingClientRect();
      return tip ? Math.max(button.top - tip.bottom, tip.top - button.bottom) : Number.POSITIVE_INFINITY;
    };
    await expect.poll(gap, { timeout: 3000 }).toBeLessThan(24);
  });

  it('dismisses an action toast when the scope its buttons act for ends', async () => {
    await renderToaster();
    const scope = new AbortController();
    await act(() => {
      createActionToast({
        actions: [{ label: 'Show in Gallery', onClick: vi.fn() }],
        duration: Number.POSITIVE_INFINITY,
        signal: scope.signal,
        title: 'Saved to Gallery',
        type: 'success',
      });
    });
    await expect.poll(() => toastNamed('Saved to Gallery')?.getAttribute('data-state')).toBe('open');

    await act(() => scope.abort());

    await expect.poll(() => isGone('Saved to Gallery')).toBe(true);

    // A scope that has already ended gets no toast at all.
    expect(
      createActionToast({ actions: [], signal: scope.signal, title: 'Saved too late', type: 'success' })
    ).toBeNull();
    expect(toaster.getVisibleToasts().some((toast) => toast.title === 'Saved too late')).toBe(false);
  });

  it('lets the keyboard reach and press a toast action from the toaster hotkey', async () => {
    await renderToaster();
    const onUndo = vi.fn();
    const editor = document.createElement('input');
    document.body.append(editor);
    editor.focus();
    await act(() => {
      createActionToast({
        actions: [{ label: 'Undo', onClick: onUndo }],
        duration: Number.POSITIVE_INFINITY,
        title: 'Moved 3 images',
        type: 'success',
      });
    });
    await expect.poll(() => toastNamed('Moved 3 images')?.getAttribute('data-state')).toBe('open');

    await userEvent.keyboard('{Alt>}t{/Alt}');
    await expect.poll(() => document.activeElement?.closest('[data-scope="toast"]')).not.toBeNull();
    // The hotkey focuses the region; Tab reaches the toast itself, then its first button.
    await userEvent.tab();
    await userEvent.tab();
    await expect.poll(() => document.activeElement?.textContent).toBe('Undo');
    await userEvent.keyboard('{Enter}');

    expect(onUndo).toHaveBeenCalledOnce();
    editor.remove();
  });

  it('closes a loading toast that settles as a muted confirmation', async () => {
    await renderToaster();
    configureConfirmationToasts(() => false);
    let id = '';
    await act(() => {
      id = toaster.create({ duration: Number.POSITIVE_INFINITY, title: 'Importing', type: 'loading' });
    });
    await expect.poll(() => toastNamed('Importing')?.getAttribute('data-state')).toBe('open');

    await act(() => toaster.update(id, { duration: undefined, title: 'Imported', type: 'success' }));

    await expect.poll(() => isGone('Importing')).toBe(true);
    expect(toastNamed('Imported')).toBeNull();
  });
});
