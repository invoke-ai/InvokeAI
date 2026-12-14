import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';

import type { QueueListLoadState } from './queueListStore';

vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

import { QueueLoadMore } from './QueueLoadMore';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;
let onLoadMore: ReturnType<typeof vi.fn<(auto: boolean) => void>>;

/** The end of a list below a 400px list in a 100px scroller, as the widget's scroller holds it. */
const render = (loadState: QueueListLoadState) =>
  act(() =>
    root.render(
      <ChakraProvider value={system}>
        <div data-testid="scroller" style={{ height: 100, overflowY: 'auto' }}>
          <div style={{ height: 400 }} />
          <QueueLoadMore loadState={loadState} onLoadMore={onLoadMore} />
        </div>
      </ChakraProvider>
    )
  );

const scrollTo = (top: number) =>
  act(async () => {
    host.querySelector<HTMLElement>('[data-testid="scroller"]')!.scrollTop = top;
    // Intersection reports arrive on the next frames.
    await new Promise((resolve) => {
      setTimeout(resolve, 100);
    });
  });

const button = () => host.querySelector('button')!;

beforeEach(() => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  onLoadMore = vi.fn<(auto: boolean) => void>();
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

it('loads one page as the end scrolls into view, and no more while it stays in view', async () => {
  await render('idle');
  await scrollTo(0);
  expect(onLoadMore).not.toHaveBeenCalled();

  await scrollTo(1_000);
  expect(onLoadMore.mock.calls).toEqual([[true]]);

  // The page lands while the end is still in view: the button, not the scroll position, asks for the next.
  await render('loading');
  await render('idle');
  await scrollTo(1_000);
  expect(onLoadMore).toHaveBeenCalledOnce();
});

it('keeps focus on one button through a load, its failure and the retry, ignoring presses while loading', async () => {
  await render('idle');
  // Wait out the observer's first report so a scroll into view would count, then focus without scrolling:
  // this test is about the button, and a focus scroll would otherwise start an automatic load.
  await scrollTo(0);
  const target = button();
  target.focus({ preventScroll: true });
  await act(() => target.click());
  expect(onLoadMore.mock.calls).toEqual([[false]]);

  await render('loading');
  expect(target.getAttribute('aria-disabled')).toBe('true');
  await act(() => target.click());
  expect(onLoadMore).toHaveBeenCalledOnce();

  await render('error');
  expect(button()).toBe(target);
  expect(document.activeElement).toBe(target);
  expect(target.textContent).toBe('common.retry');
  expect(host.querySelector('[role="status"]')?.textContent).toBe('widgets.queue.loadMoreFailed');

  await act(() => target.click());
  expect(onLoadMore.mock.calls).toEqual([[false], [false]]);
  await render('loading');
  expect(document.activeElement).toBe(target);
  expect(host.querySelector('[role="status"]')?.textContent).toBe('');
});
