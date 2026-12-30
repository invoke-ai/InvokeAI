import type { SequenceRenderPort } from '@features/sequence/core/render';

/* oxlint-disable react-perf/jsx-no-new-object-as-prop */
import { ChakraProvider } from '@chakra-ui/react';
import { DndContext } from '@dnd-kit/core';
import { FORMAT_24, makeClip, makeDocument, SECOND } from '@features/sequence/core/sequence.testing';
import { createTimelineStore, type TimelineStore } from '@features/sequence/core/timelineStore';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import i18next from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { stubGenerationPort } from './generation.testing';
import { SequenceGenerationProvider, SequenceRenderProvider } from './SequenceProjectContext';
import { TimelineStoreProvider } from './TimelineContext';
import { TimelineEditor } from './TimelineWidgetView';

const i18n = i18next.createInstance();
await i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  interpolation: { escapeValue: false },
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const runtime = { commands: { register: () => () => {} }, hotkeys: { register: () => () => {} } };
let host: HTMLDivElement | null = null;
let root: Root | null = null;

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
});

const buttonNamed = (name: string) =>
  [...document.querySelectorAll<HTMLButtonElement>('button')].find((button) => button.textContent?.trim() === name);

const openDialog = async (store: TimelineStore, port: SequenceRenderPort) => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root!.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <QueryClientProvider client={new QueryClient()}>
            <DndContext>
              <SequenceRenderProvider value={port}>
                <SequenceGenerationProvider value={stubGenerationPort()}>
                  <TimelineStoreProvider value={store}>
                    <div style={{ display: 'flex', height: 360, width: 1200 }}>
                      <TimelineEditor runtime={runtime} />
                    </div>
                  </TimelineStoreProvider>
                </SequenceGenerationProvider>
              </SequenceRenderProvider>
            </DndContext>
          </QueryClientProvider>
        </ChakraProvider>
      </I18nextProvider>
    )
  );
  await act(() => buttonNamed('Render sequence')!.click());
  return vi.waitFor(() => document.querySelector<HTMLElement>('[role="dialog"]')!);
};

describe('render dialog', () => {
  it('names an uncached board generically and refuses a render the backend would, saying why', async () => {
    const tooLong = makeDocument({
      clips: [
        makeClip('c1', { source: { in: 0, out: (4 * 3600 + 1) * SECOND, stream: 'video', videoName: 'c1.mp4' } }),
      ],
      format: FORMAT_24,
    });
    const port: SequenceRenderPort = {
      renderBoard: () => ({ id: '6f1c2d3e-board', name: null }),
      submitRender: vi.fn(),
    };
    const dialog = await openDialog(createTimelineStore(tooLong), port);

    expect(dialog.textContent).toContain("The gallery's current board");
    expect(dialog.textContent).not.toContain('6f1c2d3e-board');
    const render = [...dialog.querySelectorAll('button')].find((button) => button.textContent?.startsWith('Render'))!;
    expect(render.getAttribute('aria-disabled')).toBe('true');
    expect(render.textContent).toContain('A render can be at most 4 hours long');
    await act(() => render.click());
    expect(port.submitRender).not.toHaveBeenCalled();
  });

  it('queues again from a dialog reopened before its exit animation ends', async () => {
    const port: SequenceRenderPort = { renderBoard: () => ({ id: null, name: null }), submitRender: vi.fn() };
    await openDialog(createTimelineStore(makeDocument({ clips: [makeClip('c1')], format: FORMAT_24 })), port);
    await act(() => buttonNamed('Render')!.click());
    await act(() => buttonNamed('Render sequence')!.click());
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).not.toBeNull());

    await act(() => buttonNamed('Render')!.click());
    expect(port.submitRender).toHaveBeenCalledTimes(2);
  });

  it('summarizes the render, warns about a hidden track and queues the sequence as it is', async () => {
    const store = createTimelineStore(
      makeDocument({
        clips: [makeClip('c1'), makeClip('c2', { start: 2 * SECOND, trackId: 'v2' })],
        format: FORMAT_24,
        tracks: [
          { id: 'v1', kind: 'video', locked: false, name: 'V1', off: false, solo: false },
          { id: 'v2', kind: 'video', locked: false, name: 'Overlay', off: true, solo: false },
          { id: 'a1', kind: 'audio', locked: false, name: 'A1', off: false, solo: false },
        ],
      })
    );
    const port: SequenceRenderPort = {
      renderBoard: () => ({ id: 'board-1', name: 'Renders' }),
      submitRender: vi.fn(),
    };
    const dialog = await openDialog(store, port);

    // Preview by default: half of 1280×720, 4 s at 24 fps, to the board Auto resolves to.
    expect(dialog.textContent).toContain('640×360');
    expect(dialog.textContent).toContain('24 fps');
    expect(dialog.textContent).toContain('4.0 s');
    expect(dialog.textContent).toContain('Renders');
    expect(dialog.textContent).toContain('Hidden tracks are left out: Overlay');

    const queued = store.getSnapshot().document;
    // A fast double click queues once.
    await act(() => {
      buttonNamed('Render')!.click();
      buttonNamed('Render')!.click();
    });

    expect(port.submitRender).toHaveBeenCalledOnce();
    const submitted = vi.mocked(port.submitRender).mock.calls[0]![0];
    // The port resolves the board at submit; the graph carries the one it passes.
    expect({ ...submitted, graph: submitted.buildGraph('board-1') }).toEqual({
      buildGraph: expect.any(Function),
      graph: {
        edges: [],
        id: 'sequence-render-graph',
        nodes: {
          sequence_render: {
            board: { board_id: 'board-1' },
            id: 'sequence_render',
            is_intermediate: false,
            mode: 'preview',
            range_end: null,
            range_start: null,
            sequence: JSON.stringify(queued),
            type: 'sequence_render',
            use_cache: false,
          },
        },
      },
      height: 360,
      label: 'Sequence render',
      width: 640,
    });
    await vi.waitFor(() => expect(document.querySelector('[role="dialog"]')).toBeNull());
  });
});
