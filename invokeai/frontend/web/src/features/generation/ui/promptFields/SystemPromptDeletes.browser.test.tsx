/* oxlint-disable react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop */
import type { SystemPromptRecord } from '@features/generation/data/systemPrompts';

import { ChakraProvider } from '@chakra-ui/react';
import { DndContext } from '@dnd-kit/core';
import { deleteSystemPrompt } from '@features/generation/data/systemPrompts';
import { PositivePromptField } from '@features/generation/ui/promptFields/PositivePromptField';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

const PROMPTS: SystemPromptRecord[] = ['Terse', 'Vivid'].map((name) => ({
  content: name,
  id: name,
  isPublic: false,
  maxTokens: null,
  name,
  userId: 'user-1',
}));
const LLM = { base: 'any', key: 'llm', name: 'LLM', type: 'text_llm' };
const reportError = vi.hoisted(() => vi.fn());

vi.mock('@features/generation/ui/GenerationUiContext', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  GenerationModelSelect: () => null,
  useGenerationUi: () => ({
    account: { isAdmin: false, userId: 'user-1' },
    capabilities: { canManagePromptTemplates: false, canManageSharedSystemPrompts: false },
    models: { catalog: [LLM], ensureLoaded: vi.fn() },
    notifications: { reportError },
    promptHistory: { clear: vi.fn(), items: [] },
  }),
  useSelectedGalleryImage: () => null,
}));

vi.mock('@features/generation/data/systemPrompts', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  deleteSystemPrompt: vi.fn(),
  systemPromptsQueryOptions: () => ({
    queryFn: () => Promise.resolve(PROMPTS),
    queryKey: ['generation', 'systemPrompts', 'list'],
  }),
}));

vi.mock('@features/generation/ui/useWildcards', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useWildcards: () => ({ knownNames: new Set(), wildcards: [] }),
}));

vi.mock('react-i18next', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useTranslation: () => ({
    i18n: { resolvedLanguage: 'en' },
    t: (key: string, options?: { name?: string }) => (options?.name ? `${key}: ${options.name}` : key),
  }),
}));

let host: HTMLDivElement;
let root: Root;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const find = (label: string) => document.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`);
const click = async (label: string) => {
  const button = await vi.waitFor(() => {
    expect(find(label)).not.toBeNull();
    return find(label)!;
  });
  await act(() => button.click());
};
const openManageList = async () => {
  await click('widgets.generate.expandPrompt');
  await click('widgets.generate.systemPrompts.manage');
};
const closePopover = async () => {
  await act(() => userEvent.keyboard('{Escape}'));
  await vi.waitFor(() => expect(document.querySelector('[data-scope="popover"][data-part="content"]')).toBeNull());
};

const endUndoWindow = () => act(() => vi.advanceTimersByTimeAsync(60_000));

beforeEach(async () => {
  vi.mocked(deleteSystemPrompt).mockReset();
  reportError.mockClear();
  accountLifecycle.activate('system-prompt-deletes');
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root.render(
      <QueryClientProvider client={new QueryClient()}>
        <ChakraProvider value={system}>
          <DndContext>
            <PositivePromptField
              heightPx={96}
              loras={[]}
              projectId="project-1"
              selectedModel={undefined}
              showSyntaxHighlighting={false}
              value="she waves"
              onChange={vi.fn()}
              onResizeEnd={vi.fn()}
              onUsePrompt={vi.fn()}
            />
          </DndContext>
        </ChakraProvider>
      </QueryClientProvider>
    )
  );
  await openManageList();
  vi.useFakeTimers({ shouldAdvanceTime: true, toFake: ['setTimeout', 'clearTimeout', 'Date'] });
});

afterEach(async () => {
  vi.useRealTimers();
  await act(() => root.unmount());
  host.remove();
  accountLifecycle.invalidate();
});

it('keeps the Undo of a deleted system prompt through closing and reopening Expand Prompt', async () => {
  await click('common.delete: Terse');
  await closePopover();
  await openManageList();
  await click('common.list.undoDelete: Terse');

  expect(find('common.delete: Terse')).not.toBeNull();
  await endUndoWindow();
  expect(deleteSystemPrompt).not.toHaveBeenCalled();
});

it('reports a delete that fails after Expand Prompt has closed', async () => {
  vi.mocked(deleteSystemPrompt).mockRejectedValue(new Error('offline'));
  await click('common.delete: Terse');
  await closePopover();
  expect(deleteSystemPrompt).not.toHaveBeenCalled();

  await endUndoWindow();
  expect(deleteSystemPrompt).toHaveBeenCalledExactlyOnceWith('Terse');
  expect(reportError).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ area: 'delete-system-prompt' }));
});
