import type { GalleryUiAdapter } from '@features/gallery/react';
import type { PromptTemplateRecord } from '@features/generation/data/promptTemplates';
import type { PromptTemplateCatalog } from '@features/generation/ui/usePromptTemplates';

import { ChakraProvider } from '@chakra-ui/react';
import { DndContext } from '@dnd-kit/core';
import { GalleryUiProvider } from '@features/gallery/react';
import { exportPromptTemplates } from '@features/generation/data/promptTemplates';
import { PromptTemplateEditor } from '@features/generation/ui/promptFields/PromptTemplateEditor';
import { PromptTemplatesPanel } from '@features/generation/ui/promptFields/PromptTemplatesPanel';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import i18next from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

const dependencies = vi.hoisted(() => ({
  apiFetch: vi.fn(),
  canManagePromptTemplates: false,
  downloadBlob: vi.fn(),
}));

vi.mock('@features/generation/ui/GenerationUiContext', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useGenerationUi: () => ({
    capabilities: { canManagePromptTemplates: dependencies.canManagePromptTemplates },
    notifications: { error: vi.fn(), info: vi.fn(), reportError: vi.fn() },
  }),
}));

vi.mock('@platform/browser/downloadBlob', () => ({ downloadBlob: dependencies.downloadBlob }));

vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  apiFetch: dependencies.apiFetch,
}));

const translation = {
  common: {
    cancel: 'Cancel',
    delete: 'Delete',
    retry: 'Retry',
    edit: 'Edit',
    negative: 'Negative',
    prompt: 'Prompt',
    save: 'Save',
  },
  widgets: {
    generate: {
      promptTemplates: {
        title: 'Prompt templates',
        newTemplate: 'New template',
        editTemplate: 'Edit template',
        search: 'Search templates',
        yourTemplates: 'Your templates',
        sharedTemplates: 'Shared templates',
        defaultTemplates: 'Built-in templates',
        noTemplatesYet: 'No templates yet. Create one to reuse a prompt with {prompt} where your own text goes.',
        noMatches: 'No matching templates',
        applied: 'Template: {{name}}',
        appliedMissing: 'Template: {{name}} (deleted)',
        appliedMissingHelp: '“{{name}}” was deleted. It still shapes your prompt until you stop using it.',
        stopUsing: 'Stop using',
        clear: 'Clear',
        name: 'Name',
        namePlaceholder: 'Cinematic',
        nameHelp: 'Templates you create are saved to your account.',
        nameTooLong: 'Name must be at most 128 characters',
        positivePrompt: 'Template prompt',
        positivePromptPlaceholder: '{prompt}. cinematic still, 35mm, shallow depth of field',
        negativePrompt: 'Template negative prompt',
        negativePromptPlaceholder: '{prompt}, blurry, lowres',
        resizePositivePrompt: 'Resize template prompt',
        resizeNegativePrompt: 'Resize template negative prompt',
        insertPlaceholderHelp:
          'Insert {prompt}, which your own prompt replaces. Without it the template is added to the end.',
        placeholderAlreadyUsed: 'Only the first {prompt} is replaced',
        image: 'Preview image',
        addImage: 'Add an image',
        replaceImage: 'Replace image',
        removeImage: 'Remove image',
        import: 'Import',
        importHelp: 'Import templates from a CSV or JSON file with name, prompt and negative_prompt.',
        export: 'Export',
        exportHelp: 'Download every user template as a CSV file.',
        couldNotSave: 'Could not save this template',
        couldNotDelete: 'Could not delete this template',
        couldNotImport: 'Could not import templates',
        couldNotExport: 'Could not export templates',
        deleteTitle: 'Delete template',
        deleteBody: 'Delete “{{name}}”? This cannot be undone.',
        viewMerged: 'Show the merged prompt',
        editAuthored: 'Back to editing your prompt',
        loading: 'Loading templates…',
        couldNotLoad: 'Templates could not be loaded.',
        couldNotRefresh: 'Templates could not be refreshed. The list may be out of date.',
      },
    },
  },
};

const i18n = i18next.createInstance();

await i18n.use(initReactI18next).init({ fallbackLng: 'en', lng: 'en', resources: { en: { translation } } });

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const userTemplate: PromptTemplateRecord = {
  hasImage: false,
  id: 'user-1',
  isDefault: false,
  isPublic: false,
  name: 'Cinematic',
  negativePrompt: '',
  positivePrompt: '{prompt}, cinematic still',
  userId: 'user-1',
};

const sharedTemplate: PromptTemplateRecord = {
  hasImage: false,
  id: 'shared-1',
  isDefault: false,
  isPublic: true,
  name: 'Community',
  negativePrompt: '',
  positivePrompt: '{prompt}, shared',
  userId: 'user-2',
};

const defaultTemplate: PromptTemplateRecord = {
  hasImage: false,
  id: 'default-1',
  isDefault: true,
  isPublic: false,
  name: 'Photography',
  negativePrompt: 'low contrast',
  positivePrompt: '{prompt}. photography, bokeh',
  userId: 'system',
};
const createCatalog = (overrides: Partial<PromptTemplateCatalog> = {}): PromptTemplateCatalog => ({
  create: vi.fn(),
  defaultTemplates: [defaultTemplate],
  errorDetail: null,
  exportCsv: vi.fn(),
  importFile: vi.fn(),
  isError: false,
  isLoaded: true,
  isLoading: false,
  isRetrying: false,
  personalTemplates: [userTemplate],
  remove: vi.fn(),
  retry: vi.fn(),
  sharedTemplates: [sharedTemplate],
  templates: [userTemplate, sharedTemplate, defaultTemplate],
  update: vi.fn(),
  ...overrides,
});

const galleryAdapter = {
  gallery: { selectBoard: vi.fn(), selectItem: vi.fn(), setView: vi.fn() },
  galleryValues: { galleryView: 'images', selectedBoardId: 'none' },
  notifications: { add: vi.fn(), reportError: vi.fn() },
  projectName: 'Project',
  widgets: { openGallery: () => true, patchGalleryValues: vi.fn() },
} as unknown as GalleryUiAdapter;

const render = async (element: React.ReactNode) => {
  host = document.createElement('div');
  host.style.width = '400px';
  document.body.append(host);
  root = createRoot(host);
  const queryClient = new QueryClient();

  const contents = (
    <I18nextProvider i18n={i18n}>
      <QueryClientProvider client={queryClient}>
        <ChakraProvider value={system}>
          <GalleryUiProvider adapter={galleryAdapter}>
            <DndContext>{element}</DndContext>
          </GalleryUiProvider>
        </ChakraProvider>
      </QueryClientProvider>
    </I18nextProvider>
  );

  await act(() => {
    root?.render(contents);
  });
};

const buttonWithText = (text: string): HTMLButtonElement =>
  [...host!.querySelectorAll('button')].find((button) => button.textContent?.includes(text))!;

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
  vi.restoreAllMocks();
  dependencies.apiFetch.mockReset();
  dependencies.canManagePromptTemplates = false;
  dependencies.downloadBlob.mockReset();
  accountLifecycle.invalidate();
  document.documentElement.className = '';
  delete document.documentElement.dataset.theme;
});

describe('the prompt templates panel', () => {
  it('applies the template that was clicked', async () => {
    const onApply = vi.fn();

    await render(
      <PromptTemplatesPanel
        activeTemplate={null}
        isActiveTemplateMissing={false}
        catalog={createCatalog()}
        onApply={onApply}
        onCreate={vi.fn()}
        onDetach={vi.fn()}
        onEdit={vi.fn()}
        onMerge={vi.fn()}
      />
    );

    await act(async () => {
      await userEvent.click(buttonWithText('Cinematic'));
    });

    expect(onApply).toHaveBeenCalledWith({
      id: userTemplate.id,
      name: userTemplate.name,
      negativePrompt: userTemplate.negativePrompt,
      positivePrompt: userTemplate.positivePrompt,
    });
  });

  it('says a failed read failed, with a retry, instead of showing an empty catalog', async () => {
    const catalog = createCatalog({
      defaultTemplates: [],
      isError: true,
      personalTemplates: [],
      sharedTemplates: [],
      templates: [],
    });

    await render(
      <PromptTemplatesPanel
        activeTemplate={null}
        catalog={catalog}
        isActiveTemplateMissing={false}
        onApply={vi.fn()}
        onCreate={vi.fn()}
        onDetach={vi.fn()}
        onEdit={vi.fn()}
        onMerge={vi.fn()}
      />
    );

    expect(host!.textContent).toContain('Templates could not be loaded.');
    expect(host!.textContent).not.toContain('No templates yet');

    await act(async () => {
      await userEvent.click(buttonWithText('Retry'));
    });

    expect(catalog.retry).toHaveBeenCalledOnce();
  });

  it('keeps the templates it has when a refresh fails, and says the list may be stale', async () => {
    await render(
      <PromptTemplatesPanel
        activeTemplate={null}
        catalog={createCatalog({ isError: true })}
        isActiveTemplateMissing={false}
        onApply={vi.fn()}
        onCreate={vi.fn()}
        onDetach={vi.fn()}
        onEdit={vi.fn()}
        onMerge={vi.fn()}
      />
    );

    expect(host!.textContent).toContain('Templates could not be refreshed.');
    expect(buttonWithText('Cinematic')).toBeTruthy();
  });

  it('keeps management controls outside the inactive template row button', async () => {
    await render(
      <PromptTemplatesPanel
        activeTemplate={null}
        catalog={createCatalog()}
        isActiveTemplateMissing={false}
        onApply={vi.fn()}
        onCreate={vi.fn()}
        onDetach={vi.fn()}
        onEdit={vi.fn()}
        onMerge={vi.fn()}
      />
    );

    const row = buttonWithText('Cinematic');
    const edit = host!.querySelector<HTMLButtonElement>('button[aria-label="Edit: Cinematic"]')!;
    const remove = host!.querySelector<HTMLButtonElement>('button[aria-label="Delete: Cinematic"]')!;

    expect(row.getAttribute('aria-current')).toBeNull();
    expect(row.contains(edit)).toBe(false);
    expect(row.contains(remove)).toBe(false);
  });

  it('ends long template names inside the row, before its actions', async () => {
    const longTemplate: PromptTemplateRecord = {
      ...userTemplate,
      name: 'A very long template name that keeps going well past the width of the popover',
    };

    await render(
      <PromptTemplatesPanel
        activeTemplate={null}
        catalog={createCatalog({ personalTemplates: [longTemplate], templates: [longTemplate] })}
        isActiveTemplateMissing={false}
        onApply={vi.fn()}
        onCreate={vi.fn()}
        onDetach={vi.fn()}
        onEdit={vi.fn()}
        onMerge={vi.fn()}
      />
    );

    const row = buttonWithText(longTemplate.name);
    const edit = host!.querySelector<HTMLButtonElement>(`button[aria-label="Edit: ${longTemplate.name}"]`)!;
    const titleSpans = [...row.querySelectorAll('span')].filter((span) => span.textContent === longTemplate.name);
    const title = titleSpans[0]!;
    const clipped = titleSpans.some((span) => span.scrollWidth > span.clientWidth);

    expect(clipped).toBe(true);
    expect(edit.getBoundingClientRect().left).toBeGreaterThanOrEqual(title.getBoundingClientRect().right);
  });

  it('detaches rather than clears when the applied template is deleted, once the delete commits', async () => {
    const onApply = vi.fn();
    const onDetach = vi.fn();
    const remove = vi.fn(() => Promise.resolve());

    await render(
      <PromptTemplatesPanel
        activeTemplate={userTemplate}
        isActiveTemplateMissing={false}
        catalog={createCatalog({ remove })}
        onApply={onApply}
        onCreate={vi.fn()}
        onDetach={onDetach}
        onEdit={vi.fn()}
        onMerge={vi.fn()}
      />
    );

    await act(async () => {
      await userEvent.click(host!.querySelector<HTMLButtonElement>('button[aria-label="Delete: Cinematic"]')!);
    });

    expect(document.querySelector('[role="alertdialog"]')).toBeNull();
    expect(remove).not.toHaveBeenCalled();

    await act(() => root?.unmount());
    root = null;

    await vi.waitFor(() => expect(onDetach).toHaveBeenCalledOnce());
    expect(remove).toHaveBeenCalledExactlyOnceWith(userTemplate);
    expect(onApply).not.toHaveBeenCalled();
  });

  it('leaves a template applied after deleting the previous one attached when that delete commits', async () => {
    const onDetach = vi.fn();
    const remove = vi.fn(() => Promise.resolve());

    await render(
      <PromptTemplatesPanel
        activeTemplate={userTemplate}
        isActiveTemplateMissing={false}
        catalog={createCatalog({ remove })}
        onApply={vi.fn()}
        onCreate={vi.fn()}
        onDetach={onDetach}
        onEdit={vi.fn()}
        onMerge={vi.fn()}
      />
    );

    await act(async () => {
      await userEvent.click(host!.querySelector<HTMLButtonElement>('button[aria-label="Delete: Cinematic"]')!);
    });
    // Applying another template closes the popover in the same render that unmounts the panel.
    await act(async () => {
      await userEvent.click(buttonWithText(sharedTemplate.name));
    });
    await act(() => root?.unmount());
    root = null;

    await vi.waitFor(() => expect(remove).toHaveBeenCalledOnce());
    expect(onDetach).not.toHaveBeenCalled();
  });

  it('finds fuzzy template names', async () => {
    await render(
      <PromptTemplatesPanel
        activeTemplate={null}
        isActiveTemplateMissing={false}
        catalog={createCatalog()}
        onApply={vi.fn()}
        onCreate={vi.fn()}
        onDetach={vi.fn()}
        onEdit={vi.fn()}
        onMerge={vi.fn()}
      />
    );

    await act(async () => {
      await userEvent.fill(host!.querySelector('input')!, 'cnmt');
    });

    expect(host!.textContent).toContain('Cinematic');
    expect(host!.textContent).not.toContain('Photography');
  });
});

describe('the prompt template editor', () => {
  it('saves a new template as the user’s own', async () => {
    const catalog = createCatalog();

    await render(
      <PromptTemplateEditor
        catalog={catalog}
        showSyntaxHighlighting
        template={null}
        onCancel={vi.fn()}
        onSaved={vi.fn()}
      />
    );

    await act(async () => {
      await userEvent.fill(host!.querySelector('input')!, 'Watercolour');
    });
    await act(async () => {
      await userEvent.fill(host!.querySelectorAll('textarea')[0]!, '{prompt}, watercolour');
    });
    await act(async () => {
      await userEvent.click(buttonWithText('Save'));
    });

    expect(catalog.create).toHaveBeenCalledWith({
      image: null,
      name: 'Watercolour',
      negativePrompt: '',
      positivePrompt: '{prompt}, watercolour',
    });
  });
});

it('does not download a prompt-template export whose body finishes after account rotation', async () => {
  let resolveBody!: (blob: Blob) => void;
  const body = new Promise<Blob>((resolve) => {
    resolveBody = resolve;
  });
  const owner = accountLifecycle.activate('prompt-export-a', ':user:prompt-export-a');

  dependencies.canManagePromptTemplates = true;
  dependencies.apiFetch.mockResolvedValue({ blob: () => body });

  await render(
    <PromptTemplatesPanel
      activeTemplate={null}
      catalog={createCatalog({ exportCsv: exportPromptTemplates })}
      isActiveTemplateMissing={false}
      onApply={vi.fn()}
      onCreate={vi.fn()}
      onDetach={vi.fn()}
      onEdit={vi.fn()}
      onMerge={vi.fn()}
    />
  );

  await act(async () => {
    await userEvent.click(buttonWithText('Export'));
    await vi.waitFor(() => expect(dependencies.apiFetch).toHaveBeenCalledOnce());
  });

  expect(dependencies.apiFetch).toHaveBeenCalledWith('/api/v1/style_presets/export', { signal: owner.signal });

  await act(async () => {
    accountLifecycle.activate('prompt-export-b', ':user:prompt-export-b');
    resolveBody(new Blob(['name,prompt']));
    await body;
  });

  expect(dependencies.downloadBlob).not.toHaveBeenCalled();
});
