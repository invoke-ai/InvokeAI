import type { ModelConfig } from '@features/models';
import type { Project } from '@workbench/projectContracts';
import type { WorkbenchInternalStore } from '@workbench/workbenchStore';

import { ChakraProvider } from '@chakra-ui/react';
import { GenerationUiProvider, type GenerationUiAdapter } from '@features/generation/ui/GenerationUiContext';
import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import {
  getDefaultVideoSettings,
  type VideoRegionBinding,
  VideoRegionBindingContext,
  type VideoRegionView,
  type VideoWidgetValues,
} from '@features/video';
import { VideoHeaderActions } from '@features/video/ui/VideoHeaderActions';
import { VideoWidgetView } from '@features/video/ui/VideoWidgetView';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { getProjectWidgetValues, getResolvedProjectWidgetValues } from '@workbench/widgetState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import i18next from 'i18next';
import { act, useSyncExternalStore } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { VideoUiAdapterProvider } from './VideoUiAdapter';

/** Switching to a model that cannot keep the panel's setup asks first; the real store holds what each step wrote. */

const model = (key: string, base: string, type: string, name: string, extra: Partial<ModelConfig> = {}) =>
  ({
    base,
    file_size: 1,
    format: 'diffusers',
    hash: key,
    key,
    name,
    path: key,
    source: key,
    source_type: 'path',
    type,
    ...extra,
  }) as ModelConfig;

const ltxDev = model('ltx-dev', 'ltx-2', 'main', 'LTX-2 Dev', { format: 'checkpoint', variant: 'ltx2_dev' });
const ltxDistilled = model('ltx-distilled', 'ltx-2', 'main', 'LTX-2 Distilled', {
  format: 'checkpoint',
  variant: 'ltx2_distilled',
});
const wanT2v = model('wan-t2v', 'wan', 'main', 'Wan 2.2 T2V', { format: 'gguf_quantized', variant: 't2v_a14b' });
const inkWash = model('ink-wash', 'ltx-2', 'lora', 'Ink Wash');
const filmGrain = model('film-grain', 'ltx-2', 'lora', 'Film Grain');
const catalog = [
  ltxDev,
  ltxDistilled,
  wanT2v,
  model('ltx-components', 'ltx-2', 'main', 'LTX-2 Components', { components_only: true, variant: 'ltx2_dev' }),
  model('gemma', 'ltx-2', 'gemma4_encoder', 'Gemma-4'),
  inkWash,
  filmGrain,
];

const { mediaSlots, modelStore, notify, pickerIds } = vi.hoisted(() => {
  let snapshot: { models: readonly unknown[]; status: string } = { models: [], status: 'loaded' };
  const listeners = new Set<() => void>();

  return {
    modelStore: {
      get: () => snapshot,
      set: (models: readonly unknown[]) => {
        snapshot = { models, status: 'loaded' };
        listeners.forEach((listener) => listener());
      },
      subscribe: (listener: () => void) => {
        listeners.add(listener);
        return () => void listeners.delete(listener);
      },
    },
    /** The props each gallery media slot rendered with, by drop id. */
    mediaSlots: new Map<string, Record<string, unknown>>(),
    notify: vi.fn(),
    /** The id each main-model picker rendered with; it keys the picker's remembered view and filter. */
    pickerIds: [] as (string | undefined)[],
  };
});
const useModelSnapshot = () => useSyncExternalStore(modelStore.subscribe, modelStore.get);

vi.mock('@features/models', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureModelsLoaded: () => Promise.resolve(),
  getModelImageUrl: () => '',
  useModelsSelector: (selector: (snapshot: unknown) => unknown) => selector(useModelSnapshot()),
  useOpenModelInManager: () => undefined,
}));
// The picker's popover and catalog transport are its own tests' concern; a native select keeps the same contract.
vi.mock('@features/models/react', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ModelSelect: ({
    filter,
    id,
    modelTypes,
    onChange,
    placeholder,
    value,
  }: {
    filter?: (candidate: ModelConfig) => boolean;
    id?: string;
    modelTypes: readonly string[];
    onChange: (candidate: ModelConfig | null) => void;
    placeholder: string;
    value: string | null;
  }) => {
    if (placeholder === 'Select a video model…') {
      pickerIds.push(id);
    }

    const options = (useModelSnapshot().models as ModelConfig[]).filter(
      (candidate) =>
        [candidate.type, ...(candidate.roles ?? []).map((role) => role.type)].some((type) =>
          modelTypes.includes(type)
        ) &&
        (!filter || filter(candidate))
    );

    return (
      <select
        // oxlint-disable-next-line jsx-a11y/role-supports-aria-props -- marks the trigger the way ModelSelect's does
        aria-haspopup="listbox"
        aria-label={placeholder}
        id={id}
        value={value ?? ''}
        onChange={(event) => onChange(options.find((candidate) => candidate.key === event.target.value) ?? null)}
      >
        <option value="">{placeholder}</option>
        {options.map((candidate) => (
          <option key={candidate.key} value={candidate.key}>
            {candidate.name}
          </option>
        ))}
      </select>
    );
  },
}));
vi.mock('@features/gallery/mediaSlot', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  GalleryMediaSlot: (props: { dropId: string }) => {
    mediaSlots.set(props.dropId, props);
    return null;
  },
}));
vi.mock('@features/generation/components', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  NegativePromptField: () => null,
  PositivePromptField: () => null,
}));
vi.mock('@platform/ui/toaster', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  toaster: { create: notify },
}));
vi.mock('@workbench/settings/store', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useWorkbenchPreferenceSelector: () => false,
}));
vi.mock('@workbench/image-actions/useFindGalleryItem', () => ({ useFindGalleryItem: () => () => undefined }));
vi.mock('@workbench/useOpenWorkbenchWidget', () => ({ useOpenWorkbenchWidget: () => () => undefined }));
vi.mock('@workbench/WorkbenchContext', () => ({
  useActiveProjectSelector: (selector: (project: Project) => unknown) =>
    selector(useSyncExternalStore(store.subscribe, store.getSnapshot).activeProject),
  useWidgetValuesSelector: (widgetId: string, selector: (values: Record<string, unknown>) => unknown) => {
    const snapshot = useSyncExternalStore(store.subscribe, store.getSnapshot);
    return selector(getResolvedProjectWidgetValues(snapshot.activeProject, widgetId, snapshot.scopedDefaults));
  },
  useOptionalWorkbenchCommands: () => store.commands,
  useWorkbenchCommands: () => store.commands,
  useWorkbenchQueries: () => store.queries,
}));

const i18n = i18next.createInstance();
await i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});

seedArchitectureCapabilities();
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const generationAdapter = {
  sectionPreferences: { sectionsOpen: {}, setSectionsOpen: () => undefined },
} as unknown as GenerationUiAdapter;

const SOURCE_VIDEO = {
  endFrame: 72,
  fps: 24,
  height: 704,
  numFrames: 121,
  startFrame: 8,
  video_name: 'harbor.mp4',
  width: 1248,
};
const LAST_FRAME = { height: 704, image_name: 'dusk.png', width: 1248 };

let store: WorkbenchInternalStore;
let host: HTMLDivElement;
let root: Root;

const stored = () => getProjectWidgetValues(store.getSnapshot().activeProject, 'video') as unknown as VideoWidgetValues;
const modelSelect = () => host.querySelector<HTMLSelectElement>('select[aria-label="Select a video model…"]')!;
const dialog = () => document.querySelector<HTMLElement>('[role="alertdialog"]');
const dialogButton = (label: string) =>
  [...(dialog()?.querySelectorAll('button') ?? [])].find((button) => button.textContent === label)!;
const waitForDialogToClose = () => vi.waitFor(() => expect(dialog()).toBeNull());
/** The dialog arms its focus trap a frame after opening; a person cannot answer it sooner. */
const waitForDialogFocus = () => vi.waitFor(() => expect(dialog()?.contains(document.activeElement)).toBe(true));

type Bindings = ReturnType<
  typeof createExternalStoreCore<{ binding: VideoRegionBinding | null; projectId: string | null }>
>;
const renderView = (bindings?: Bindings) =>
  act(() =>
    root.render(
      <I18nextProvider i18n={i18n}>
        <QueryClientProvider client={new QueryClient()}>
          <ChakraProvider value={system}>
            <GenerationUiProvider adapter={generationAdapter}>
              <VideoRegionBindingContext value={bindings ?? null}>
                <VideoUiAdapterProvider>
                  {bindings ? <VideoHeaderActions /> : null}
                  <VideoWidgetView />
                </VideoUiAdapterProvider>
              </VideoRegionBindingContext>
            </GenerationUiProvider>
          </ChakraProvider>
        </QueryClientProvider>
      </I18nextProvider>
    )
  );

/** An extend setup on LTX-2 Dev with tuned sampling: an initial video trimmed to frames 8-72, an end frame, a LoRA. */
const render = async () => {
  store.commands.widgets.patchValues('video', {
    ...getDefaultVideoSettings(ltxDev as never, catalog as never),
    lastFrameImage: LAST_FRAME,
    loras: [{ isEnabled: true, model: inkWash, weight: 0.75 }],
    model: ltxDev,
    modelKey: ltxDev.key,
    positivePrompt: 'a harbor at dusk',
    seed: 4242,
    seedMode: 'fixed',
    sourceVideo: SOURCE_VIDEO,
    steps: 37,
  });
  await renderView();
};

const choose = async (key: string) => {
  await act(async () => {
    await userEvent.selectOptions(modelSelect(), key);
  });
};

/** One keyboard step on the LoRA's weight slider: a 250 ms draft, not yet in the store. */
const nudgeLoraWeight = () =>
  act(() => {
    host
      .querySelector('[role="listitem"] [role="slider"]')
      ?.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'ArrowRight' }));
  });

beforeEach(() => {
  modelStore.set(catalog);
  store = createWorkbenchStore();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  notify.mockClear();
  mediaSlots.clear();
  pickerIds.length = 0;
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

describe('video model switch confirmation', () => {
  it('lists what an incompatible model discards, keeps everything on cancel, and clears exactly that on confirm', async () => {
    await render();
    const before = stored();

    await choose(wanT2v.key);

    // The LTX-2 LoRA is not lost: it stays listed, badged and off, for the next LTX-2 model.
    const confirmedList = 'Switching to Wan 2.2 T2V removes: the initial video (with its trim) and the last frame.';
    expect(dialog()?.textContent).toContain(confirmedList);
    expect(dialog()?.textContent).toContain(
      'It also adjusts Target Resolution and Advanced guidance to fit this model.'
    );
    expect(stored()).toBe(before);
    expect(modelSelect().value).toBe(ltxDev.key);

    await act(async () => {
      await userEvent.click(dialogButton('Cancel'));
    });
    await waitForDialogToClose();

    expect(stored()).toBe(before);
    expect(modelSelect().value).toBe(ltxDev.key);

    await choose(wanT2v.key);
    const confirmingDialog = dialog()!;
    let closingText: string | null | undefined;
    // A browser click can return after the exit ends; inspect the text when the dialog actually starts closing.
    const observer = new MutationObserver(() => {
      if (confirmingDialog.getAttribute('data-state') === 'closed') {
        closingText = confirmingDialog.textContent;
      }
    });
    observer.observe(confirmingDialog, { attributes: true, attributeFilter: ['data-state'] });
    try {
      await act(async () => {
        await userEvent.click(dialogButton('Switch model'));
      });

      // The store has switched, but the closing render still shows exactly what was confirmed.
      expect(stored().modelKey).toBe(wanT2v.key);
      await waitForDialogToClose();
      expect(closingText).toContain(confirmedList);
    } finally {
      observer.disconnect();
    }
    expect(stored()).toMatchObject({
      lastFrameImage: null,
      loras: [{ model: { key: inkWash.key }, weight: 0.75 }],
      model: { key: wanT2v.key },
      modelKey: wanT2v.key,
      positivePrompt: 'a harbor at dusk',
      seed: 4242,
      sourceVideo: null,
      steps: 37,
    });
    expect(modelSelect().value).toBe(wanT2v.key);
    // The confirmation already named the losses; no toast repeats them.
    expect(notify).not.toHaveBeenCalled();
  });

  it('switches at once when nothing user-supplied is lost, reporting only the values it re-fit', async () => {
    await render();

    await choose(ltxDistilled.key);

    expect(dialog()).toBeNull();
    expect(stored()).toMatchObject({
      lastFrameImage: LAST_FRAME,
      loras: [{ model: { key: inkWash.key }, weight: 0.75 }],
      modelKey: ltxDistilled.key,
      sourceVideo: SOURCE_VIDEO,
      steps: 8,
    });
    expect(notify).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({
        description: expect.stringContaining('Steps'),
        title: 'Settings adjusted',
        type: 'info',
      })
    );
  });

  it('applies the switch to the settings as they stand at confirmation', async () => {
    await render();
    await choose(wanT2v.key);

    // Another surface edits the panel while the dialog is open: the end frame goes, a second LoRA arrives.
    await act(() =>
      store.commands.widgets.patchValues('video', {
        lastFrameImage: null,
        loras: [...stored().loras, { isEnabled: true, model: filmGrain, weight: 0.4 }],
        positivePrompt: 'a harbor at night',
      })
    );

    expect(dialog()?.textContent).toContain('Switching to Wan 2.2 T2V removes: the initial video (with its trim).');

    await act(async () => {
      await userEvent.click(dialogButton('Switch model'));
    });

    expect(stored()).toMatchObject({
      lastFrameImage: null,
      loras: [{ model: { key: inkWash.key } }, { model: { key: filmGrain.key } }],
      modelKey: wanT2v.key,
      positivePrompt: 'a harbor at night',
      sourceVideo: null,
    });
  });

  it('closes without applying when the target model is uninstalled while the dialog is open', async () => {
    await render();
    const before = stored();
    await choose(wanT2v.key);
    await waitForDialogFocus();

    await act(() => modelStore.set(catalog.filter((entry) => entry.key !== wanT2v.key)));
    await waitForDialogToClose();

    expect(stored()).toBe(before);
    await vi.waitFor(() => expect(document.activeElement).toBe(modelSelect()));

    // Reinstalling it does not bring back a question the user never answered.
    await act(() => modelStore.set(catalog));

    expect(dialog()).toBeNull();
    expect(stored()).toBe(before);
  });

  it('closes without applying when the project changes while the dialog is open', async () => {
    await render();
    const originalId = store.getSnapshot().activeProject.id;
    const before = stored();
    await choose(wanT2v.key);
    await waitForDialogFocus();

    await act(() => store.commands.projects.create());
    await waitForDialogToClose();

    expect(store.getSnapshot().activeProject.id).not.toBe(originalId);
    expect(stored().modelKey).not.toBe(wanT2v.key);
    const original = store.getSnapshot().projects.find((project) => project.id === originalId)!;
    expect(getProjectWidgetValues(original, 'video')).toBe(before);
  });

  it('commits a pending LoRA weight to the current model before switching', async () => {
    await render();
    await nudgeLoraWeight();

    expect(stored().loras[0]?.weight).toBe(0.75);

    await choose(wanT2v.key);

    // Committed on LTX-2 Dev, before the dialog asked about the switch.
    expect(dialog()?.textContent).toContain('Switching to Wan 2.2 T2V removes');
    expect(stored()).toMatchObject({ loras: [{ weight: 0.8 }], modelKey: ltxDev.key });

    await act(async () => {
      await userEvent.click(dialogButton('Cancel'));
    });
    await waitForDialogToClose();
    await nudgeLoraWeight();
    await choose(ltxDistilled.key);

    // A lossless switch carries the just-committed weight onto the new model.
    expect(dialog()).toBeNull();
    expect(stored()).toMatchObject({
      loras: [{ model: { key: inkWash.key }, weight: 0.85 }],
      modelKey: ltxDistilled.key,
    });
  });

  it('runs from the keyboard and returns focus to the model control', async () => {
    await render();
    const before = stored();
    await act(() => modelSelect().focus());
    await choose(wanT2v.key);

    await waitForDialogFocus();

    await act(async () => {
      await userEvent.keyboard('{Escape}');
    });
    await waitForDialogToClose();

    expect(stored()).toBe(before);
    await vi.waitFor(() => expect(document.activeElement).toBe(modelSelect()));

    await choose(wanT2v.key);
    await waitForDialogFocus();
    await act(() => dialogButton('Switch model').focus());
    await act(async () => {
      await userEvent.keyboard('{Enter}');
    });
    await waitForDialogToClose();

    expect(stored().modelKey).toBe(wanT2v.key);
    await vi.waitFor(() => expect(document.activeElement).toBe(modelSelect()));
  });
});

describe('Video section issues', () => {
  const section = (id: string) => host.querySelector<HTMLElement>(`.generate-section[data-generate-section="${id}"]`)!;
  const chip = (id: string) =>
    section(id).querySelector<HTMLElement>(':scope > [data-part="trigger"] [data-section-chip]')!;
  const issues = (id: string) => section(id).querySelector(':scope > [data-part="trigger"] [data-section-issues]');
  /** The number on the title, which assistive tech skips. */
  const shownCount = (id: string) => issues(id)?.querySelector(':scope > span[aria-hidden]')?.textContent ?? null;
  /** What assistive tech reads in its place. */
  const spokenCount = (id: string) => issues(id)?.querySelector(':scope > :not([aria-hidden])')?.textContent ?? null;

  it('counts an issue in each section that can fix it, tints those, and leaves the rest plain', async () => {
    await render();
    // The extension opens with 17 frames of the initial video, so 17 frames continue nothing: raise Frames under
    // Dimensions, or lower the context under Initial video.
    await act(() => store.commands.widgets.patchValues('video', { numFrames: 17 }));

    for (const id of ['video-dimensions', 'video-source']) {
      expect(shownCount(id), id).toBe('1');
      expect(spokenCount(id), id).toBe('1 issue');
      expect(chip(id).hasAttribute('data-issues'), id).toBe(true);
    }
    expect(issues('video-render')).toBeNull();
    expect(chip('video-render').hasAttribute('data-issues')).toBe(false);
    // The chip eases into its tint.
    await expect
      .poll(() => getComputedStyle(chip('video-dimensions')).backgroundColor)
      .not.toBe(getComputedStyle(chip('video-render')).backgroundColor);

    // A render-only issue counts there alone.
    await act(() => store.commands.widgets.patchValues('video', { numFrames: 121, steps: 0 }));

    expect(issues('video-dimensions')).toBeNull();
    expect(issues('video-source')).toBeNull();
    expect(shownCount('video-render')).toBe('1');
  });
});

describe('video model field without a model', () => {
  // The picker's install action reads the library itself; the field's message has to agree with it.
  const renderEmpty = () =>
    act(() =>
      root.render(
        <I18nextProvider i18n={i18n}>
          <QueryClientProvider client={new QueryClient()}>
            <ChakraProvider value={system}>
              <GenerationUiProvider adapter={generationAdapter}>
                <VideoUiAdapterProvider>
                  <VideoWidgetView />
                </VideoUiAdapterProvider>
              </GenerationUiProvider>
            </ChakraProvider>
          </QueryClientProvider>
        </I18nextProvider>
      )
    );

  afterEach(() => setModelsSnapshotForTests({ error: null, models: [], status: 'idle' }));

  it('says none is installed rather than asking for a choice the picker cannot offer', async () => {
    modelStore.set([]);
    setModelsSnapshotForTests({ error: null, models: [], status: 'loaded' });
    await renderEmpty();

    expect(host.textContent).toContain('No Wan 2.2, LTX-2 or MiniMax H3 model is installed.');

    setModelsSnapshotForTests({ error: null, models: catalog as never, status: 'loaded' });
    await renderEmpty();

    expect(host.textContent).toContain('Select a Wan 2.2, LTX-2 or MiniMax H3 model.');
  });
});

describe('a timeline region bound to the panel', () => {
  const regionValues = () =>
    ({
      ...getDefaultVideoSettings(ltxDev as never, catalog as never),
      firstFrameImage: null,
      lastFrameImage: LAST_FRAME,
      model: ltxDev,
      modelKey: ltxDev.key,
      numFrames: 49,
      positivePrompt: 'a harbor at dusk',
    }) as VideoWidgetValues;
  /** Binds a region shown as `view` says; `gone` empties it later. */
  const bindRegion = async (view: Partial<VideoRegionView> = {}) => {
    const write = vi.fn();
    let region: VideoRegionView | null = {
      locked: false,
      lost: [],
      modelMissing: false,
      name: '',
      values: regionValues(),
      ...view,
    };
    const binding: VideoRegionBinding = { read: () => region, regionId: 'r', release: vi.fn(), write };
    store.commands.widgets.patchValues('video', { model: ltxDev, modelKey: ltxDev.key, positivePrompt: 'mine' });
    const bindings: Bindings = createExternalStoreCore<{
      binding: VideoRegionBinding | null;
      projectId: string | null;
    }>({ binding, projectId: store.getSnapshot().activeProject.id });
    await renderView(bindings);
    return {
      gone: () => {
        region = null;
      },
      write,
    };
  };
  const slider = (label: string) =>
    [...host.querySelectorAll<HTMLElement>('[role="slider"]')].find(
      (candidate) => document.getElementById(candidate.getAttribute('aria-labelledby') ?? '')?.textContent === label
    )!;
  const step = (label: string) =>
    act(() => {
      slider(label).dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'ArrowRight' }));
    });

  it('shows its keyframes read-only, greys the media its runs leave out, and resizes it from Frames', async () => {
    const { write } = await bindRegion();

    // Unnamed, the notice names it as the timeline does.
    expect(host.textContent).toContain('Editing the timeline region “Generation region”');
    expect(mediaSlots.get('video-last-frame')).toMatchObject({
      disabledReason: "The region's keyframes: drop images on it on the timeline",
      readOnly: true,
      value: expect.objectContaining({ name: LAST_FRAME.image_name }),
    });
    expect(mediaSlots.get('video-source-clip')).toMatchObject({
      disabled: true,
      disabledReason: 'To extend a clip, choose Continue this clip on its menu on the timeline',
    });
    expect(mediaSlots.get('video-conditioning-clip')).toMatchObject({
      disabled: true,
      disabledReason: 'Runs from the timeline leave out a conditioning clip',
    });

    expect(slider('Frames').getAttribute('aria-valuenow')).toBe('49');
    await step('Frames');
    expect(write).toHaveBeenLastCalledWith(expect.objectContaining({ numFrames: 57 }), ['numFrames']);
  });

  it('keeps its length through a wider patch that sets frames, and a reset to model defaults', async () => {
    const { write } = await bindRegion({ values: { ...regionValues(), steps: 7 } });

    await act(() => {
      host.querySelector<HTMLButtonElement>(`button[aria-label="Reset all settings to the model's defaults"]`)?.click();
    });
    expect(write).toHaveBeenCalledOnce();
    expect(write.mock.calls[0]![1]).not.toContain('numFrames');
    expect(write.mock.calls[0]![1]).toContain('steps');
  });

  it('drops a write once its region is gone, never landing it in the panel’s own values', async () => {
    const { gone, write } = await bindRegion();
    const before = stored();

    gone();
    await step('Frames');
    expect(write).not.toHaveBeenCalled();
    expect(stored()).toBe(before);
  });

  it('shows a locked region, or one its missing model would strip, read-only with the reason', async () => {
    const { write } = await bindRegion({ locked: true });
    expect(host.textContent).toContain('Its track is locked: unlock it on the timeline to edit these settings.');
    expect(slider('Frames').closest('[inert]')).not.toBeNull();
    await step('Frames');
    expect(write).not.toHaveBeenCalled();

    await bindRegion({ lost: [{ count: 2, key: 'references' }], modelMissing: true });
    expect(host.textContent).toContain("the panel's model would drop its 2 references");
    expect(slider('Frames').closest('[inert]')).not.toBeNull();
  });

  it('asks to remove a region’s keyframes on the timeline before an H3 mode switch', async () => {
    const h3 = model('h3', 'minimax-h3', 'main', 'MiniMax H3', { format: 'checkpoint', variant: 'fl2va' });
    modelStore.set([...catalog, h3]);
    const { write } = await bindRegion({ values: { ...regionValues(), model: h3 as never, modelKey: h3.key } });

    const label = [...host.querySelectorAll('label')].find((item) => item.textContent?.includes('Switch mode'))!;
    await act(() => label.querySelector<HTMLInputElement>('input')!.click());
    expect(notify).toHaveBeenCalledWith(
      expect.objectContaining({ description: "Remove the region's keyframes on the timeline first." })
    );
    expect(write).not.toHaveBeenCalled();
  });

  it('lands a frame drop begun on the panel’s own values there, even once a region is bound', async () => {
    store.commands.widgets.patchValues('video', { model: ltxDev, modelKey: ltxDev.key, lastFrameImage: null });
    const bindings: Bindings = createExternalStoreCore<{
      binding: VideoRegionBinding | null;
      projectId: string | null;
    }>({ binding: null, projectId: store.getSnapshot().activeProject.id });
    await renderView(bindings);
    // The slot keeps the handler of the render the drop began in until the gallery answers.
    const drop = mediaSlots.get('video-last-frame')!.onChange as (item: unknown) => void;
    const write = vi.fn();
    const region: VideoRegionView = { locked: false, lost: [], modelMissing: false, name: '', values: regionValues() };
    await act(() =>
      bindings.patchSnapshot({ binding: { read: () => region, regionId: 'r', release: vi.fn(), write } })
    );

    await act(() => drop({ height: 8, kind: 'image', name: 'dropped.png', width: 8 }));
    expect(stored().lastFrameImage).toMatchObject({ image_name: 'dropped.png' });
    expect(write).not.toHaveBeenCalled();
  });

  it('switches its model without counting its keyframes as lost', async () => {
    const { write } = await bindRegion();

    await choose(wanT2v.key);
    expect(dialog()).toBeNull();
    expect(write).toHaveBeenLastCalledWith(expect.objectContaining({ modelKey: wanT2v.key }), expect.anything());
  });

  it('says when the panel’s own values change unseen while it shows a region', async () => {
    await bindRegion();
    expect(host.textContent).not.toContain('Your own Video settings changed');

    await act(() => store.commands.widgets.patchValues('video', { positivePromptHeightPx: 300 }));
    expect(host.textContent).not.toContain('Your own Video settings changed');
    // The model sync writing the catalog's copy of the model it already showed is no change.
    await act(() =>
      store.commands.widgets.patchValues('video', { model: { ...ltxDev } as never }, undefined, 'system')
    );
    expect(host.textContent).not.toContain('Your own Video settings changed');
    await act(() => store.commands.widgets.patchValues('video', { seed: 99 }));
    expect(host.textContent).toContain('Your own Video settings changed meanwhile.');
  });
});
