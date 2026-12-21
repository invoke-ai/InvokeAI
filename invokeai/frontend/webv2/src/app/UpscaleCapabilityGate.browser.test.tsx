import type { ModelConfig } from '@features/models';
import type { ArchitectureCapabilitiesRow } from '@features/models/architectures';
import type * as ModelsReactModule from '@features/models/react';
import type { Project } from '@workbench/projectContracts';
import type { WorkbenchInternalStore } from '@workbench/workbenchStore';

import { ChakraProvider } from '@chakra-ui/react';
import { GenerationUiProvider, type GenerationUiAdapter } from '@features/generation/ui/GenerationUiContext';
import { architectureCapabilitiesFixture } from '@features/models/core/architectureCapabilities.testing';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { createDefaultUpscaleWidgetValues } from '@features/upscale';
import { UpscaleWidgetView } from '@features/upscale/ui/UpscaleWidgetView';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { act, useSyncExternalStore } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { UpscaleUiAdapterProvider } from './UpscaleUiAdapter';

const modelSnapshot = {
  models: [
    { base: 'z-image', format: 'diffusers', hash: 'z', key: 'z-turbo', name: 'Z-Image Turbo', type: 'main' },
    {
      base: 'any',
      format: 'checkpoint',
      hash: 's',
      key: 'spandrel',
      name: 'Spandrel',
      scale: 4,
      type: 'spandrel_image_to_image',
    },
    // Installed before Invoke recorded native scales, and not re-identified since.
    { base: 'any', format: 'checkpoint', hash: 'l', key: 'legacy', name: 'Legacy', type: 'spandrel_image_to_image' },
    { base: 'any', format: 'diffusers', hash: 'k', key: 'sr', name: 'Kandinsky ImageSR', type: 'kandinsky_image_sr' },
    {
      base: 'any',
      format: 'gguf_quantized',
      hash: 'g',
      key: 'sr-gguf',
      name: 'Kandinsky ImageSR Q8_0',
      type: 'kandinsky_image_sr',
    },
    { base: 'flux', format: 'checkpoint', hash: 'v', key: 'flux-vae', name: 'FLUX.1 VAE', type: 'vae' },
  ] as ModelConfig[],
  status: 'loaded',
};
const getArchitectureCapabilities = vi.fn<() => Promise<ArchitectureCapabilitiesRow[]>>();
// Null for a session that may not manage models, as the hook answers.
const modelManager = vi.hoisted(() => ({ open: null as ((modelKey: string) => void) | null }));
const noop = () => undefined;
const generationAdapter = {
  sectionPreferences: { sectionsOpen: {}, setSectionsOpen: noop },
} as unknown as GenerationUiAdapter;

let store: WorkbenchInternalStore;
let host: HTMLDivElement;
let root: Root;

vi.mock('@features/models/data/architectureCapabilitiesApi', () => ({
  getArchitectureCapabilities: () => getArchitectureCapabilities(),
}));
vi.mock('react-i18next', () => {
  // A count shows after its key, so a section's issue count can be read.
  const t = (key: string, values?: { count?: number }) =>
    values?.count === undefined ? key : `${key}:${values.count}`;
  return { useTranslation: () => ({ i18n: { resolvedLanguage: 'en' }, t }) };
});
vi.mock('@features/models', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  ensureModelsLoaded: () => Promise.resolve(),
  getModelImageUrl: () => '',
  useModelsSelector: (selector: (snapshot: typeof modelSnapshot) => unknown) => selector(modelSnapshot),
  useOpenModelInManager: () => modelManager.open,
}));
// The pickers' transport is not under test; the form around them is. The stand-in takes its description from the
// enclosing field, as ModelSelect's own tests show the picker does. A test whose behavior is the pick itself uses the
// real picker over the seeded models store (`withRealPickers`), without its Model Manager link, which needs the router.
const pickers = vi.hoisted(() => ({ real: false }));
vi.mock('@features/models/react', async (importOriginal) => {
  const { useFieldContext } = await import('@chakra-ui/react');
  const original = await importOriginal<typeof ModelsReactModule>();
  const StandIn = () => (
    <button
      aria-describedby={useFieldContext()?.getInputProps()['aria-describedby']}
      aria-haspopup="listbox"
      aria-label="Model picker"
      type="button"
    />
  );

  return {
    ...original,
    ModelSelect: (props: Parameters<typeof original.ModelSelect>[0]) =>
      pickers.real ? <original.ModelSelect {...props} showManagerButton={false} /> : <StandIn />,
  };
});
vi.mock('@features/gallery/mediaSlot', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  GalleryMediaSlot: () => null,
}));
vi.mock('@features/generation/components', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  NegativePromptField: () => null,
  PositivePromptField: () => null,
}));
vi.mock('@platform/ui/toaster', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  toaster: { create: () => undefined },
}));
vi.mock('@workbench/settings/store', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useWorkbenchPreferenceSelector: () => false,
}));
vi.mock('@workbench/image-actions/useFindGalleryItem', () => ({ useFindGalleryItem: () => noop }));
vi.mock('@workbench/useOpenWorkbenchWidget', () => ({ useOpenWorkbenchWidget: () => noop }));
vi.mock('@workbench/WorkbenchContext', () => ({
  useActiveProjectSelector: (selector: (project: Project) => unknown) =>
    selector(useSyncExternalStore(store.subscribe, store.getSnapshot).activeProject),
  useOptionalWorkbenchCommands: () => store.commands,
  useWorkbenchCommands: () => store.commands,
  useWorkbenchQueries: () => store.queries,
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const settle = async (run: () => void = noop) => {
  await act(async () => {
    run();
    await new Promise<void>((resolve) => {
      globalThis.setTimeout(resolve, 0);
    });
  });
};

const storedValues = () => getProjectWidgetValues(store.getSnapshot().activeProject, 'upscale');

// The size preview groups digits in the browser's locale.
const sizeText = (width: number, height: number) =>
  `${new Intl.NumberFormat().format(width)} × ${new Intl.NumberFormat().format(height)}`;

const withRealPickers = () => {
  pickers.real = true;
  setModelsSnapshotForTests({ error: null, models: modelSnapshot.models, status: 'loaded' });
};

/** The picker trigger in the field with this label. */
const pickerIn = (label: string) =>
  [...host.querySelectorAll<HTMLElement>('[aria-haspopup="listbox"]')].find(
    (picker) =>
      picker.closest('[data-scope="field"][data-part="root"]')?.querySelector('label')?.textContent?.trim() === label
  );

beforeEach(() => {
  store = createWorkbenchStore();
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  getArchitectureCapabilities.mockReset();
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
  document.querySelectorAll('[data-scope="popover"]').forEach((element) => element.remove());
  pickers.real = false;
  setModelsSnapshotForTests({ error: null, models: [], status: 'idle' });
  // Returns the capability store and the core registry to their unloaded state.
  accountLifecycle.invalidate();
});

const renderUpscale = () =>
  settle(() =>
    root.render(
      <QueryClientProvider client={new QueryClient()}>
        <ChakraProvider value={system}>
          <GenerationUiProvider adapter={generationAdapter}>
            <UpscaleUiAdapterProvider>
              <UpscaleWidgetView />
            </UpscaleUiAdapterProvider>
          </GenerationUiProvider>
        </ChakraProvider>
      </QueryClientProvider>
    )
  );

describe('Upscale Refine, Model only and SR model modes', () => {
  const sectionLabels = () =>
    ['widgets.upscale.detailGuidance', 'widgets.upscale.generation', 'widgets.upscale.advanced'].filter((label) =>
      [...host.querySelectorAll('button')].some((button) => button.textContent?.startsWith(label))
    );
  /** A segment of the mode or the SR Scale control, by its text. */
  const pickMode = (label: string) =>
    settle(() =>
      [...host.querySelectorAll<HTMLElement>('[data-part="item"]')].find((item) => item.textContent === label)?.click()
    );

  it('shows only the SR model fields, stores the FLUX.1 VAE a picked transformer-only build needs, and restores Refine', async () => {
    withRealPickers();
    getArchitectureCapabilities.mockResolvedValue(architectureCapabilitiesFixture);
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      creativity: 5,
      inputImage: { height: 800, image_name: 'input.png', width: 1000 },
      scale: 2,
    });

    await renderUpscale();
    await pickMode('widgets.upscale.modeSrModel');

    // The panel resolves to the Diffusers folder picked first, which decodes with its own VAE, at the default 4×.
    // Storing it belongs to the app's sync runtime, as for Refine's model.
    expect(storedValues()).toMatchObject({ creativity: 5, mode: 'sr-model', srModel: null, srVae: null });
    expect(sectionLabels()).toEqual([]);
    expect(host.textContent).toContain('widgets.upscale.modeSrModelHelp');
    expect(host.textContent).toContain('widgets.upscale.srModelHelp');
    expect(host.textContent).not.toContain('widgets.upscale.spandrelModel');
    expect(host.textContent).not.toContain('widgets.upscale.srVae');
    expect(host.textContent).toContain(sizeText(4000, 3200));

    await pickMode('2×');

    expect(storedValues()).toMatchObject({ srFactor: 2 });
    expect(host.textContent).toContain(sizeText(2000, 1600));

    await userEvent.click(pickerIn('widgets.upscale.srModel')!);
    await userEvent.click(page.getByRole('option', { name: /Kandinsky ImageSR Q8_0/ }));

    // A pick stores what it resolves to, as a main-model pick does: the GGUF build with the FLUX.1 VAE it needs.
    await expect.poll(storedValues).toMatchObject({ srModel: { key: 'sr-gguf' }, srVae: { key: 'flux-vae' } });
    expect(host.textContent).toContain('widgets.upscale.srVaeHelp');

    await pickMode('widgets.upscale.modeRefine');

    expect(storedValues()).toMatchObject({ creativity: 5, mode: 'refine', scale: 2, srFactor: 2 });
    expect(sectionLabels()).toHaveLength(3);
    expect(host.textContent).toContain('widgets.upscale.spandrelModel');
  });

  it('hides what only the detail pass reads in Model only, explains the native scale, and restores Refine as left', async () => {
    getArchitectureCapabilities.mockResolvedValue(architectureCapabilitiesFixture);
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      creativity: 5,
      inputImage: { height: 800, image_name: 'input.png', width: 1000 },
      scale: 2,
    });

    await renderUpscale();

    const modes = host.querySelector('[aria-label="widgets.upscale.mode"]');
    expect(modes?.querySelector('[data-state="checked"]')?.textContent).toBe('widgets.upscale.modeRefine');
    expect(sectionLabels()).toHaveLength(3);
    expect(host.querySelector('[aria-label="widgets.upscale.presetsLabel"]')).not.toBeNull();
    expect(host.textContent).not.toContain('widgets.upscale.nativeScale');

    await pickMode('widgets.upscale.modeModelOnly');

    expect(storedValues()).toMatchObject({ creativity: 5, mode: 'model-only' });
    expect(sectionLabels()).toEqual([]);
    expect(host.querySelector('[aria-label="widgets.upscale.presetsLabel"]')).toBeNull();
    expect(host.textContent).not.toContain('widgets.upscale.creativity');
    // The 4x upscaler runs once and resizes down to Scale 2.
    expect(host.textContent).toContain('widgets.upscale.nativeScale');
    expect(host.textContent).toContain('widgets.upscale.nativeScalePassesResize');
    expect(host.textContent).toContain('2,000 × 1,600');

    await pickMode('widgets.upscale.modeRefine');

    expect(storedValues()).toMatchObject({ creativity: 5, mode: 'refine' });
    expect(sectionLabels()).toHaveLength(3);
    expect(host.textContent).not.toContain('widgets.upscale.nativeScale');
  });
});

describe('Upscale section issues', () => {
  const title = (label: string) =>
    [...host.querySelectorAll<HTMLElement>('.generate-section > [data-part="trigger"]')].find((trigger) =>
      trigger.textContent?.startsWith(label)
    )!;
  const chip = (label: string) => title(label).querySelector<HTMLElement>('[data-section-chip]')!;
  const issueCount = (label: string) => {
    const count = title(label).querySelector('[data-section-issues]');

    return count
      ? { shown: count.querySelector(':scope > span[aria-hidden]')?.textContent, spoken: count.textContent }
      : null;
  };

  it("counts and tints the sections holding Invoke's issues, and leaves the rest plain", async () => {
    getArchitectureCapabilities.mockResolvedValue(architectureCapabilitiesFixture);
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      inputImage: null,
      scale: 99,
      upscaleModel: modelSnapshot.models[1] as never,
    });

    await renderUpscale();

    // No input image and a Scale past its range, both fixed under Source & treatment.
    expect(issueCount('widgets.upscale.sourceAndTreatment')).toEqual({
      shown: '2',
      spoken: '2widgets.generate.issueCount:2',
    });
    expect(chip('widgets.upscale.sourceAndTreatment').hasAttribute('data-issues')).toBe(true);
    expect(issueCount('widgets.upscale.detailGuidance')).toBeNull();
    expect(chip('widgets.upscale.detailGuidance').hasAttribute('data-issues')).toBe(false);
    expect(getComputedStyle(chip('widgets.upscale.sourceAndTreatment')).backgroundColor).not.toBe(
      getComputedStyle(chip('widgets.upscale.detailGuidance')).backgroundColor
    );

    // Fixing one leaves the other counted.
    await settle(() => store.commands.widgets.patchValues('upscale', { scale: 2 }));

    expect(issueCount('widgets.upscale.sourceAndTreatment')?.shown).toBe('1');
  });

  it('counts as soon as the served table arrives, while the model list is still loading', async () => {
    let serveTable: (rows: ArchitectureCapabilitiesRow[]) => void = noop;
    getArchitectureCapabilities.mockReturnValue(
      new Promise((resolve) => {
        serveTable = resolve;
      })
    );
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      inputImage: null,
      upscaleModel: modelSnapshot.models[1] as never,
    });
    modelSnapshot.status = 'loading';

    try {
      await renderUpscale();
      await settle(() => serveTable(architectureCapabilitiesFixture));

      // Invoke lists the missing input image now, so Source & treatment counts it now.
      expect(issueCount('widgets.upscale.sourceAndTreatment')?.shown).toBe('1');
    } finally {
      modelSnapshot.status = 'loaded';
    }
  });
});

describe('Upscale field limits from the served table', () => {
  it("bounds CFG by the model's served cap as soon as the table arrives, while the model list is still loading", async () => {
    let serveTable: (rows: ArchitectureCapabilitiesRow[]) => void = noop;
    getArchitectureCapabilities.mockReturnValue(
      new Promise((resolve) => {
        serveTable = resolve;
      })
    );
    // `flux2_denoise` takes guidance up to 20.
    const flux2Dev = {
      base: 'flux2',
      format: 'diffusers',
      hash: 'f',
      key: 'flux2-dev',
      name: 'FLUX.2 dev',
      type: 'main',
      variant: 'dev',
    };
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      cfgScale: 25,
      model: flux2Dev as never,
    });
    modelSnapshot.status = 'loading';

    try {
      await renderUpscale();
      await settle(() => serveTable(architectureCapabilitiesFixture));

      expect(host.textContent).toContain('widgets.upscale.cfgScale must be between 1 and 20.');
    } finally {
      modelSnapshot.status = 'loaded';
    }
  });
});

describe('Upscale scheduler options from the served table', () => {
  it("lists the model's served schedulers as soon as the table arrives, while the model list is still loading", async () => {
    let serveTable: (rows: ArchitectureCapabilitiesRow[]) => void = noop;
    getArchitectureCapabilities.mockReturnValue(
      new Promise((resolve) => {
        serveTable = resolve;
      })
    );
    // FLUX.1 runs the flow schedulers, whose Heun is the second-order one.
    const flux = { base: 'flux', format: 'checkpoint', hash: 'x', key: 'flux-dev', name: 'FLUX.1 dev', type: 'main' };
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      model: flux as never,
      scheduler: 'heun',
    });
    modelSnapshot.status = 'loading';

    try {
      await renderUpscale();
      await settle(() => serveTable(architectureCapabilitiesFixture));

      expect(host.querySelector<HTMLInputElement>('input[aria-label="widgets.upscale.scheduler"]')?.value).toBe(
        'Heun (2nd order)'
      );
    } finally {
      modelSnapshot.status = 'loaded';
    }
  });
});

describe('Upscale without the served architecture table', () => {
  it('keeps Model only usable, since it reads no main-model capabilities, and holds back only Refine', async () => {
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      inputImage: { height: 800, image_name: 'input.png', width: 1000 },
      mode: 'model-only',
      upscaleModel: modelSnapshot.models[1] as never,
    });
    getArchitectureCapabilities.mockRejectedValue(new Error('Fixture capability outage.'));

    await renderUpscale();

    expect(host.querySelector('[role="alert"]')).toBeNull();
    expect(host.textContent).toContain('widgets.upscale.nativeScale');
    expect(host.textContent).toContain('4,000 × 3,200');

    await settle(() =>
      [...host.querySelectorAll<HTMLElement>('[data-part="item"]')]
        .find((item) => item.textContent === 'widgets.upscale.modeRefine')
        ?.click()
    );

    expect(host.querySelector('[role="alert"]')?.textContent).toContain('widgets.upscale.capabilitiesLoadFailed');
    // The mode stays reachable above the gate, so the user can go back to Model only.
    expect(host.querySelector('[aria-label="widgets.upscale.mode"]')).not.toBeNull();
    expect(storedValues()).toMatchObject({ mode: 'refine', model: null });
  });

  it('keeps SR model usable, and names a result too large for an image before it is queued', async () => {
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      inputImage: { height: 3000, image_name: 'input.png', width: 3000 },
      mode: 'sr-model',
      srModel: modelSnapshot.models[3] as never,
    });
    getArchitectureCapabilities.mockRejectedValue(new Error('Fixture capability outage.'));

    await renderUpscale();

    const scale = host.querySelector<HTMLElement>('[aria-label="widgets.upscale.scale"]')!;
    const scaleDescription = () =>
      (scale.getAttribute('aria-describedby') ?? '')
        .split(' ')
        .map((id) => document.getElementById(id)?.textContent ?? '')
        .join(' ');

    expect(host.textContent).not.toContain('widgets.upscale.capabilitiesLoadFailed');
    // The error is the Scale group's own description, so a screen reader hears it on the segments.
    expect(scale.getAttribute('aria-invalid')).toBe('true');
    expect(scaleDescription()).toBe(
      'A 12,000 × 12,000 result is larger than the 89,478,485 pixels an image may have. Use a lower scale or a smaller input.'
    );
    expect(host.querySelector('[role="alert"]')?.textContent).toBe(scaleDescription());

    await settle(() =>
      [...host.querySelectorAll<HTMLElement>('[data-part="item"]')].find((item) => item.textContent === '2×')?.click()
    );

    expect(host.querySelector('[role="alert"]')).toBeNull();
    expect(scale.hasAttribute('aria-invalid')).toBe(false);
    expect(scaleDescription()).toBe('widgets.upscale.srScaleHelp');
    expect(host.textContent).toContain(sizeText(6000, 6000));
  });

  it('holds Refine back until the table loads, then shows the model it resolves to without storing it', async () => {
    // A fresh widget: no model yet, the widget's CFG 2.
    store.commands.widgets.patchValues('upscale', { ...createDefaultUpscaleWidgetValues() });
    getArchitectureCapabilities.mockRejectedValueOnce(new Error('Fixture capability outage.'));

    await settle(() =>
      root.render(
        <QueryClientProvider client={new QueryClient()}>
          <ChakraProvider value={system}>
            <GenerationUiProvider adapter={generationAdapter}>
              <UpscaleUiAdapterProvider>
                <UpscaleWidgetView />
              </UpscaleUiAdapterProvider>
            </GenerationUiProvider>
          </ChakraProvider>
        </QueryClientProvider>
      )
    );

    expect(host.querySelector('[role="alert"]')?.textContent).toContain('widgets.upscale.capabilitiesLoadFailed');

    getArchitectureCapabilities.mockResolvedValueOnce(architectureCapabilitiesFixture);
    await settle(() =>
      [...host.querySelectorAll('button')].find((button) => button.textContent === 'widgets.upscale.retry')?.click()
    );

    expect(host.querySelector('[role="alert"]')).toBeNull();
    // Storing the resolved models belongs to the app's sync runtime, which runs whether or not the panel renders.
    expect(storedValues()).toMatchObject({ cfgScale: 2, model: null });

    await settle(() =>
      [...host.querySelectorAll('button')]
        .find((button) => button.textContent === 'widgets.upscale.generation')
        ?.click()
    );

    // Turbo is distilled for CFG 1, the default the backend serves for it, shown once the table arrives.
    const cfgSlider = [...host.querySelectorAll('[role="slider"]')].find(
      (slider) =>
        document.getElementById(slider.getAttribute('aria-labelledby') ?? '')?.textContent ===
        'widgets.upscale.cfgScale'
    );
    expect(cfgSlider?.getAttribute('aria-valuenow')).toBe('1');
    // Every Z-Image scheduler starts where the blend left the latents.
    const scheduler = host.querySelector<HTMLInputElement>('input[aria-label="widgets.upscale.scheduler"]');
    expect(scheduler?.value).toBe('Euler');

    await settle(() =>
      scheduler
        ?.closest('[data-scope="combobox"][data-part="root"]')
        ?.querySelector<HTMLButtonElement>('button[aria-label="common.openSelector"]')
        ?.click()
    );

    const offered = [...document.querySelectorAll('[role="option"]')].map((option) => option.textContent);
    expect(offered).toEqual(['Euler', 'Heun (2nd order)', 'LCM']);
  });
});

describe('Upscale Model only with an upscaler of unknown native scale', () => {
  const NATIVE_SCALE_UNKNOWN = 'widgets.upscale.nativeScaleUnknown';
  const OPEN_IN_MODEL_MANAGER = 'widgets.upscale.openInModelManager';
  const renderWithLegacyUpscaler = (mode: 'model-only' | 'refine') => {
    getArchitectureCapabilities.mockResolvedValue(architectureCapabilitiesFixture);
    store.commands.widgets.patchValues('upscale', {
      ...createDefaultUpscaleWidgetValues(),
      inputImage: { height: 800, image_name: 'input.png', width: 1000 },
      mode,
      upscaleModel: modelSnapshot.models[2] as never,
    });

    return renderUpscale();
  };
  /** The Spandrel model picker's accessible description, read through its `aria-describedby`. */
  const upscalerDescription = () => {
    const pickers = [...host.querySelectorAll<HTMLElement>('[aria-haspopup="listbox"]')];
    const spandrel = pickers.find((picker) =>
      picker.closest('[data-part="root"]')?.textContent?.includes('widgets.upscale.spandrelModel')
    );

    return (spandrel?.getAttribute('aria-describedby') ?? '')
      .split(' ')
      .map((id) => document.getElementById(id)?.textContent ?? '')
      .join(' ');
  };
  const openButton = () =>
    [...host.querySelectorAll<HTMLButtonElement>('button')].find(
      (button) => button.textContent === OPEN_IN_MODEL_MANAGER
    );

  afterEach(() => {
    modelManager.open = null;
  });

  it('says why no plan is shown and opens that upscaler in the Model Manager to re-identify it', async () => {
    const open = vi.fn();
    modelManager.open = open;

    await renderWithLegacyUpscaler('model-only');

    expect(upscalerDescription()).toBe(NATIVE_SCALE_UNKNOWN);
    expect(host.textContent).not.toContain('widgets.upscale.nativeScaleValue');

    await settle(() => openButton()?.click());

    expect(open).toHaveBeenCalledWith('legacy');
  });

  it('keeps the hint without the link for a session that cannot manage models', async () => {
    await renderWithLegacyUpscaler('model-only');

    expect(upscalerDescription()).toBe(NATIVE_SCALE_UNKNOWN);
    expect(openButton()).toBeUndefined();
  });

  it('says nothing in Refine, whose detail pass resizes to Scale whatever the upscaler does', async () => {
    modelManager.open = vi.fn();

    await renderWithLegacyUpscaler('refine');

    expect(host.textContent).not.toContain(NATIVE_SCALE_UNKNOWN);
    expect(upscalerDescription()).toBe('widgets.upscale.spandrelModelHelp');
  });
});
