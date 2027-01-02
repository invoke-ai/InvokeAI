import type { ModelConfig } from '@features/models';
import type * as ModelsModule from '@features/models';
import type { CanvasRegionalGuidanceLayerContract } from '@workbench/canvas-engine/api';
import type { StructuralEngineStub } from '@workbench/canvas-engine/controllers/structuralEngine.testStub';
import type * as WorkbenchContextModule from '@workbench/WorkbenchContext';

import { ChakraProvider } from '@chakra-ui/react';
import { flushWorkbenchDrafts } from '@platform/react/draftRegistry';
import { applyThemeToRoot } from '@theme/applyTheme';
import { system } from '@theme/system';
import { createStructuralEngineStub } from '@workbench/canvas-engine/controllers/structuralEngine.testStub';
import { layerContract } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { getDocumentLayer } from '@workbench/canvas-engine/document/documentIndex';
import { createInstance } from 'i18next';
import { act, useSyncExternalStore } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { RegionalGuidanceConceptsSection } from './RegionalGuidanceConceptsSection';

const catalog = vi.hoisted(() => ({
  mainModel: null as unknown,
  models: [] as unknown[],
}));
const notify = vi.hoisted(() => ({ error: vi.fn() }));
vi.mock('@workbench/useNotify', () => ({ useNotify: () => notify }));
vi.mock('./useSelectedMainModel', () => ({ useSelectedMainModel: () => catalog.mainModel }));
vi.mock('@workbench/WorkbenchContext', async (original) => ({
  ...(await original<typeof WorkbenchContextModule>()),
  useActiveProjectSelector: () => 'project-1',
}));
vi.mock('@features/models', async (original) => ({
  ...(await original<typeof ModelsModule>()),
  useModelsSelector: (select: (snapshot: { models: unknown[]; status: string }) => unknown) =>
    select({ models: catalog.models, status: 'loaded' }),
}));
vi.mock('@features/models/react', () => ({
  ModelSelect: ({ onChange }: { onChange: (model: unknown) => void }) => (
    <button type="button" onClick={() => onChange(catalog.models[0])}>
      pick
    </button>
  ),
}));

const i18n = createInstance();
void i18n.use(initReactI18next).init({ fallbackLng: 'en', initAsync: false, lng: 'en', resources: {} });

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement | null = null;
let root: Root | null = null;
let stub: StructuralEngineStub;

const liveLayer = () => getDocumentLayer(stub.document(), 'rg-1') as CanvasRegionalGuidanceLayerContract;

const Live = () => {
  const layer = useSyncExternalStore(stub.subscribe, liveLayer);
  // A deleted layer unmounts its pane, which flushes the rows' drafts.
  return layer ? <RegionalGuidanceConceptsSection engine={stub.engine as never} layer={layer} /> : null;
};

const storedLora = (base: string) => ({
  isEnabled: true,
  model: { base, key: 'ink', name: 'Ink Wash', type: 'lora' },
  weight: 0.5,
});

const render = async (
  base: string,
  fields: Record<string, unknown> = {},
  options: { gestureActive?: boolean } = {}
) => {
  catalog.mainModel = { base, key: 'main', name: 'Main', type: 'main' };
  catalog.models = [{ base, key: 'ink', name: 'Ink Wash', type: 'lora' } as ModelConfig];
  stub = createStructuralEngineStub(
    Object.assign(options, { layers: [layerContract('rg-1', 'regional_guidance', fields)] })
  );
  applyThemeToRoot('classic');
  host = document.createElement('div');
  host.style.width = '260px';
  document.body.append(host);
  root = createRoot(host);
  await act(() => {
    root?.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <Live />
        </ChakraProvider>
      </I18nextProvider>
    );
  });
};

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  notify.error.mockClear();
});

const slider = (name: string) => page.getByRole('slider', { name });
const borderSlider = () => slider('widgets.layers.regionalGuidance.transition');
const weightSlider = () => slider('widgets.generate.weight').element() as HTMLElement;
const raiseWeight = async () => {
  weightSlider().focus();
  await userEvent.keyboard('{ArrowRight}');
};
const removeButton = () => page.getByRole('button', { name: 'widgets.generate.removeConceptNamed' });

describe('RegionalGuidanceConceptsSection', () => {
  it('adds, reweights and removes a concept, each as one undo step', async () => {
    await render('sdxl');
    await act(() => page.getByRole('button', { name: 'pick' }).click());

    expect(liveLayer().loras).toEqual([
      { isEnabled: true, model: { base: 'sdxl', key: 'ink', name: 'Ink Wash', type: 'lora' }, weight: 0.75 },
    ]);
    expect(borderSlider().query()).toBeNull();

    await act(async () => {
      (slider('widgets.generate.weight').element() as HTMLElement).focus();
      await userEvent.keyboard('{ArrowRight}');
      flushWorkbenchDrafts();
    });
    const weight = liveLayer().loras![0]!.weight;
    expect(weight).toBeGreaterThan(0.75);

    await act(async () => {
      await stub.engine.history.undo();
    });
    expect(liveLayer().loras![0]!.weight).toBe(0.75);

    await act(() => removeButton().click());
    expect(liveLayer()).not.toHaveProperty('loras');
    await act(async () => {
      await stub.engine.history.undo();
    });
    expect(liveLayer().loras).toHaveLength(1);
    await act(async () => {
      await stub.engine.history.undo();
    });
    expect(liveLayer()).not.toHaveProperty('loras');
  });

  it('offers the border settings on Z-Image', async () => {
    await render('z-image');
    await act(() => page.getByRole('button', { name: 'pick' }).click());

    await act(async () => {
      (borderSlider().element() as HTMLElement).focus();
      await userEvent.keyboard('{ArrowRight}');
    });
    (borderSlider().element() as HTMLElement).blur();

    await expect.poll(() => liveLayer().loraBorder).toEqual({ separation: 1, transition: 0.11 });
    await expect.element(slider('widgets.layers.regionalGuidance.separation')).toBeVisible();
    await act(async () => {
      await stub.engine.history.undo();
    });
    expect(liveLayer()).not.toHaveProperty('loraBorder');
  });

  it('keeps a weight the canvas was too busy for, and applies it at the next flush', async () => {
    const options = { gestureActive: false };
    await render('sdxl', { loras: [storedLora('sdxl')] }, options);

    options.gestureActive = true;
    await act(async () => {
      await raiseWeight();
      flushWorkbenchDrafts();
    });
    expect(liveLayer().loras![0]!.weight).toBe(0.5);
    const typed = weightSlider().getAttribute('aria-valuenow');
    expect(Number(typed)).toBeGreaterThan(0.5);

    options.gestureActive = false;
    await act(() => flushWorkbenchDrafts());
    expect(liveLayer().loras![0]!.weight).toBe(Number(typed));
  });

  it('shows the stored weight again when a locked layer refuses the typed one', async () => {
    await render('sdxl', { isLocked: true, loras: [storedLora('sdxl')] });

    await act(async () => {
      await raiseWeight();
      flushWorkbenchDrafts();
    });

    expect(liveLayer().loras![0]!.weight).toBe(0.5);
    await expect.poll(() => weightSlider().getAttribute('aria-valuenow')).toBe('0.5');
    expect(notify.error).toHaveBeenCalledTimes(1);
  });

  it('says nothing when the layer is gone before a typed weight is flushed', async () => {
    await render('sdxl', { loras: [storedLora('sdxl')] });

    await act(async () => {
      await raiseWeight();
      const edit = stub.engine.document.model().prepare({ ids: ['rg-1'], type: 'remove' });
      if (edit.status !== 'prepared') {
        throw new Error(edit.status);
      }
      stub.engine.layers.commitPrepared('Delete', edit.edit);
    });

    expect(notify.error).not.toHaveBeenCalled();
  });

  it('writes a weight onto the layer as it is when the weight is flushed', async () => {
    await render('sdxl', { loras: [storedLora('sdxl')] });

    await act(async () => {
      await raiseWeight();
      const edit = stub.engine.document.model().prepare({
        config: { layerType: 'regional_guidance', loras: [{ ...storedLora('sdxl'), isEnabled: false }] },
        id: 'rg-1',
        type: 'patch-config',
      });
      if (edit.status !== 'prepared') {
        throw new Error(edit.status);
      }
      stub.engine.layers.commitPrepared('Concepts', edit.edit);
      flushWorkbenchDrafts();
    });

    expect(liveLayer().loras![0]).toMatchObject({ isEnabled: false });
    expect(liveLayer().loras![0]!.weight).toBeGreaterThan(0.5);
  });

  it('shows nothing for a model without region concepts until the layer holds one, which stays removable', async () => {
    await render('sd-1');
    expect(host!.textContent).toBe('');
    await act(() => root?.unmount());
    host?.remove();

    await render('sd-1', { loras: [storedLora('sdxl')] });
    await expect.element(page.getByText('widgets.layers.regionalGuidance.conceptsUnsupported')).toBeVisible();
    await act(() => removeButton().click());
    expect(liveLayer()).not.toHaveProperty('loras');
  });

  it('says the main prompt is used only while a concept that takes part has no prompt beside it', async () => {
    const note = () => host!.textContent.includes('widgets.layers.regionalGuidance.conceptsMainPrompt');

    await render('sdxl', { loras: [storedLora('sdxl')], positivePrompt: null });
    expect(note()).toBe(true);
    await act(() => root?.unmount());
    host?.remove();

    await render('sdxl', { loras: [{ ...storedLora('sdxl'), weight: 0 }], positivePrompt: null });
    expect(note()).toBe(false);
  });
});
