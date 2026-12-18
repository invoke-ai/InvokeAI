import type { GalleryBoard } from '@features/gallery/contracts';
import type { GenerateWidgetValues, MainModelConfig } from '@features/generation/contracts';
import type { CanvasControlLayerContract } from '@workbench/canvas-engine/api';
import type { Project } from '@workbench/projectContracts';
import type * as settingsStoreModule from '@workbench/settings/store';
import type { ReactNode } from 'react';

import { galleryBoardsOptions } from '@features/gallery/queries';
import { getDefaultGenerateSettings } from '@features/generation/settings';
import {
  resetArchitectureCapabilities,
  setArchitectureCapabilities,
} from '@features/models/core/architectureCapabilities';
import { architectureCapabilitiesFixture } from '@features/models/core/architectureCapabilities.testing';
import { queryClient } from '@platform/query/client';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';

const harness = vi.hoisted(() => ({
  project: null as unknown,
  listeners: new Set<() => void>(),
  submit: vi.fn((_args: Record<string, unknown>) => Promise.resolve()),
  useDynamicPrompts: vi.fn((prompt: string, config: { enabled: boolean } | null) => {
    const isDynamic = config?.enabled === true && prompt.includes('{');

    return {
      count: isDynamic ? prompt.split('|').length : 1,
      error: null,
      isDynamic,
      isError: false,
      isLoading: false,
      prompts: [],
    };
  }),
}));

const templates = vi.hoisted(() => {
  type Snapshot = { error: string | null; status: string; templates: Record<string, unknown> };
  const loading: Snapshot = { error: null, status: 'loading', templates: {} };
  const listeners = new Set<() => void>();
  let snapshot = loading;

  return {
    get: () => snapshot,
    reset: () => {
      snapshot = loading;
    },
    set: (next: Snapshot) => {
      snapshot = next;
      listeners.forEach((listener) => listener());
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
});

const preferences = vi.hoisted(() => {
  const listeners = new Set<() => void>();
  let controlModelMemory: Record<string, string> = {};

  return {
    get: () => controlModelMemory,
    reset: () => {
      controlModelMemory = {};
    },
    set: (next: Record<string, string>) => {
      controlModelMemory = next;
      listeners.forEach((listener) => listener());
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
});

vi.mock('@features/generation/react', () => ({ useDynamicPrompts: harness.useDynamicPrompts }));
vi.mock('@features/models', () => ({
  ensureModelsLoaded: () => Promise.resolve(),
  // One snapshot object, as the real store hands out. A fresh `models` array per render would change an input React
  // Compiler memoises the route on, and re-resolve it by accident.
  useModelsSelector: (selector: (snapshot: unknown) => unknown) => selector(modelsSnapshot),
}));
vi.mock('@features/workflow/react', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getInvocationTemplatesSnapshot: () => templates.get(),
  subscribeInvocationTemplates: templates.subscribe,
}));
vi.mock('@workbench/settings/store', async (importOriginal) => {
  const actual = await importOriginal<typeof settingsStoreModule>();
  return {
    ...actual,
    getWorkbenchPreferences: () => ({ ...actual.getWorkbenchPreferences(), controlModelMemory: preferences.get() }),
    subscribeWorkbenchPreferences: (listener: () => void) => preferences.subscribe(listener),
  };
});
vi.mock('@workbench/activeInvocationSubmission', () => ({ submitActiveInvocation: harness.submit }));
vi.mock('@workbench/invocationPreparation', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  useIsInvocationPreparing: () => false,
}));
vi.mock('@workbench/WorkbenchContext', () => ({
  useActiveProjectSelector: (selector: (project: Project) => unknown) => selector(harness.project as Project),
  useWorkbenchCommands: () => ({}),
  useWorkbenchQueries: () => ({ getSnapshot: () => ({ activeProject: harness.project, scopedDefaults: {} }) }),
  useWorkbenchSelector: (selector: (snapshot: unknown) => unknown) =>
    selector({ backendConnection: { status: 'connected' } }),
  useWorkbenchSubscription: () => subscribeHarness,
}));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));

import { stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { claimVideoInvoke } from '@workbench/invocationPreparation';
import { createInitialWorkbenchState, workbenchReducer } from '@workbench/workbenchState.testing';

import { useInvocationState } from './useInvocationState';

const sdxlModel: MainModelConfig = { base: 'sdxl', key: 'sdxl-model', name: 'SDXL', type: 'main' };
const depthModel = (key: string) => ({ base: 'sdxl', key, name: key, type: 'controlnet' });
const subscribeHarness = (listener: () => void) => {
  harness.listeners.add(listener);
  return () => harness.listeners.delete(listener);
};
const modelsSnapshot = {
  models: [sdxlModel, depthModel('sdxl-depth-a'), depthModel('sdxl-depth-b')],
  status: 'loaded',
};

const activeProject = (state: ReturnType<typeof createInitialWorkbenchState>): Project =>
  state.projects.find((candidate) => candidate.id === state.activeProjectId)!;

const buildGenerateProject = (): Project => {
  setArchitectureCapabilities(architectureCapabilitiesFixture);
  const values: GenerateWidgetValues = {
    ...getDefaultGenerateSettings(sdxlModel),
    model: sdxlModel,
    modelKey: sdxlModel.key,
    positivePrompt: 'a landscape',
  };
  resetArchitectureCapabilities();

  return activeProject(workbenchReducer(createInitialWorkbenchState(), { type: 'setGenerateSettings', values }));
};

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement | null = null;
let root: Root | null = null;

const Probe = ({ sourceId }: { sourceId?: 'video' }): ReactNode => {
  const state = useInvocationState({ sourceId });

  return (
    <>
      <span
        data-batch-count={state.batchCount}
        data-destination={state.invocation.destination}
        data-issue-targets={state.issues.map((issue) => issue.target.kind).join(' ')}
        data-prompt-count={state.promptExpansion.count}
        data-testid="reasons"
      >
        {state.issues.map((issue) => issue.message).join(' | ')}
      </span>
      <span data-testid="issue-layers">
        {state.issues.map(({ target }) => (target.kind === 'layer' ? target.layerId : '-')).join(' | ')}
      </span>
      <button data-testid="invoke-front" type="button" onClick={() => void state.invoke({ prepend: true })}>
        Invoke front
      </button>
      <button data-testid="invoke" type="button" onClick={() => void state.invoke()}>
        Invoke
      </button>
    </>
  );
};

const renderProbe = async (project: Project, sourceId?: 'video') => {
  harness.project = project;
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() => {
    root?.render(<Probe sourceId={sourceId} />);
  });
};

const blockingReasons = (): string => host?.querySelector('[data-testid="reasons"]')?.textContent ?? '';

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
  resetArchitectureCapabilities();
  templates.reset();
  preferences.reset();
});

describe('useInvocationState and the architecture capability table', () => {
  it('stops blocking Invoke as soon as a retried load succeeds', async () => {
    await renderProbe(buildGenerateProject());

    expect(blockingReasons()).toBe('widgets.generate.issues.capabilitiesUnavailable');

    await act(() => {
      setArchitectureCapabilities(architectureCapabilitiesFixture);
    });

    expect(blockingReasons()).toBe('');
  });
});

describe('useInvocationState and the workflow node templates', () => {
  it('re-resolves a workflow route when the templates finish loading after the capability table', async () => {
    setArchitectureCapabilities(architectureCapabilitiesFixture);
    await renderProbe(
      activeProject(
        workbenchReducer(createInitialWorkbenchState(), { sourceId: 'workflow', type: 'setInvocationSource' })
      )
    );

    expect(blockingReasons()).toContain('nodes.readiness.templatesLoading');

    await act(() => {
      templates.set({ error: null, status: 'loaded', templates: {} });
    });

    expect(blockingReasons()).not.toContain('nodes.readiness.templatesLoading');
  });

  it("reports the workflow widget's own iteration count for a workflow route", async () => {
    setArchitectureCapabilities(architectureCapabilitiesFixture);
    let state = workbenchReducer(createInitialWorkbenchState(), { sourceId: 'workflow', type: 'setInvocationSource' });
    state = workbenchReducer(state, { type: 'patchWidgetValues', values: { batchCount: 5 }, widgetId: 'generate' });
    state = workbenchReducer(state, { type: 'patchWidgetValues', values: { batchCount: 3 }, widgetId: 'workflow' });
    await renderProbe(activeProject(state));

    expect(host?.querySelector('[data-testid="reasons"]')?.getAttribute('data-batch-count')).toBe('3');
  });
});

describe('useInvocationState and the boards Auto can name', () => {
  const boardTemplate = { name: 'board', required: true, title: 'Board', type: { name: 'BoardField' } };
  const team = { archived: false, id: 'team', isInbox: false, kind: 'board', name: 'Team', projectId: null };
  const buildBoardedProject = (autoAddBoardId: string): Project => {
    let state = workbenchReducer(createInitialWorkbenchState(), { presetId: 'automate', type: 'applyPreset' });
    state = workbenchReducer(state, {
      action: {
        node: {
          data: {
            inputs: { board: { label: '', name: 'board', value: 'auto' } },
            isIntermediate: true,
            isOpen: true,
            label: '',
            nodePack: 'invokeai',
            notes: '',
            type: 'boarded',
            useCache: true,
            version: '1.0.0',
          },
          id: 'boarded',
          position: { x: 0, y: 0 },
          type: 'invocation',
        },
        type: 'addNode',
      },
      type: 'applyWorkflowAction',
    });
    state = workbenchReducer(state, { sourceId: 'workflow', type: 'setInvocationSource' });

    return activeProject(
      workbenchReducer(state, { type: 'patchWidgetValues', values: { autoAddBoardId }, widgetId: 'gallery' })
    );
  };

  afterEach(() => queryClient.clear());

  it('re-resolves a required board on Auto as listings rule on the board, and as "Saving to" changes', async () => {
    setArchitectureCapabilities(architectureCapabilitiesFixture);
    templates.set({
      error: null,
      status: 'loaded',
      templates: { boarded: { inputs: { board: boardTemplate }, outputs: {}, title: 'Boarded', type: 'boarded' } },
    });
    const live = galleryBoardsOptions().queryKey;
    const everyBoard = galleryBoardsOptions({ includeArchived: true }).queryKey;

    await renderProbe(buildBoardedProject('team'));
    expect(blockingReasons()).toBe('');

    // Explicit times: the newest listing decides, and writes within one millisecond tie.
    // A live listing leaves out archived boards, so one without the board has not ruled on it.
    await act(() => void queryClient.setQueryData(live, [], { updatedAt: 1 }));
    expect(blockingReasons()).toBe('');

    await act(() => void queryClient.setQueryData(everyBoard, [], { updatedAt: 2 }));
    expect(blockingReasons()).toBe('nodes.readiness.missingInput');

    await act(() => void queryClient.setQueryData(everyBoard, [team] as GalleryBoard[], { updatedAt: 3 }));
    expect(blockingReasons()).toBe('');

    await act(() => {
      harness.project = buildBoardedProject('none');
      harness.listeners.forEach((listener) => listener());
    });
    expect(blockingReasons()).toBe('nodes.readiness.missingInput');
  });
});

describe('useInvocationState invoke', () => {
  it('forwards a front-of-queue request to the submission, and leaves it out otherwise', async () => {
    harness.submit.mockClear();
    await renderProbe(buildGenerateProject());

    await act(() => host!.querySelector<HTMLButtonElement>('[data-testid="invoke-front"]')!.click());
    await act(() => host!.querySelector<HTMLButtonElement>('[data-testid="invoke"]')!.click());

    expect(harness.submit.mock.calls[0]![0]).toMatchObject({ prepend: true });
    expect(harness.submit.mock.calls[1]![0].prepend).toBeUndefined();
  });
});

describe('useInvocationState and the remembered control-model picks', () => {
  it('re-resolves a canvas route when a remembered pick settles a choice between control models', async () => {
    const depthLayer: CanvasControlLayerContract = {
      adapter: { beginEndStepPct: [0, 0.75], controlMode: 'balanced', kind: 'controlnet', model: null, weight: 0.75 },
      blendMode: 'normal',
      controlType: 'depth',
      detection: null,
      id: 'depth-layer',
      isEnabled: true,
      isLocked: false,
      name: 'Depth 1',
      opacity: 1,
      source: { image: { height: 64, imageName: 'depth.png', width: 64 }, type: 'image' },
      transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
      type: 'control',
      withTransparencyEffect: true,
    };
    const project = buildGenerateProject();
    setArchitectureCapabilities(architectureCapabilitiesFixture);
    await renderProbe({
      ...project,
      canvas: { ...project.canvas, document: { ...project.canvas.document, stacks: stacksFrom([depthLayer]) } },
      invocation: { ...project.invocation, sourceId: 'canvas' },
    });

    expect(blockingReasons()).toContain('widgets.layers.control.invalidLayer');
    const layers = host!.querySelector('[data-testid="issue-layers"]')!.textContent!.split(' | ');
    expect(layers.filter((layerId) => layerId !== '-')).toEqual(['depth-layer']);
    expect(blockingReasons().split(' | ')[layers.indexOf('depth-layer')]).toContain(
      'widgets.layers.control.invalidLayer'
    );

    await act(() => {
      preferences.set({ 'sdxl:depth': 'sdxl-depth-b' });
    });

    expect(blockingReasons()).not.toContain('widgets.layers.control.invalidLayer');
  });
});

describe('useInvocationState and Video dynamic prompts', () => {
  it('fixes the Video dialog route to Gallery without offering a global destination fix', async () => {
    const project = buildGenerateProject();
    project.invocation = { sourceId: 'generate', sourceLocked: true, destination: 'canvas', destinationLocked: true };
    await renderProbe(project, 'video');
    expect(host?.querySelector('[data-testid="reasons"]')?.getAttribute('data-destination')).toBe('gallery');
    expect(host?.querySelector('[data-testid="reasons"]')?.getAttribute('data-issue-targets')).not.toContain(
      'destination'
    );
    expect(project.invocation.destination).toBe('canvas');
  });

  it('blocks the Video editor route until a timeline takes the run, then follows its claim', async () => {
    let state = workbenchReducer(createInitialWorkbenchState(), {
      region: 'left',
      type: 'toggleRegionWidget',
      widgetId: 'video',
    });
    state = workbenchReducer(state, { region: 'bottom', type: 'toggleRegionWidget', widgetId: 'timeline' });
    state = workbenchReducer(state, { sourceId: 'video', type: 'setInvocationSource' });
    state = workbenchReducer(state, { destination: 'timeline', type: 'setInvocationDestination' });
    await renderProbe(activeProject(state));

    // Placed, but no timeline on screen to take the run.
    expect(blockingReasons()).toContain('topbar.invoke.routeIssues.timelineHidden');

    let release = () => {};
    await act(() => {
      release = claimVideoInvoke({
        description: 'into a region',
        run: () => Promise.resolve(),
        unavailableReason: 'needs a model',
      });
    });
    expect(blockingReasons()).toContain('needs a model');
    expect(blockingReasons()).not.toContain('timelineHidden');
    await act(() => release());
  });

  const renderVideo = async (videoValues: Record<string, unknown>) => {
    setArchitectureCapabilities(architectureCapabilitiesFixture);
    let state = workbenchReducer(createInitialWorkbenchState(), {
      region: 'left',
      type: 'toggleRegionWidget',
      widgetId: 'video',
    });
    state = workbenchReducer(state, {
      type: 'patchWidgetValues',
      values: { positivePrompt: 'a {cat|dog|bird}' },
      widgetId: 'generate',
    });
    state = workbenchReducer(state, { type: 'patchWidgetValues', values: videoValues, widgetId: 'video' });
    state = workbenchReducer(state, { sourceId: 'video', type: 'setInvocationSource' });
    harness.useDynamicPrompts.mockClear();
    await renderProbe(activeProject(state));

    return host?.querySelector('[data-testid="reasons"]')?.getAttribute('data-prompt-count');
  };

  it("counts the Video prompt's expansion with Video's settings, not Generate's prompt", async () => {
    expect(await renderVideo({ positivePrompt: 'a {red|green} fox' })).toBe('2');
    expect(harness.useDynamicPrompts).toHaveBeenLastCalledWith(
      'a {red|green} fox',
      expect.objectContaining({ enabled: true, maxPrompts: 10 })
    );
  });

  it('counts a Video prompt saved before Video expanded prompts as typed', async () => {
    expect(
      await renderVideo({
        dynamicPromptsEnabled: undefined,
        positivePrompt: 'a {red|green} fox',
        positivePromptHeightPx: 96,
      })
    ).toBe('1');
  });
});

describe('useInvocationState and Upscale dynamic prompts', () => {
  const renderUpscale = async (upscaleValues: Record<string, unknown>) => {
    let state = workbenchReducer(createInitialWorkbenchState(), {
      sourceId: 'upscale',
      type: 'patchProjectPromptDraft',
      values: {
        positivePrompt: 'a {cat|dog|bird}',
        promptTemplate: { id: 'film', name: 'Film', negativePrompt: '', positivePrompt: '{prompt}, {grain|haze}' },
      },
    });
    state = workbenchReducer(state, { type: 'patchWidgetValues', values: upscaleValues, widgetId: 'upscale' });
    state = workbenchReducer(state, { sourceId: 'upscale', type: 'setInvocationSource' });
    harness.useDynamicPrompts.mockClear();
    await renderProbe(activeProject(state));

    return host?.querySelector('[data-testid="reasons"]')?.getAttribute('data-prompt-count');
  };

  it('counts the expansion of the prompt Refine shares with Generate, inside its template', async () => {
    expect(await renderUpscale({ mode: 'refine' })).toBe('4');
    expect(harness.useDynamicPrompts).toHaveBeenLastCalledWith(
      'a {cat|dog|bird}, {grain|haze}',
      expect.objectContaining({ enabled: true })
    );
  });

  it('counts one prompt for Model only, which reads none', async () => {
    expect(await renderUpscale({ mode: 'model-only' })).toBe('1');
    expect(harness.useDynamicPrompts).toHaveBeenLastCalledWith(expect.any(String), null);
  });
});
