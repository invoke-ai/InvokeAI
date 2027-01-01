import type { WidgetRegion } from '@workbench/layoutContracts';
import type { Project } from '@workbench/projectContracts';
import type {
  NormalizedWidgetManifest,
  RegisteredWidget,
  WidgetInstanceContract,
  WidgetTypeId,
} from '@workbench/widgetContracts';
import type { WorkbenchAction } from '@workbench/workbenchState.testing';
import type { WorkbenchWidgetCommands } from '@workbench/workbenchStore';

import { DEFAULT_LOGGING_CONFIG } from '@platform/logging/contracts';
import { configureLogging, getLogSnapshot, resetLogging } from '@platform/logging/logger';
import { createExtensionRegistry } from '@workbench/extensions/extensionRegistry';
import { createWidgetImplementationResource } from '@workbench/widgetImplementationResource';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { cloneWidgetRuntimeState, createWidgetRuntime, getProjectWidgetRuntimeState } from './createWidgetRuntime';

const TestIcon = () => null;
const TestView = () => null;

const createWidget = (
  overrides: Partial<NormalizedWidgetManifest> & Pick<NormalizedWidgetManifest, 'id' | 'label'>
): RegisteredWidget => ({
  implementation: createWidgetImplementationResource(overrides.id, () => Promise.resolve({ view: TestView })),
  manifest: {
    apiVersion: 1,
    allowMultiple: false,
    allowedRegions: ['left', 'right', 'center', 'bottom'],
    bottomPanel: 'expandable',
    centerPlacement: 'view',
    failurePolicy: { isolateRenderFailure: true, onRegistrationFailure: 'disable' },
    icon: TestIcon,
    load: () => Promise.resolve({ view: TestView }),
    state: { createInitial: () => ({}), persistence: 'project', version: 1 },
    version: 1,
    ...overrides,
  },
  status: 'enabled',
});

const createInstance = (id = 'alpha', typeId: WidgetTypeId = 'alpha'): WidgetInstanceContract => ({
  createdAt: '2026-01-01T00:00:00.000Z',
  id,
  state: { id: typeId, label: typeId, values: { current: true }, version: 1 },
  typeId,
});

const createDispatch = () => {
  const actions: WorkbenchAction[] = [];
  const dispatch = (action: WorkbenchAction): void => {
    actions.push(action);
  };

  const widgets: WorkbenchWidgetCommands = {
    clearInstanceValues: (instanceId, keys, projectId) =>
      dispatch({ instanceId, keys, projectId, type: 'clearWidgetInstanceValues' }),
    dockFloating: (instanceId) => dispatch({ instanceId, type: 'dockFloatingWidget' }),
    closeFloating: (instanceId) => dispatch({ instanceId, type: 'closeFloatingWidget' }),
    float: (instanceId, region) =>
      dispatch(region ? { instanceId, region, type: 'floatWidget' } : { instanceId, type: 'floatWidget' }),
    raiseFloating: (instanceId) => dispatch({ instanceId, type: 'raiseFloatingWidget' }),
    move: (options) => dispatch({ ...options, type: 'moveWidgetInstance' }),
    setAlignment: (options) => dispatch({ ...options, type: 'setWidgetInstanceAlignment' }),
    open: (options) => dispatch({ ...options, type: 'openRegionWidget' }),
    patchInstanceValues: (instanceId, values, projectId) =>
      dispatch({ instanceId, projectId, type: 'patchWidgetInstanceValues', values }),
    patchValues: vi.fn(),
    reorder: (options) => dispatch({ ...options, type: 'reorderWidgetInstances' }),
    revealFloating: (instanceId) => dispatch({ instanceId, type: 'revealFloatingWidget' }),
    select: (options) => dispatch({ ...options, type: 'selectRegionWidget' }),
    setFloatingGeometry: (instanceId, geometry) =>
      dispatch({ instanceId, type: 'setFloatingWidgetGeometry', ...geometry }),
    setFloatingMode: (instanceId, mode) => dispatch({ instanceId, mode, type: 'setFloatingWidgetMode' }),
    setInstanceValues: (instanceId, values, projectId) =>
      dispatch({ instanceId, projectId, type: 'setWidgetInstanceValues', values }),
    toggle: (options) => dispatch({ ...options, type: 'toggleRegionWidget' }),
  };

  return { actions, widgets };
};

const createStateApi = () => ({
  getSnapshot: () => ({ current: true }),
  patch: vi.fn(),
  set: vi.fn(),
  useSelector: vi.fn(),
});

const createRegistry =
  (widgetsByRegion: Partial<Record<WidgetRegion, RegisteredWidget[]>>) =>
  (region: WidgetRegion): RegisteredWidget[] =>
    widgetsByRegion[region] ?? [];

const createPlacementProject = (
  overrides: Partial<Pick<Project, 'widgetInstances' | 'widgetRegions'>> = {}
): Pick<Project, 'widgetInstances' | 'widgetRegions'> & { projectId: string } => ({
  projectId: 'project-1',
  widgetInstances: {
    alpha: createInstance('alpha'),
    beta: createInstance('beta', 'beta'),
    ...overrides.widgetInstances,
  },
  widgetRegions: {
    bottom: { activeInstanceId: 'alpha', instanceIds: [], isCollapsed: false, sizePx: 240 },
    center: { activeInstanceId: 'alpha', instanceIds: [], isCollapsed: false, sizePx: 240 },
    left: { activeInstanceId: 'alpha', instanceIds: [], isCollapsed: false, sizePx: 240 },
    right: { activeInstanceId: 'alpha', instanceIds: ['alpha'], isCollapsed: false, sizePx: 240 },
    ...overrides.widgetRegions,
  },
});

describe('createWidgetRuntime', () => {
  beforeEach(() => {
    resetLogging();
    configureLogging({ ...DEFAULT_LOGGING_CONFIG, level: 'trace', namespaces: ['workflows'] });
  });

  it('deep clones runtime state snapshots', () => {
    const values = { nested: { mutable: 'before' }, tags: ['before'] };
    const snapshot = cloneWidgetRuntimeState(values);

    values.nested.mutable = 'after';
    values.tags[0] = 'after';

    expect(snapshot).toEqual({ nested: { mutable: 'before' }, tags: ['before'] });
  });

  it('returns an empty runtime state snapshot when the scoped project is missing', () => {
    expect(getProjectWidgetRuntimeState({ projects: [], scopedDefaults: {} }, 'missing-project', 'generate')).toEqual(
      {}
    );
  });

  it('exposes widget state reads and writes through the state namespace', () => {
    const { actions, widgets } = createDispatch();
    const state = createStateApi();
    const runtime = createWidgetRuntime({
      extensions: createExtensionRegistry(),
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance(),
      getPlacementProject: () => createPlacementProject(),
      projectId: 'project-1',
      region: 'right',
      state,
    });

    runtime.state.patch({ next: true });
    runtime.state.set({ replaced: true });

    expect(actions).toEqual([]);
    expect(state.getSnapshot()).toEqual({ current: true });
    expect(state.patch).toHaveBeenCalledWith({ next: true });
    expect(state.set).toHaveBeenCalledWith({ replaced: true });
  });

  it('binds diagnostics to the current widget source', () => {
    const { widgets } = createDispatch();
    const runtime = createWidgetRuntime({
      extensions: createExtensionRegistry(),
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance('workflow:center', 'workflow'),
      getPlacementProject: () => createPlacementProject(),
      projectId: 'project-1',
      region: 'center',
      state: createStateApi(),
    });

    runtime.diagnostics.logger('workflows').info('Widget rendered');

    expect(getLogSnapshot().entries).toMatchObject([
      {
        level: 'info',
        message: 'Widget rendered',
        namespace: 'workflows',
        source: {
          area: 'workflow',
          namespace: 'workflows',
          projectId: 'project-1',
          widget: { instanceId: 'workflow:center', region: 'center', typeId: 'workflow' },
        },
      },
    ]);
  });

  it('opens widgets through canonical validation and seeded initial values', () => {
    const { actions, widgets } = createDispatch();
    const createInitial = vi.fn(() => ({ seeded: true }));
    const runtime = createWidgetRuntime({
      extensions: createExtensionRegistry(),
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({
        bottom: [createWidget({ bottomPanel: 'tooltip', id: 'tooltip-widget', label: 'Tooltip Widget' })],
        center: [createWidget({ centerPlacement: 'toolbar', id: 'toolbar-widget', label: 'Toolbar Widget' })],
        right: [
          createWidget({
            id: 'panel-widget',
            label: 'Panel Widget',
            state: { createInitial, persistence: 'project', version: 1 },
          }),
        ],
      }),
      instance: createInstance(),
      getPlacementProject: () => createPlacementProject(),
      projectId: 'project-1',
      region: 'right',
      state: createStateApi(),
    });

    expect(runtime.workbench.openWidget('panel-widget', { preferredRegions: ['right'] })).toEqual({
      ok: true,
      region: 'right',
    });
    expect(runtime.workbench.openWidget('tooltip-widget', { preferredRegions: ['bottom'] })).toEqual({
      ok: false,
      reason: 'unavailable',
    });
    expect(runtime.workbench.openWidget('toolbar-widget', { preferredRegions: ['center'] })).toEqual({
      ok: false,
      reason: 'unavailable',
    });
    expect(runtime.workbench.openWidget('missing-widget', { preferredRegions: ['right'] })).toEqual({
      ok: false,
      reason: 'unavailable',
    });

    expect(createInitial).toHaveBeenCalledTimes(1);
    expect(actions).toEqual([
      {
        createNew: undefined,
        initialValues: { seeded: true },
        projectId: 'project-1',
        region: 'right',
        type: 'openRegionWidget',
        widgetId: 'panel-widget',
      },
    ]);
  });

  it('dispatches own-region close and reveal actions against the placements current when they run', () => {
    const { actions, widgets } = createDispatch();
    const placedIn = (bottom: string[]) =>
      createPlacementProject({
        widgetRegions: {
          bottom: { activeInstanceId: 'alpha', instanceIds: bottom, isCollapsed: false, sizePx: 240 },
          center: { activeInstanceId: 'alpha', instanceIds: [], isCollapsed: false, sizePx: 240 },
          left: { activeInstanceId: 'alpha', instanceIds: [], isCollapsed: false, sizePx: 240 },
          right: { activeInstanceId: 'alpha', instanceIds: [], isCollapsed: false, sizePx: 240 },
        },
      });
    let placement = placedIn(['alpha']);
    const runtime = createWidgetRuntime({
      extensions: createExtensionRegistry(),
      widgets,
      getWidgetById: (typeId) => createWidget({ id: typeId, label: typeId }),
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance(),
      getPlacementProject: () => placement,
      projectId: 'project-1',
      region: 'bottom',
      state: createStateApi(),
    });
    placement = placedIn(['alpha', 'beta']);

    expect(runtime.workbench.revealWidgetInstance('beta')).toEqual({ ok: true, region: 'bottom' });
    expect(runtime.workbench.closeWidgetInstance('beta')).toEqual({ ok: true, region: 'bottom' });
    expect(actions).toEqual([
      { projectId: 'project-1', region: 'bottom', type: 'selectRegionWidget', widgetId: 'beta' },
      { projectId: 'project-1', region: 'bottom', type: 'toggleRegionWidget', widgetId: 'beta' },
    ]);
  });

  it('refuses placement commands once its project has closed', () => {
    const { actions, widgets } = createDispatch();
    let placement: ReturnType<typeof createPlacementProject> | null = createPlacementProject();
    const runtime = createWidgetRuntime({
      extensions: createExtensionRegistry(),
      widgets,
      getWidgetById: (typeId) => createWidget({ id: typeId, label: typeId }),
      getWidgetsForRegion: createRegistry({ right: [createWidget({ id: 'panel-widget', label: 'Panel Widget' })] }),
      instance: createInstance(),
      getPlacementProject: () => placement,
      projectId: 'project-1',
      region: 'right',
      state: createStateApi(),
    });
    placement = null;

    expect(runtime.workbench.closeWidgetInstance('alpha')).toEqual({ ok: false, reason: 'unavailable' });
    expect(runtime.workbench.revealWidgetInstance('alpha')).toEqual({ ok: false, reason: 'unavailable' });
    expect(runtime.workbench.openWidget('panel-widget', { preferredRegions: ['right'] })).toEqual({
      ok: false,
      reason: 'unavailable',
    });
    expect(actions).toEqual([]);
  });

  it('returns unsupported for cross-region close and reveal', () => {
    const { actions, widgets } = createDispatch();
    const runtime = createWidgetRuntime({
      extensions: createExtensionRegistry(),
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance(),
      getPlacementProject: () => createPlacementProject(),
      projectId: 'project-1',
      region: 'right',
      state: createStateApi(),
    });

    expect(runtime.workbench.revealWidgetInstance('beta')).toEqual({ ok: false, reason: 'unsupported' });
    expect(runtime.workbench.closeWidgetInstance('beta')).toEqual({ ok: false, reason: 'unsupported' });
    expect(actions).toEqual([]);
  });

  it('executes commands registered by the current widget source', async () => {
    const { widgets } = createDispatch();
    const extensions = createExtensionRegistry();
    const alphaRuntime = createWidgetRuntime({
      extensions,
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance('alpha', 'test-widget'),
      getPlacementProject: () => createPlacementProject(),
      projectId: 'project-1',
      region: 'right',
      state: createStateApi(),
    });
    const betaRuntime = createWidgetRuntime({
      extensions,
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance('beta', 'test-widget'),
      getPlacementProject: () => createPlacementProject(),
      projectId: 'project-1',
      region: 'right',
      state: createStateApi(),
    });
    const disposeAlpha = alphaRuntime.commands.register({
      handler: () => 'alpha',
      id: 'test-widget.shared-command',
      title: 'Shared command',
    });
    const disposeBeta = betaRuntime.commands.register({
      handler: () => 'beta',
      id: 'test-widget.shared-command',
      title: 'Shared command',
    });

    await expect(alphaRuntime.commands.execute('test-widget.shared-command')).resolves.toBe('alpha');
    await expect(betaRuntime.commands.execute('test-widget.shared-command')).resolves.toBe('beta');

    disposeAlpha();
    disposeBeta();
  });

  it('does not execute commands registered by the same widget instance in another project', async () => {
    const { widgets } = createDispatch();
    const extensions = createExtensionRegistry();
    const projectOneRuntime = createWidgetRuntime({
      extensions,
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance('alpha', 'test-widget'),
      getPlacementProject: () => createPlacementProject({}),
      projectId: 'project-1',
      region: 'right',
      state: createStateApi(),
    });
    const projectTwoRuntime = createWidgetRuntime({
      extensions,
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance('alpha', 'test-widget'),
      getPlacementProject: () => ({ ...createPlacementProject({}), projectId: 'project-2' }),
      projectId: 'project-2',
      region: 'right',
      state: createStateApi(),
    });
    const disposeOne = projectOneRuntime.commands.register({
      handler: () => 'project-1',
      id: 'test-widget.project-command',
      title: 'Project command',
    });
    const disposeTwo = projectTwoRuntime.commands.register({
      handler: () => 'project-2',
      id: 'test-widget.project-command',
      title: 'Project command',
    });

    await expect(projectOneRuntime.commands.execute('test-widget.project-command')).resolves.toBe('project-1');
    await expect(projectTwoRuntime.commands.execute('test-widget.project-command')).resolves.toBe('project-2');

    disposeOne();
    disposeTwo();
  });

  it('scopes palette and search registrations to the widget source', () => {
    const { widgets } = createDispatch();
    const extensions = createExtensionRegistry();
    const runtime = createWidgetRuntime({
      extensions,
      widgets,
      getWidgetById: () => undefined,
      getWidgetsForRegion: createRegistry({}),
      instance: createInstance('alpha', 'test-widget'),
      getPlacementProject: () => createPlacementProject(),
      projectId: 'project-1',
      region: 'right',
      state: createStateApi(),
    });

    runtime.palette.register({ commandId: 'test-widget.palette-command', title: 'Palette entry' });
    runtime.search.registerProvider({ id: 'test-widget.search', label: 'Search', search: () => [] });

    const expectedSource = expect.objectContaining({ instanceId: 'alpha', typeId: 'test-widget' });
    expect(extensions.stores.palette.list()).toEqual([expect.objectContaining({ source: expectedSource })]);
    expect(extensions.stores.search.list()).toEqual([expect.objectContaining({ source: expectedSource })]);
  });
});
