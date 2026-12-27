/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type * as GalleryModule from '@features/gallery';
import type { GalleryBoard } from '@features/gallery';
import type { CanvasNodeContract } from '@workbench/canvas-engine/api';
import type * as CanvasOperationsModule from '@workbench/canvas-operations/api';
import type { Project } from '@workbench/projectContracts';
import type * as WorkbenchContextModule from '@workbench/WorkbenchContext';

import { ChakraProvider } from '@chakra-ui/react';
import { getGallerySettings } from '@features/gallery/contracts';
import { galleryBoardsOptions, getGalleryListingBoardsQuery } from '@features/gallery/queries';
import { createProjectGraph } from '@features/workflow/utility';
import { closingFrames, recordDialogExit } from '@platform/ui/dialogExit.testing';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createDocumentModel } from '@workbench/canvas-engine/api';
import {
  groupContract,
  layerContract,
  stacksFrom,
} from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { createEmptyCanvasDocument } from '@workbench/canvasMigration';
import { applyCanvasProjectMutation } from '@workbench/canvasProjectMutations';
import { getResolvedProjectWidgetValues } from '@workbench/widgetState';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { createInstance } from 'i18next';
import { act, createRef, useImperativeHandle, useState, type Ref } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import type { LayerRowCommands } from './layerRowCommands';
import type * as RunLayerWorkflowModule from './runLayerWorkflow';
import type * as RunLayerWorkflowDialogModule from './RunLayerWorkflowDialog';

import { projectLayerChildRows } from './layerChildRows';
import { LayerSurfaceHost, type LayerSurfaceEngine, type LayerSurfaceRequest } from './LayerSurfaceHost';
import { buildLayerStackRows } from './layerTreeRows';

const PROJECT_ID = 'surface-project';
const mocks = vi.hoisted(() => ({
  commands: { notifications: { add: vi.fn() }, widgets: { open: () => undefined } },
  layerMenuRender: vi.fn(),
  removedWorkflow: '',
  runLayer: vi.fn<typeof RunLayerWorkflowModule.runLayerWorkflow>(),
  project: null as unknown as Project,
  upload: vi.fn(() => Promise.resolve()),
}));

vi.mock('@features/gallery', async (importOriginal) => {
  const gallery = await importOriginal<typeof GalleryModule>();
  return { ...gallery, galleryTransfers: { ...gallery.galleryTransfers, upload: mocks.upload } };
});

vi.mock('@workbench/WorkbenchContext', async (importOriginal) => ({
  ...(await importOriginal<typeof WorkbenchContextModule>()),
  useActiveProjectId: () => PROJECT_ID,
  useActiveProjectName: () => 'Surface project',
  useActiveProjectSelector: (selector: (project: Project) => unknown) => selector(mocks.project),
  useWidgetValuesSelector: (widgetId: string, selector: (values: Record<string, unknown>) => unknown) =>
    selector(
      Object.values(mocks.project.widgetInstances).find((instance) => instance.typeId === widgetId)?.state.values ?? {}
    ),
  useOptionalWorkbenchCommands: () => mocks.commands,
  useWorkbenchCommands: () => mocks.commands,
  useWorkbenchQueries: () => ({ getProject: () => mocks.project }),
}));
vi.mock('@workbench/canvas-operations/api', async (importOriginal) => ({
  ...(await importOriginal<typeof CanvasOperationsModule>()),
  getCanvasOperations: () => ({}),
}));
vi.mock('./runLayerWorkflow', async (importOriginal) => ({
  ...(await importOriginal<typeof RunLayerWorkflowModule>()),
  runLayerWorkflow: mocks.runLayer,
}));
vi.mock('./RunLayerWorkflowDialog', async (importOriginal) => {
  const document = createProjectGraph('draft', 'Draft');
  const active = {
    canRunWorkflow: false,
    document,
    getRunnableInputs: () => [],
    hasWorkflowBindings: false,
    outputs: [],
  };
  const binding = (name: string) => ({ fieldName: name, label: name, nodeId: 'processor' });
  const choices = [
    active,
    { ...active, document: { ...document, id: 'draft-copy' } },
    {
      canRunWorkflow: true,
      document: { ...document, id: 'retouch', name: 'Retouch' },
      getRunnableInputs: () => [binding('Portrait')],
      hasWorkflowBindings: true,
      outputs: [binding('Result')],
    },
    {
      canRunWorkflow: true,
      document: { ...document, id: 'composite', name: 'Composite' },
      getRunnableInputs: () => [binding('Foreground'), binding('Background')],
      hasWorkflowBindings: true,
      outputs: [binding('Preview'), binding('Final')],
    },
  ];
  const catalog = {
    active,
    canRunWorkflow: true,
    get choices() {
      return mocks.removedWorkflow ? choices.filter((item) => item.document.id !== mocks.removedWorkflow) : choices;
    },
    hasWorkflowBindings: true,
  };
  return {
    ...(await importOriginal<typeof RunLayerWorkflowDialogModule>()),
    useLayerWorkflowAvailability: () => {
      mocks.layerMenuRender();
      return catalog;
    },
  };
});

const i18n = createInstance();
await i18n.use(initReactI18next).init({
  interpolation: { escapeValue: false },
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});

const nodes: CanvasNodeContract[] = [
  layerContract('layer', 'raster', { name: 'Layer' }),
  groupContract('group', [layerContract('child', 'raster', { name: 'Child' })], { name: 'Group' }),
];
const quickSwitch = { bookmarkedLayerId: null as string | null, previousLayerId: 'child' as string | null };
const engine = {
  document: {
    model: () => createDocumentModel(mocks.project.canvas.document, { editRevision: 0, projectId: PROJECT_ID }),
  },
  exports: {
    exportBakedLayerBlob: () => Promise.resolve({ blob: new Blob(['pixels'], { type: 'image/png' }), status: 'ok' }),
    hasExportableLayerContent: () => true,
  },
  interaction: {
    get: (key: string) => (key === 'layerQuickSwitch' ? quickSwitch : false),
    set: (key: string, value: typeof quickSwitch) => {
      if (key === 'layerQuickSwitch') {
        Object.assign(quickSwitch, value);
      }
    },
    subscribe: () => () => undefined,
  },
  layers: { commitPrepared: () => ({ status: 'committed' as const }), endStructuralPreview: () => undefined },
  projectId: PROJECT_ID,
} as unknown as LayerSurfaceEngine;
const anchor = { height: 10, width: 10, x: 40, y: 40 };

const rowCommands = {} as LayerRowCommands;
type OpenSurface = (surface: LayerSurfaceRequest) => void;
const openSurfaceRef = createRef<OpenSurface>();
const openSurface: OpenSurface = (surface) => openSurfaceRef.current!(surface);
const Harness = ({ ref }: { ref: Ref<OpenSurface> }) => {
  const [surface, setSurface] = useState<LayerSurfaceRequest | null>(null);
  useImperativeHandle(ref, () => setSurface, []);
  return (
    <LayerSurfaceHost
      commands={rowCommands}
      document={mocks.project.canvas.document}
      editingLocked={false}
      engine={engine}
      surface={surface}
      onClose={() => setSurface(null)}
    />
  );
};

let host: HTMLDivElement | null = null;
let root: Root | null = null;
let queryClient = new QueryClient();
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(async () => {
  mocks.removedWorkflow = '';
  quickSwitch.bookmarkedLayerId = null;
  quickSwitch.previousLayerId = 'child';
  const initial = { ...createInitialWorkbenchState().projects[0]!, id: PROJECT_ID };
  mocks.project = applyCanvasProjectMutation(initial, {
    document: { ...createEmptyCanvasDocument(), selectedLayerId: null, stacks: stacksFrom(nodes) },
    type: 'replaceCanvasDocument',
  });
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  queryClient = new QueryClient();
  await act(() =>
    root!.render(
      <QueryClientProvider client={queryClient}>
        <I18nextProvider i18n={i18n}>
          <ChakraProvider value={system}>
            <Harness ref={openSurfaceRef} />
          </ChakraProvider>
        </I18nextProvider>
      </QueryClientProvider>
    )
  );
});

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

it.each([
  ['layer', 'Rename layer', 'Rename layer'],
  ['layer', 'Run workflow', 'Run workflow from layer'],
  ['group', 'Rename layer', 'Rename layer'],
] as const)(
  'opens the %s menu "%s" dialog after the menu closes and animates it out on close',
  async (id, item, title) => {
    await act(() => openSurface({ anchor, id, kind: 'menu' }));
    await act(() => page.getByRole('menuitem', { name: item, exact: true }).click());

    await expect.element(page.getByRole('dialog', { name: title })).toBeVisible();
    const dialog = document.querySelector('[role="dialog"]')!;
    expect(dialog).toHaveAttribute('data-state', 'open');

    const frames = closingFrames(await recordDialogExit(dialog, () => act(() => userEvent.keyboard('{Escape}'))));

    expect(frames).not.toHaveLength(0);
    for (const frame of frames) {
      expect(frame.text).toContain(title);
    }
    await expect.poll(() => document.querySelector('[role="dialog"]')).toBeNull();
  }
);

it('opens on the active draft and only runs another workflow once its bindings are resolved', async () => {
  mocks.runLayer.mockImplementation(
    ({ signal }) =>
      new Promise((resolve) => {
        signal?.addEventListener('abort', () => resolve({ status: 'aborted' }), { once: true });
      })
  );
  await act(() => openSurface({ anchor, id: 'layer', kind: 'menu' }));
  await act(() => page.getByRole('menuitem', { name: 'Run workflow', exact: true }).click());
  const dialog = page.getByRole('dialog', { name: 'Run workflow from layer' });
  const workflow = dialog.getByRole('combobox', { name: 'Project workflow' });
  const run = dialog.getByRole('button', { name: 'Run', exact: true });
  await expect.element(workflow).toHaveTextContent('Draft (open now)');
  await expect.element(dialog.getByText(/Choose another workflow under Project workflow/)).toBeVisible();
  await expect.element(run).toBeDisabled();
  const choose = async (label: string, option: string) => {
    await act(() => dialog.getByRole('combobox', { name: label }).click());
    await act(() => page.getByRole('option', { name: option, exact: true }).click());
  };

  await choose('Project workflow', 'Draft (2)');
  await expect.element(workflow).toHaveTextContent('Draft (2)');
  await choose('Project workflow', 'Retouch');
  const input = dialog.getByRole('combobox', { name: 'Workflow image input' });
  const output = dialog.getByRole('combobox', { name: 'Workflow image output' });
  await expect.element(input).toHaveTextContent('Portrait');
  await expect.element(input).toBeDisabled();
  await expect.element(output).toHaveTextContent('Result');
  await expect.element(output).toBeDisabled();
  await expect.element(run).toBeEnabled();
  await choose('Destination', 'Canvas staging');
  const singleBindingHeight = dialog.element().clientHeight;

  await choose('Project workflow', 'Composite');
  await expect.element(run).toBeDisabled();
  await choose('Workflow image output', 'Final');
  await expect.element(run).toBeDisabled();
  await choose('Workflow image input', 'Background');
  await expect.element(dialog.getByRole('combobox', { name: 'Destination' })).toHaveTextContent('Canvas staging');
  expect(dialog.element().clientHeight).toBe(singleBindingHeight);
  await act(() => run.click());

  expect(mocks.runLayer).toHaveBeenCalledWith(
    expect.objectContaining({
      destination: 'staging',
      document: expect.objectContaining({ id: 'composite' }),
      input: expect.objectContaining({ fieldName: 'Background' }),
      output: expect.objectContaining({ fieldName: 'Final' }),
      projectId: PROJECT_ID,
    })
  );
  const pending = mocks.runLayer.mock.lastCall![0].signal!;
  await expect.element(dialog.getByRole('status')).toHaveTextContent('Running workflow…');
  expect(pending.aborted).toBe(false);
  await act(() => userEvent.keyboard('{Escape}'));
  expect(pending.aborted).toBe(true);
});

it('requires another explicit choice if the selected workflow disappears before replacing a layer', async () => {
  await act(() => openSurface({ anchor, id: 'layer', kind: 'menu' }));
  await act(() => page.getByRole('menuitem', { name: 'Run workflow', exact: true }).click());
  const dialog = page.getByRole('dialog', { name: 'Run workflow from layer' });
  const workflow = dialog.getByRole('combobox', { name: 'Project workflow' });
  await act(() => workflow.click());
  await act(() => page.getByRole('option', { name: 'Retouch' }).click());
  await act(() => dialog.getByRole('combobox', { name: 'Destination' }).click());
  mocks.removedWorkflow = 'retouch';
  await act(() => page.getByRole('option', { name: 'Replace layer' }).click());
  await expect.element(workflow).toHaveTextContent('Choose a workflow');
  await expect
    .element(dialog.getByRole('alert'))
    .toHaveTextContent('The selected workflow was removed. Choose a project workflow to continue.');
  await expect.element(dialog.getByRole('button', { name: 'Run', exact: true })).toBeDisabled();
});

// A closed menu stays in the DOM until its own exit animation ends.
const openMenu = () => document.querySelector('[role="menu"][data-state="open"]');

// Stretches a marked element's exit animation past CI driver round trips; presence unmounts at once without one.
const holdExitStyle = document.createElement('style');
holdExitStyle.textContent = '[data-hold-exit][data-state="closed"] { animation-duration: 600s !important; }';
document.head.append(holdExitStyle);

const renameThenDismiss = async (id: string) => {
  await act(() => openSurface({ anchor, id, kind: 'menu' }));
  await act(() => page.getByRole('menuitem', { name: 'Rename layer', exact: true }).click());
  await expect.element(page.getByRole('dialog', { name: 'Rename layer' })).toBeVisible();
  const dialog = document.querySelector<HTMLElement>('[role="dialog"]')!;
  await Promise.all(dialog.getAnimations().map((animation) => animation.finished));
  dialog.dataset.holdExit = '';
  await act(() => userEvent.keyboard('{Escape}'));
  expect(dialog.isConnected).toBe(true);
  expect(dialog).toHaveAttribute('data-state', 'closed');
  const animations = dialog.getAnimations();
  expect(animations).not.toHaveLength(0);
  for (const animation of animations) {
    expect(animation.playState).toBe('running');
  }
  return dialog;
};

it('drops a layer rename still animating out when another layer opens its menu', async () => {
  const dialog = await renameThenDismiss('layer');
  await act(() => openSurface({ anchor: { ...anchor }, id: 'child', kind: 'menu' }));
  await expect.poll(openMenu).not.toBeNull();
  expect(dialog.isConnected).toBe(false);

  mocks.layerMenuRender.mockClear();
  await act(() => userEvent.keyboard('{Escape}'));
  await expect.poll(() => document.querySelector('[role="menu"]')).toBeNull();

  expect(mocks.layerMenuRender).not.toHaveBeenCalled();
});

it('opens a group menu requested while its rename animates out, and keeps it once that exit ends', async () => {
  const dialog = await renameThenDismiss('group');

  await act(() => openSurface({ anchor: { ...anchor }, id: 'group', kind: 'menu' }));
  await expect.poll(openMenu).not.toBeNull();
  expect(dialog.isConnected).toBe(true);
  // Released, the exit falls back to its real duration and ends.
  delete dialog.dataset.holdExit;
  await expect.poll(() => dialog.isConnected).toBe(false);

  expect(openMenu()).not.toBeNull();
  await act(() => page.getByRole('menuitem', { name: 'Rename layer', exact: true }).click());
  await expect.element(page.getByRole('dialog', { name: 'Rename layer' })).toBeVisible();
});

it('starts each Run workflow open from a fresh form', async () => {
  const openRunWorkflow = async () => {
    await act(() => openSurface({ anchor, id: 'layer', kind: 'menu' }));
    await act(() => page.getByRole('menuitem', { name: 'Run workflow', exact: true }).click());
    await expect.element(page.getByRole('dialog', { name: 'Run workflow from layer' })).toBeVisible();
  };
  const destination = page.getByRole('combobox', { name: 'Destination' });

  await openRunWorkflow();
  await act(() => destination.click());
  await act(() => page.getByRole('option', { name: 'Canvas staging' }).click());
  await expect.element(destination).toHaveTextContent('Canvas staging');
  await act(() => userEvent.keyboard('{Escape}'));
  await expect.poll(() => document.querySelector('[role="dialog"]')).toBeNull();

  await openRunWorkflow();
  await expect.element(destination).toHaveTextContent('Gallery');
});

it('offers an adjustment every other raster layer and group the model accepts under Move to layer', async () => {
  const initial = { ...createInitialWorkbenchState().projects[0]!, id: PROJECT_ID };
  mocks.project = applyCanvasProjectMutation(initial, {
    document: {
      ...createEmptyCanvasDocument(),
      selectedLayerId: null,
      stacks: stacksFrom([
        layerContract('source', 'raster', {
          adjustments: [{ id: 'a1', isEnabled: true, type: 'invert' }],
          name: 'Source',
        }),
        layerContract('target', 'raster', { name: 'Target' }),
        layerContract('locked', 'raster', { isLocked: true, name: 'Locked' }),
        groupContract('group', [layerContract('member', 'raster', { name: 'Member' })], { name: 'Group' }),
        layerContract('control', 'control', { name: 'Control' }),
      ]),
    },
    type: 'replaceCanvasDocument',
  });
  const moveChildToLayer = vi.fn();
  rowCommands.moveChildToLayer = moveChildToLayer;
  const source = buildLayerStackRows(mocks.project.canvas.document.stacks, new Set()).raster.rows.find(
    (row) => row.id === 'source'
  )!;
  const child = projectLayerChildRows(source.vm)[0]!;

  await act(() => openSurface({ anchor, child, kind: 'child-menu' }));
  await act(() => page.getByRole('menuitem', { name: 'Move to layer', exact: true }).click());
  await expect.element(page.getByRole('menuitem', { name: 'Target', exact: true })).toBeVisible();
  const offered = Array.from(document.querySelectorAll('[role="menuitem"][data-value^="move-to:"]')).map(
    (item) => item.textContent
  );
  expect(offered).toEqual(['Target', 'Group', 'Member']);

  await act(() => page.getByRole('menuitem', { name: 'Group', exact: true }).click());
  expect(moveChildToLayer).toHaveBeenCalledWith(child, 'group');
});

it('toggles the real bookmark menu handler without changing previous-layer memory', async () => {
  await act(() => openSurface({ anchor, id: 'layer', kind: 'menu' }));
  await act(() => page.getByRole('menuitem', { name: /^Bookmark for quick switch/ }).click());
  expect(quickSwitch).toEqual({ bookmarkedLayerId: 'layer', previousLayerId: 'child' });
  await expect.poll(openMenu).toBeNull();
  await act(() => openSurface({ anchor, id: 'layer', kind: 'menu' }));
  await act(() => page.getByRole('menuitem', { name: /^Remove quick switch bookmark/ }).click());
  expect(quickSwitch).toEqual({ bookmarkedLayerId: null, previousLayerId: 'child' });
});

const sketchesBoard: GalleryBoard = {
  access: { actions: ['read', 'add_media'], adminOverride: false, generalAccess: 'restricted', role: 'owner' },
  archived: false,
  assetCount: 0,
  assetVideoCount: 0,
  id: 'sketches',
  imageCount: 0,
  isInbox: false,
  kind: 'board',
  name: 'Sketches',
  ownerName: 'Me',
  projectId: null,
  videoCount: 0,
};

const listBoards = (panelBoards: GalleryBoard[], destinationBoards: GalleryBoard[]) => {
  const listing = galleryBoardsOptions(
    getGalleryListingBoardsQuery(getGallerySettings(getResolvedProjectWidgetValues(mocks.project, 'gallery', {})))
  );
  queryClient.setQueryData(listing.queryKey, panelBoards, { updatedAt: Date.now() - 1_000 });
  queryClient.setQueryData(galleryBoardsOptions({ includeArchived: true }).queryKey, destinationBoards);
};

it('saves the layer to the board picked in its submenu and names that board', async () => {
  listBoards([sketchesBoard], [sketchesBoard]);
  mocks.upload.mockClear();
  mocks.commands.notifications.add.mockClear();

  await act(() => openSurface({ anchor, id: 'layer', kind: 'menu' }));
  await act(() => page.getByRole('menuitem', { name: 'Save layer to board', exact: true }).hover());
  await act(() => page.getByRole('menuitem', { name: 'Sketches', exact: true }).click());

  await expect
    .poll(() => mocks.commands.notifications.add)
    .toHaveBeenCalledWith({
      kind: 'success',
      message: undefined,
      title: 'Layer saved to Sketches.',
    });
  expect(mocks.upload).toHaveBeenCalledExactlyOnceWith(expect.any(File), 'sketches', {
    signal: expect.any(AbortSignal),
  });
});

it('refuses a board the panel still offers once a newer listing holds it view-only, and says so', async () => {
  listBoards(
    [sketchesBoard],
    [{ ...sketchesBoard, access: { ...sketchesBoard.access!, actions: ['read'], role: 'viewer' } }]
  );
  mocks.upload.mockClear();
  mocks.commands.notifications.add.mockClear();

  await act(() => openSurface({ anchor, id: 'layer', kind: 'menu' }));
  await act(() => page.getByRole('menuitem', { name: 'Save layer to board', exact: true }).hover());
  await act(() => page.getByRole('menuitem', { name: 'Sketches', exact: true }).click());

  await expect
    .poll(() => mocks.commands.notifications.add)
    .toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'error', message: 'You can view Sketches but not add to it' })
    );
  expect(mocks.upload).not.toHaveBeenCalled();
});
