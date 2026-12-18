import type { CanvasStagingCandidateContract } from '@workbench/canvas-engine/contracts';
import type { CanvasEngine } from '@workbench/canvas-operations/createCanvasEngine';
import type { Project } from '@workbench/projectContracts';
import type { WidgetViewProps } from '@workbench/widgetContracts';

import { ChakraProvider } from '@chakra-ui/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { createInstance } from 'i18next';
import { renderToStaticMarkup } from 'react-dom/server';
import { I18nextProvider } from 'react-i18next';
import { describe, expect, it, vi } from 'vitest';

const harness = vi.hoisted(() => ({ engine: null as CanvasEngine | null, project: null as Project | null }));

vi.mock('@dnd-kit/core', () => ({ useDndMonitor: () => undefined }));
const liveCanvasEngines = vi.hoisted(() => ({ commitFrame: () => false }));
vi.mock('@workbench/WorkbenchContext', () => ({
  useWorkbenchLiveCanvasEngines: () => liveCanvasEngines,
  useActiveProjectId: () => harness.project!.id,
  useActiveProjectSelector: (selector: (project: Project) => unknown) => selector(harness.project!),
  useWidgetValuesSelector: (widgetId: string, selector: (values: Record<string, unknown>) => unknown) =>
    selector(
      Object.values(harness.project!.widgetInstances).find((instance) => instance.typeId === widgetId)?.state.values ??
        {}
    ),
  useWorkbenchSelector: (selector: (snapshot: unknown) => unknown) =>
    selector({ activeAutoSwitchHolds: { canvas: false, gallery: false } }),
  useWorkbenchSubscription: () => () => () => {},
  useOptionalWorkbenchCommands: () => null,
  useWorkbenchCommands: () => ({
    canvas: { apply: vi.fn() },
    notifications: { add: vi.fn(), reportError: vi.fn() },
    queue: { cancel: vi.fn() },
  }),
  useWorkbenchQueries: () => ({
    getProject: (projectId: string) => (harness.project?.id === projectId ? harness.project : null),
    getSnapshot: () => ({ activeProject: harness.project }),
    isActiveProject: (projectId: string) => harness.project?.id === projectId,
  }),
}));
vi.mock('@workbench/useCanvasProjectMutationDispatch', () => ({
  useCanvasProjectMutationDispatch: () => () => undefined,
}));
vi.mock('@features/queue', () => ({ useQueueItemProgressImage: () => null }));
vi.mock('./engineStoreHooks', () => ({ useCanvasOperation: () => null, useVectorEditSession: () => null }));
vi.mock('@workbench/canvas-operations/react', () => ({ useCanvasEngine: () => harness.engine }));
vi.mock('./useCanvasGallerySave', () => ({
  useCanvasGallerySave: () => ({ isSaving: false, save: () => undefined }),
}));
vi.mock('./useStagedResultGallerySave', () => ({
  useStagedResultGallerySave: () => ({ isSaving: false, save: () => Promise.resolve() }),
}));
vi.mock('./useCreateFromBbox', () => ({
  useCreateFromBbox: () => ({ createFromBbox: () => undefined, isCreating: false }),
}));
vi.mock('./CanvasCreateFromBboxSubmenu', () => ({ CanvasCreateFromBboxSubmenu: () => null }));
vi.mock('./CanvasFrameSizeReadout', () => ({ CanvasFrameSizeReadout: () => null }));
vi.mock('./CanvasGlobalContextMenu', () => ({ CanvasGlobalContextMenu: () => null }));
vi.mock('./CanvasImageDropOverlay', () => ({ CanvasImageDropOverlay: () => null }));
vi.mock('./CanvasSaveToGallerySubmenu', () => ({ CanvasSaveToGallerySubmenu: () => null }));
vi.mock('./CanvasSurface', () => ({ CanvasSurface: () => null }));
vi.mock('./MissingFontsDialog', () => ({ MissingFontsDialog: () => null }));
vi.mock('./ToolStrip', () => ({ ToolStrip: () => null }));
vi.mock('./shortcutHints', () => ({ createCanvasShortcutHintSource: () => null }));
vi.mock('@workbench/widgets/layers/LayerContextMenu', () => ({ CanvasLayerContextMenu: () => null }));

import { CanvasWidgetView } from './CanvasWidgetView';

const englishCatalogModules = import.meta.glob('../../../../public/locales/en.json', {
  eager: true,
  import: 'default',
});
const enCatalog = Object.values(englishCatalogModules)[0] as Record<string, unknown>;
const testI18n = createInstance();
await testI18n.init({
  initAsync: false,
  lng: 'en',
  resources: { en: { translation: enCatalog } },
});

const candidate: CanvasStagingCandidateContract = {
  height: 40,
  imageName: 'ui-result.png',
  imageUrl: '/ui-result.png',
  placement: { height: 40, opacity: 1, width: 40, x: 0, y: 0 },
  queuedAt: '2026-07-16T00:00:00.000Z',
  sourceQueueItemId: 'queue-ui',
  thumbnailUrl: '/ui-result-thumb.png',
  width: 40,
};

const renderView = (): string =>
  renderToStaticMarkup(
    <ChakraProvider value={system}>
      <I18nextProvider i18n={testI18n}>
        <QueryClientProvider client={new QueryClient()}>
          <CanvasWidgetView
            {...({
              instance: harness.project!.widgetInstances.canvas,
              runtime: { commands: {}, hotkeys: {} },
            } as unknown as WidgetViewProps)}
          />
        </QueryClientProvider>
      </I18nextProvider>
    </ChakraProvider>
  );

const getAcceptButtonTag = (markup: string): string => {
  const labelIndex = markup.indexOf('Accept to layer');
  const buttonIndex = markup.lastIndexOf('<button', labelIndex);
  return markup.slice(buttonIndex, markup.indexOf('>', buttonIndex) + 1);
};

describe('CanvasWidgetView staged acceptance eligibility', () => {
  it('drives the rendered Chakra Accept button disabled state from interaction capabilities', () => {
    const store = createWorkbenchStore();
    const projectId = store.getState().activeProjectId;
    store.commands.canvas.appendStagingCandidate({ candidate, projectId });
    harness.project = store.getState().projects[0]!;

    harness.engine = null;
    expect(getAcceptButtonTag(renderView())).toContain('disabled=""');

    harness.engine = {
      fonts: { collectReferences: () => [] },
      layers: { commitStagedImage: vi.fn() },
    } as unknown as CanvasEngine;
    expect(getAcceptButtonTag(renderView())).not.toContain('disabled=""');
  });
});
