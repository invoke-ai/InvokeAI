import type { Project } from '@workbench/projectContracts';
import type { RegisteredWidget, WidgetManifest } from '@workbench/widgetContracts';
import type { WorkbenchSnapshot } from '@workbench/workbenchStore';

import { LAYOUTS_READY_MARK } from '@platform/performance/semanticReady';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { getWidgetById } from '@workbench/widgetRegistry';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { use, type ComponentType } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, expect, it, vi } from 'vitest';

const fakes = vi.hoisted(() => ({
  events: [] as string[],
  store: null as ReturnType<typeof createWorkbenchStore> | null,
}));

vi.mock('@workbench/WorkbenchContext', () => {
  const useSelector = <Selected,>(selector: (snapshot: WorkbenchSnapshot) => Selected) =>
    useExternalStoreSelector(fakes.store!.subscribe, fakes.store!.getSnapshot, selector);

  return {
    useActiveProjectId: () => useSelector((snapshot) => snapshot.activeProject.id),
    useActiveProjectSelector: (selector: (project: Project) => unknown) =>
      useSelector((snapshot) => selector(snapshot.activeProject)),
    useWorkbenchQueries: () => fakes.store!.queries,
    useWorkbenchSelector: useSelector,
  };
});
vi.mock('@workbench/widget-frame', () => ({
  MissingWidgetFrame: () => null,
  WidgetRendererById: ({ widget }: { widget: RegisteredWidget }) => {
    const View = use(widget.implementation.load()).view as ComponentType;

    return <View />;
  },
}));
vi.mock('@workbench/widgets/manifests', async (importOriginal) => {
  const { firstPartyWidgetManifests } = await importOriginal<{ firstPartyWidgetManifests: WidgetManifest[] }>();
  const fakePart = (event: string) => () => {
    useMountEffect(() => {
      fakes.events.push(event);
      if (event === 'prepare:queue') {
        throw new Error('preparation failed');
      }
    });

    return <div data-part={event}>{event}</div>;
  };

  return {
    firstPartyWidgetManifests: firstPartyWidgetManifests.map((manifest) => ({
      ...manifest,
      // The first widget prepared: its failure must not hold up the ones after it.
      load: () =>
        manifest.id === 'canvas'
          ? Promise.reject(new Error('chunk unavailable'))
          : Promise.resolve({ Prepare: fakePart(`prepare:${manifest.id}`), view: fakePart(`view:${manifest.id}`) }),
      loadHost: undefined,
    })),
  };
});

import { LayoutPreparation } from './LayoutPreparation';
import { WidgetPanelSlot } from './Panels';

let host: HTMLDivElement;
let root: Root;

const renderRightPanel = () => {
  fakes.store = createWorkbenchStore();
  const { activeInstanceId } = fakes.store.getSnapshot().activeProject.widgetRegions.right;

  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  root.render(
    <LayoutPreparation>
      <WidgetPanelSlot isShown instanceId={activeInstanceId} region="right" />
    </LayoutPreparation>
  );
};

const part = (name: string) => host.querySelector<HTMLElement>(`[data-part="${name}"]`);

afterEach(() => {
  root.unmount();
  host.remove();
  vi.unstubAllGlobals();
});

it('renders the widgets one press can open hidden while idle, past failing ones, then says so', async () => {
  // Browsers grant a background test page no idle time; every task counts as idle here.
  vi.stubGlobal('requestIdleCallback', (callback: () => void) => window.setTimeout(callback));
  vi.stubGlobal('cancelIdleCallback', (handle: number) => window.clearTimeout(handle));
  performance.clearMarks(LAYOUTS_READY_MARK);
  renderRightPanel();
  await vi.waitFor(() => expect(performance.getEntriesByName(LAYOUTS_READY_MARK)).toHaveLength(1));

  for (const id of ['layers', 'queue', 'image-map']) {
    expect(part(`view:${id}`)!.checkVisibility()).toBe(false);
  }
  expect(part('view:gallery')!.checkVisibility()).toBe(true);
  expect(fakes.events.filter((event) => event.startsWith('view:'))).toEqual(['view:gallery']);
  expect(fakes.events.filter((event) => event === 'prepare:layers')).toHaveLength(1);
  // Opening the failed widget downloads it again.
  expect(getWidgetById('canvas')!.implementation.getStatus()).toBe('idle');
});
