import type { GalleryImage } from '@features/gallery/contracts';
import type { Project } from '@workbench/projectContracts';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { accountLifecycle } from '@platform/state/accountLifecycle';
import { QueryClient } from '@tanstack/react-query';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { createPaletteImageActions, type ImageActionsModule } from './editorPaletteActions';

const t = ((key: string) => key) as TFunction;
const image = { image_name: 'cat.png' } as unknown as GalleryImage;

const project = (id: string): Project =>
  ({
    id,
    invocation: { sourceId: 'generate' },
    widgetInstances: { generate: { id: 'generate', state: { values: { positivePrompt: id } }, typeId: 'generate' } },
  }) as unknown as Project;

const deferred = () => {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => {
    resolve = done;
  });

  return { promise, resolve };
};

/** Lets the action's load chain settle. */
const settle = () =>
  new Promise<void>((resolve) => {
    setTimeout(resolve, 0);
  });

const setup = () => {
  const projects = new Map([
    ['a', project('a')],
    ['b', project('b')],
  ]);
  let activeId = 'a';
  const queries = {
    getProject: (id: string) => projects.get(id) ?? null,
    getSnapshot: () => ({ activeProject: projects.get(activeId)! }),
    isActiveProject: (id: string) => id === activeId,
  } as unknown as WorkbenchQueries;
  const models = deferred();
  const addImageAsReferenceImage = vi.fn(() => 'appended' as const);
  const openWidget = vi.fn();
  const notify = { error: vi.fn(), info: vi.fn(), success: vi.fn() };
  const actions = createPaletteImageActions({
    commands: { generation: {}, notifications: { reportError: vi.fn() } } as unknown as WorkbenchCommands,
    loadImageActions: () => Promise.resolve({ addImageAsReferenceImage } as unknown as ImageActionsModule),
    loadModels: () => models.promise,
    notify,
    openWidget,
    queries,
    queryClient: new QueryClient(),
    readModels: () => [],
    t,
  });

  return {
    actions,
    addImageAsReferenceImage,
    closeProject: (id: string) => projects.delete(id),
    models,
    notify,
    openWidget,
    switchProject: (id: string) => {
      activeId = id;
    },
  };
};

beforeEach(() => {
  accountLifecycle.activate('palette-image-actions');
});

describe('createPaletteImageActions', () => {
  it('writes to the project active at the press once the catalog arrives, though another became active', async () => {
    const { actions, addImageAsReferenceImage, models, notify, openWidget, switchProject } = setup();

    actions.addReferenceImage(image);
    switchProject('b');
    models.resolve();
    await settle();

    expect(addImageAsReferenceImage).toHaveBeenCalledWith(
      expect.objectContaining({ generateValues: { positivePrompt: 'a' }, projectId: 'a' })
    );
    // Generate opens only in the project on screen, which is no longer the one written.
    const [[{ openGenerate }]] = addImageAsReferenceImage.mock.calls as unknown as [[{ openGenerate: () => void }]];
    openGenerate();
    expect(openWidget).not.toHaveBeenCalled();
    expect(notify.success).toHaveBeenCalledWith('widgets.canvas.contextMenu.referenceImageAdded');
  });

  it('drops an action whose loads finish after an account switch or after its project closed', async () => {
    const switched = setup();

    switched.actions.addReferenceImage(image);
    accountLifecycle.activate('another-account');
    switched.models.resolve();
    await settle();

    const closed = setup();

    closed.actions.addReferenceImage(image);
    closed.closeProject('a');
    closed.models.resolve();
    await settle();

    for (const { addImageAsReferenceImage, notify } of [switched, closed]) {
      expect(addImageAsReferenceImage).not.toHaveBeenCalled();
      expect(notify.success).not.toHaveBeenCalled();
      expect(notify.info).not.toHaveBeenCalled();
    }
  });
});
