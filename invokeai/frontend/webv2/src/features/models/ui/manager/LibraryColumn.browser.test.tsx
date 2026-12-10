import type { BulkDeleteModelsResponse, ModelConfig, ModelInstallJob } from '@features/models/core/types';

import { ChakraProvider } from '@chakra-ui/react';
import { getInstallsSnapshot } from '@features/models/data/installsStore';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { getModelsUiSnapshotForTests, updateModelsUi } from '@features/models/ui/uiStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { LibraryColumn } from './LibraryColumn';

const mocks = vi.hoisted(() => ({
  bulkDeleteModels: vi.fn<(keys: string[], signal?: AbortSignal) => Promise<BulkDeleteModelsResponse>>(),
  deleteModel: vi.fn<(key: string, signal?: AbortSignal) => Promise<void>>(),
  installModel: vi.fn<(params: { source: string }, signal?: AbortSignal) => Promise<ModelInstallJob>>(),
  notifyError: vi.fn(),
  notifySuccess: vi.fn(),
}));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  bulkDeleteModels: mocks.bulkDeleteModels,
  deleteModel: mocks.deleteModel,
  installModel: mocks.installModel,
}));
vi.mock('@features/models/ui/useModelsNotify', () => ({
  useNotify: () => ({
    error: mocks.notifyError,
    info: vi.fn(),
    success: mocks.notifySuccess,
  }),
}));
vi.mock('@features/models/ui/library/MaintenanceMenu', () => ({
  MaintenanceMenu: () => null,
}));
vi.mock('@features/models/ui/library/ModelFilterBar', () => ({
  ModelFilterBar: () => null,
}));
vi.mock('@features/models/ui/library/ModelLibraryList', () => ({
  ModelLibraryList: () => null,
}));
vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (key: string) => key }),
}));

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const createDeferred = <T,>() => {
  let resolve!: (value: T | PromiseLike<T>) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });

  return { promise, reject, resolve };
};

const ADD_ACTION = { label: 'Add', onClick: () => undefined };

const makeMissingRemoteModel = (index: number): ModelConfig =>
  ({
    base: 'sdxl',
    file_size: 1024,
    format: 'checkpoint',
    hash: `hash-${index}`,
    key: `missing-${index}`,
    name: `Missing Model ${index}`,
    path: `/models/missing-${index}.safetensors`,
    source: `org/repo::missing-${index}.safetensors`,
    source_type: 'hf_repo_id',
    type: 'main',
  }) as unknown as ModelConfig;

const makeJob = (id: number, source: string): ModelInstallJob =>
  ({
    config_in: {},
    id,
    inplace: false,
    source: { repo_id: source, type: 'hf' },
    status: 'waiting',
  }) as unknown as ModelInstallJob;

describe('LibraryColumn bulk redownload', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    accountLifecycle.activate('library-column-test', ':user:library-column-test');
    mocks.bulkDeleteModels.mockReset();
    mocks.deleteModel.mockReset();
    mocks.installModel.mockReset();
    mocks.notifyError.mockReset();
    mocks.notifySuccess.mockReset();
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
    setModelsSnapshotForTests({ missingModelKeys: new Set(), models: [], status: 'idle' });
    accountLifecycle.invalidate();
  });

  it('closes immediately, bulk deletes targets, and queues installs with bounded concurrency', async () => {
    const models = [1, 2, 3, 4, 5].map(makeMissingRemoteModel);
    const allKeys = models.map((model) => model.key);
    const bulkDeleteDeferred = createDeferred<BulkDeleteModelsResponse>();
    const installDeferreds = new Map<string, ReturnType<typeof createDeferred<ModelInstallJob>>>();
    let inFlightInstalls = 0;
    let maxInFlightInstalls = 0;

    for (const model of models) {
      installDeferreds.set(model.source, createDeferred<ModelInstallJob>());
    }

    mocks.bulkDeleteModels.mockReturnValue(bulkDeleteDeferred.promise);
    mocks.installModel.mockImplementation(async ({ source }) => {
      inFlightInstalls += 1;
      maxInFlightInstalls = Math.max(maxInFlightInstalls, inFlightInstalls);

      try {
        return await installDeferreds.get(source)!.promise;
      } finally {
        inFlightInstalls -= 1;
      }
    });

    setModelsSnapshotForTests({
      missingModelKeys: new Set(allKeys),
      models,
      status: 'loaded',
    });
    updateModelsUi({ selectedKeys: new Set(allKeys) });

    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <LibraryColumn addAction={ADD_ACTION} />
        </ChakraProvider>
      )
    );

    const redownloadTrigger = [...host.querySelectorAll('button')].find(
      (button) => button.textContent === 'models.redownload'
    ) as HTMLButtonElement;
    expect(redownloadTrigger).toBeDefined();

    await act(() => userEvent.click(redownloadTrigger));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')?.getAttribute('data-state')).toBe('open');

    const confirmButton = [...document.querySelectorAll('[role="alertdialog"] button')].find(
      (button) => button.textContent === 'models.bulkRedownloadConfirm'
    ) as HTMLButtonElement;

    // Confirming closes the dialog immediately even while bulkDeleteModels is pending.
    await act(() => userEvent.click(confirmButton));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')).toBeNull();
    expect(mocks.bulkDeleteModels).toHaveBeenCalledExactlyOnceWith(allKeys, expect.anything());
    expect(mocks.deleteModel).not.toHaveBeenCalled();

    // Resolve bulk delete with all 5 models deleted; installs should start concurrently capped at 4.
    await act(async () => {
      bulkDeleteDeferred.resolve({ deleted: allKeys, failed: [] });
      await Promise.resolve();
    });

    await expect.poll(() => mocks.installModel.mock.calls.length).toBe(4);
    expect(maxInFlightInstalls).toBe(4);

    // Resolve all installs and verify the 5th starts, queue opens, selection clears, and success toast fires.
    await act(async () => {
      models.forEach((model, index) => {
        installDeferreds.get(model.source)!.resolve(makeJob(200 + index, model.source));
      });
      await Promise.resolve();
    });

    await expect.poll(() => getInstallsSnapshot().jobs.length).toBe(5);
    expect(maxInFlightInstalls).toBe(4);
    expect(getModelsUiSnapshotForTests().queueExpanded).toBe(true);
    expect(getModelsUiSnapshotForTests().selectedKeys.size).toBe(0);
    expect(mocks.notifySuccess).toHaveBeenCalledWith(
      'models.redownloadQueued',
      'models.bulkRedownloadQueuedDescription'
    );
  });

  it('preserves later selections on partial failure and allows overlapping bulk redownloads', async () => {
    const [modelA, modelB, modelC, modelD, modelE] = [1, 2, 3, 4, 5].map(makeMissingRemoteModel) as [
      ModelConfig,
      ModelConfig,
      ModelConfig,
      ModelConfig,
      ModelConfig,
    ];
    const deleteAB = createDeferred<BulkDeleteModelsResponse>();
    const deleteCD = createDeferred<BulkDeleteModelsResponse>();

    mocks.bulkDeleteModels.mockImplementation((keys) => {
      if (keys.includes(modelA.key)) {
        return deleteAB.promise;
      }

      return deleteCD.promise;
    });
    mocks.installModel.mockImplementation(({ source }) => {
      if (source === modelB.source) {
        return Promise.reject(new Error('install failed'));
      }

      return Promise.resolve(makeJob(source === modelA.source ? 301 : source === modelC.source ? 303 : 304, source));
    });

    setModelsSnapshotForTests({
      missingModelKeys: new Set([modelA.key, modelB.key, modelC.key, modelD.key, modelE.key]),
      models: [modelA, modelB, modelC, modelD, modelE],
      status: 'loaded',
    });
    updateModelsUi({ selectedKeys: new Set([modelA.key, modelB.key]) });

    await act(() =>
      root.render(
        <ChakraProvider value={system}>
          <LibraryColumn addAction={ADD_ACTION} />
        </ChakraProvider>
      )
    );

    const clickRedownloadAndConfirm = async () => {
      const trigger = [...host.querySelectorAll('button')].find(
        (button) => button.textContent === 'models.redownload'
      ) as HTMLButtonElement;
      await act(() => userEvent.click(trigger));
      await expect.poll(() => document.querySelector('[role="alertdialog"]')?.getAttribute('data-state')).toBe('open');

      const confirm = [...document.querySelectorAll('[role="alertdialog"] button')].find(
        (button) => button.textContent === 'models.bulkRedownloadConfirm'
      ) as HTMLButtonElement;
      await act(() => userEvent.click(confirm));
      await expect.poll(() => document.querySelector('[role="alertdialog"]')).toBeNull();
    };

    // Start bulk re-download of [A, B]; submitted keys clear immediately.
    await clickRedownloadAndConfirm();
    expect(mocks.bulkDeleteModels).toHaveBeenCalledWith([modelA.key, modelB.key], expect.anything());
    expect(getModelsUiSnapshotForTests().selectedKeys.size).toBe(0);

    // While [A, B] is STILL pending, select [C, D] and start a second overlapping bulk re-download.
    await act(() => {
      updateModelsUi({ selectedKeys: new Set([modelC.key, modelD.key]) });
    });
    await clickRedownloadAndConfirm();
    expect(mocks.bulkDeleteModels).toHaveBeenCalledTimes(2);
    expect(mocks.bulkDeleteModels).toHaveBeenLastCalledWith([modelC.key, modelD.key], expect.anything());

    // Select [E] while both [A, B] and [C, D] are in flight.
    await act(() => {
      updateModelsUi({ selectedKeys: new Set([modelE.key]) });
    });

    // Finish [A, B] with B failing install after deletion, then finish [C, D]: [E] stays selected and B is never re-added.
    await act(async () => {
      deleteAB.resolve({ deleted: [modelA.key, modelB.key], failed: [] });
      deleteCD.resolve({ deleted: [modelC.key, modelD.key], failed: [] });
      await Promise.resolve();
    });

    await expect
      .poll(() =>
        getInstallsSnapshot()
          .jobs.map((job) => job.id)
          .sort()
      )
      .toEqual([301, 303, 304]);
    await expect
      .poll(() => mocks.notifyError)
      .toHaveBeenCalledWith('models.redownloadFailed', 'models.bulkRedownloadPartialDescription');
    expect([...getModelsUiSnapshotForTests().selectedKeys]).toEqual([modelE.key]);
  });
});
