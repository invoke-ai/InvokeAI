import type { ModelInstallJob } from '@features/models/core/types';

import { ChakraProvider } from '@chakra-ui/react';
import { getInstallsSnapshot } from '@features/models/data/installsStore';
import { setModelsSnapshotForTests } from '@features/models/data/modelsStore';
import { getModelsUiSnapshotForTests, openModelDetail, pruneModelsUiKeys } from '@features/models/ui/uiStore';
import { accountLifecycle } from '@platform/state/accountLifecycle';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { ModelActionConfirmDialog, type ModelActionsModel, type PendingModelAction } from './ModelActionsMenu';

const mocks = vi.hoisted(() => ({
  deleteModel: vi.fn<(key: string, signal?: AbortSignal) => Promise<void>>(),
  installModel: vi.fn<(params: { source: string }, signal?: AbortSignal) => Promise<ModelInstallJob>>(),
  notifyError: vi.fn(),
  notifySuccess: vi.fn(),
}));

vi.mock('@features/models/data/api', async (importOriginal) => ({
  ...(await importOriginal<object>()),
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

const makeModel = (key: string): ModelActionsModel => ({
  base: 'sdxl',
  description: `Description for ${key}`,
  format: 'checkpoint',
  key,
  name: `Model ${key}`,
  source: `org/repo::${key}.safetensors`,
  source_type: 'hf_repo_id',
  type: 'main',
});

const makeJob = (id: number, source: string): ModelInstallJob =>
  ({
    config_in: {},
    id,
    inplace: false,
    source: { repo_id: source, type: 'hf' },
    status: 'waiting',
  }) as unknown as ModelInstallJob;

describe('ModelActionConfirmDialog redownload', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    accountLifecycle.activate('model-actions-test', ':user:model-actions-test');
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
    setModelsSnapshotForTests({ models: [], status: 'idle' });
    accountLifecycle.invalidate();
  });

  it('closes immediately while deleteModel is pending, allows concurrent distinct models, deduplicates same key, and queues installs', async () => {
    const modelA = makeModel('model-a');
    const modelB = makeModel('model-b');
    const deleteA = createDeferred<void>();
    const deleteB = createDeferred<void>();
    const onDeleted = vi.fn();

    mocks.deleteModel.mockImplementation((key) => {
      if (key === modelA.key) {
        return deleteA.promise;
      }

      return deleteB.promise;
    });
    mocks.installModel.mockImplementation(({ source }) =>
      Promise.resolve(makeJob(source === modelA.source ? 101 : 102, source))
    );

    const handleClose = vi.fn(() => {
      renderDialog(null);
    });

    const renderDialog = (pending: PendingModelAction) =>
      root.render(
        <ChakraProvider value={system}>
          <ModelActionConfirmDialog pending={pending} onClose={handleClose} onDeleted={onDeleted} />
        </ChakraProvider>
      );

    await act(() => renderDialog({ kind: 'redownload', model: modelA }));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')?.getAttribute('data-state')).toBe('open');

    const confirmButton = () =>
      [...document.querySelectorAll('[role="alertdialog"] button')].find(
        (button) => button.textContent === 'models.redownload'
      ) as HTMLButtonElement;

    // Confirm model A: dialog closes immediately even though deleteA is still unresolved.
    await act(() => userEvent.click(confirmButton()));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')).toBeNull();
    expect(mocks.deleteModel).toHaveBeenCalledTimes(1);
    expect(mocks.deleteModel).toHaveBeenCalledWith(modelA.key, expect.anything());
    expect(mocks.installModel).not.toHaveBeenCalled();

    // Re-triggering the same in-flight model A is ignored.
    await act(() => renderDialog({ kind: 'redownload', model: modelA }));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')?.getAttribute('data-state')).toBe('open');
    await act(() => userEvent.click(confirmButton()));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')).toBeNull();
    expect(mocks.deleteModel).toHaveBeenCalledTimes(1);

    // Triggering a distinct model B while model A is still pending runs concurrently.
    await act(() => renderDialog({ kind: 'redownload', model: modelB }));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')?.getAttribute('data-state')).toBe('open');
    await act(() => userEvent.click(confirmButton()));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')).toBeNull();
    expect(mocks.deleteModel).toHaveBeenCalledTimes(2);
    expect(mocks.deleteModel).toHaveBeenLastCalledWith(modelB.key, expect.anything());

    // Complete both deletes and verify installs + notifications + onDeleted.
    await act(async () => {
      deleteA.resolve();
      deleteB.resolve();
      await Promise.resolve();
    });

    await expect
      .poll(() =>
        getInstallsSnapshot()
          .jobs.map((job) => job.id)
          .sort()
      )
      .toEqual([101, 102]);
    expect(mocks.notifySuccess).toHaveBeenCalledWith('models.redownloadQueued', modelA.name);
    expect(mocks.notifySuccess).toHaveBeenCalledWith('models.redownloadQueued', modelB.name);
    expect(onDeleted).toHaveBeenCalledTimes(2);
    expect(onDeleted).toHaveBeenCalledWith(modelA.key);
    expect(onDeleted).toHaveBeenCalledWith(modelB.key);
  });

  it('does not clobber a newly opened model when an earlier redownload finishes, and fences stale account scopes', async () => {
    const modelA = makeModel('model-a');
    const modelB = makeModel('model-b');
    const deleteA = createDeferred<void>();
    const deleteStale = createDeferred<void>();

    mocks.deleteModel.mockImplementation((key) => (key === modelA.key ? deleteA.promise : deleteStale.promise));
    mocks.installModel.mockImplementation(({ source }) => Promise.resolve(makeJob(201, source)));

    const onDeleted = vi.fn((deletedKey: string) => pruneModelsUiKeys([deletedKey]));
    const handleClose = vi.fn(() => {
      renderDialog(null);
    });
    const renderDialog = (pending: PendingModelAction) =>
      root.render(
        <ChakraProvider value={system}>
          <ModelActionConfirmDialog pending={pending} onClose={handleClose} onDeleted={onDeleted} />
        </ChakraProvider>
      );

    openModelDetail(modelA.key);
    await act(() => renderDialog({ kind: 'redownload', model: modelA }));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')?.getAttribute('data-state')).toBe('open');

    const confirmButton = () =>
      [...document.querySelectorAll('[role="alertdialog"] button')].find(
        (button) => button.textContent === 'models.redownload'
      ) as HTMLButtonElement;

    await act(() => userEvent.click(confirmButton()));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')).toBeNull();

    // User navigates to Model B while Model A is still re-downloading.
    openModelDetail(modelB.key);

    await act(async () => {
      deleteA.resolve();
      await Promise.resolve();
    });

    await expect.poll(() => getInstallsSnapshot().jobs.map((job) => job.id)).toEqual([201]);
    expect(onDeleted).toHaveBeenCalledWith(modelA.key);
    expect(getModelsUiSnapshotForTests().activeModelKey).toBe(modelB.key);

    // Account invalidation while another redownload is in flight suppresses install, notifications, and onDeleted.
    mocks.installModel.mockClear();
    mocks.notifySuccess.mockClear();
    mocks.notifyError.mockClear();
    onDeleted.mockClear();

    await act(() => renderDialog({ kind: 'redownload', model: modelB }));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')?.getAttribute('data-state')).toBe('open');
    await act(() => userEvent.click(confirmButton()));
    await expect.poll(() => document.querySelector('[role="alertdialog"]')).toBeNull();

    accountLifecycle.invalidate();
    await act(async () => {
      deleteStale.resolve();
      await Promise.resolve();
    });

    expect(mocks.installModel).not.toHaveBeenCalled();
    expect(mocks.notifySuccess).not.toHaveBeenCalled();
    expect(mocks.notifyError).not.toHaveBeenCalled();
    expect(onDeleted).not.toHaveBeenCalled();
  });
});
