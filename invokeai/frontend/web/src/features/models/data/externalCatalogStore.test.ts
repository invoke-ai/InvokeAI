import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
  getExternalCatalogStatus: vi.fn(),
  removeExternalCatalogFile: vi.fn(),
  restoreExternalCatalogFile: vi.fn(),
  updateExternalCatalog: vi.fn(),
}));

vi.mock('./api', () => api);
vi.mock('./externalProvidersStore', () => ({ refreshExternalProviders: vi.fn(() => Promise.resolve()) }));
vi.mock('./modelsStore', () => ({ refreshModels: vi.fn(() => Promise.resolve()) }));
vi.mock('./startersStore', () => ({ refreshStarters: vi.fn(() => Promise.resolve()) }));

const status = { files: [], folder_error: null };

describe('restoreExternalCatalogFile', () => {
  beforeEach(() => {
    vi.resetModules();
    Object.values(api).forEach((mock) => mock.mockReset());
  });

  it('restores a file the online catalog added through update, overwriting local edits', async () => {
    const { ApiError } = await import('@platform/transport/http');

    api.restoreExternalCatalogFile.mockRejectedValue(new ApiError('{"detail":"not shipped"}', 404));
    api.updateExternalCatalog.mockResolvedValue({
      results: [{ message: '', name: 'extra.json', outcome: 'added' }],
      status,
    });
    const { restoreExternalCatalogFile } = await import('./externalCatalogStore');

    await expect(restoreExternalCatalogFile('extra.json')).resolves.toEqual([
      { message: '', name: 'extra.json', outcome: 'added' },
    ]);
    expect(api.updateExternalCatalog).toHaveBeenCalledWith(
      { files: ['extra.json'], overwrite_modified: ['extra.json'] },
      expect.anything()
    );
  });

  it('hands on the restore route results, and asks for an older revision only when told to', async () => {
    const result = { message: 'revision 1', name: 'alpha.json', outcome: 'added', replaced_revision: 2, revision: 1 };

    api.restoreExternalCatalogFile.mockResolvedValue({ results: [result], status });
    const { restoreExternalCatalogFile } = await import('./externalCatalogStore');

    await expect(restoreExternalCatalogFile('alpha.json', true)).resolves.toEqual([result]);
    expect(api.restoreExternalCatalogFile).toHaveBeenCalledWith('alpha.json', true, expect.anything());

    await restoreExternalCatalogFile('alpha.json');
    expect(api.restoreExternalCatalogFile).toHaveBeenLastCalledWith('alpha.json', false, expect.anything());
  });

  it('reads the listing again when the server refuses, and does not fall back for other failures', async () => {
    const { ApiError } = await import('@platform/transport/http');

    api.restoreExternalCatalogFile.mockRejectedValue(new ApiError('boom', 500));
    api.getExternalCatalogStatus.mockResolvedValue(status);
    const { restoreExternalCatalogFile } = await import('./externalCatalogStore');

    await expect(restoreExternalCatalogFile('extra.json')).rejects.toThrow('boom');
    expect(api.updateExternalCatalog).not.toHaveBeenCalled();
    expect(api.getExternalCatalogStatus).toHaveBeenCalledTimes(1);
  });
});

describe('getOlderRevisionRefusal', () => {
  it('reads the revisions of the refusal, and nothing from any other error', async () => {
    const { ApiError } = await import('@platform/transport/http');
    const { getOlderRevisionRefusal } = await import('./externalCatalogStore');
    const refusal = JSON.stringify({
      detail: { available_revision: 1, code: 'older_revision_only', installed_revision: 2, message: 'm' },
    });

    expect(getOlderRevisionRefusal(new ApiError(refusal, 409))).toEqual({ available: 1, installed: 2 });
    expect(getOlderRevisionRefusal(new ApiError(refusal, 500))).toBeNull();
    expect(getOlderRevisionRefusal(new ApiError('{"detail":"another operation is running"}', 409))).toBeNull();
    expect(getOlderRevisionRefusal(new Error('x'))).toBeNull();
  });
});

describe('removeExternalCatalogFile', () => {
  beforeEach(() => {
    vi.resetModules();
    Object.values(api).forEach((mock) => mock.mockReset());
  });

  it('reads the listing again when the server refuses, and still reports the refusal', async () => {
    const { ApiError } = await import('@platform/transport/http');

    api.removeExternalCatalogFile.mockRejectedValue(new ApiError('{"detail":"another operation is running"}', 409));
    api.getExternalCatalogStatus.mockResolvedValue(status);
    const { removeExternalCatalogFile } = await import('./externalCatalogStore');

    await expect(removeExternalCatalogFile('extra.json')).rejects.toThrow('another operation');
    expect(api.getExternalCatalogStatus).toHaveBeenCalledTimes(1);
  });

  it('adopts the status of a successful removal without a second read', async () => {
    api.removeExternalCatalogFile.mockResolvedValue(status);
    const { removeExternalCatalogFile } = await import('./externalCatalogStore');

    await removeExternalCatalogFile('extra.json');
    expect(api.getExternalCatalogStatus).not.toHaveBeenCalled();
  });
});
