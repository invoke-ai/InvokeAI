import { beforeEach, describe, expect, it, vi } from 'vitest';

const api = vi.hoisted(() => ({
  getExternalCatalogStatus: vi.fn(),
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

  it('does not fall back for other failures', async () => {
    const { ApiError } = await import('@platform/transport/http');

    api.restoreExternalCatalogFile.mockRejectedValue(new ApiError('boom', 500));
    const { restoreExternalCatalogFile } = await import('./externalCatalogStore');

    await expect(restoreExternalCatalogFile('extra.json')).rejects.toThrow('boom');
    expect(api.updateExternalCatalog).not.toHaveBeenCalled();
  });
});
