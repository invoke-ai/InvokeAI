import { createControlLayer } from '@workbench/canvas-engine/api';
import { stacksFrom } from '@workbench/canvas-engine/document-model/documentFixtures.testStub';
import { MAX_SUPPORTED_CANVAS_SCHEMA_VERSION } from '@workbench/canvasSchemaVersion';
import { createDraftProject } from '@workbench/workbenchState';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { ProjectBoardItemDTO, ProjectBoardSnapshotDTO } from './api';
import type * as apiModule from './api';
import type * as coversModule from './covers';
import type * as assetTransportModule from './invk/assetTransport';
import type * as projectFileModule from './projectFile';
import type { ProjectPushOutcome } from './projectFlush';
import type * as persistenceModule from './syncedPersistence';

import { ProjectCreateAbsentError } from './api';

/** Verify fresh IDs, no overwrites, and format rejection before server mutation. */

const api = vi.hoisted(() => ({
  createProjectSettled: vi.fn(),
  deleteClientStateValue: vi.fn(() => Promise.resolve()),
  getClientStateValue: vi.fn(() => Promise.resolve(null)),
  getProject: vi.fn(),
  invalidateBoardLists: vi.fn(),
  // Every export enumerates the project's board; most of these cases do not care what is on it.
  getProjectBoardSnapshot: vi.fn((): Promise<ProjectBoardSnapshotDTO> =>
    Promise.resolve({ boards: [{ archived: false, board_id: 'inbox', is_inbox: true, items: [], name: 'Project' }] })
  ),
  isProjectNotFoundError: (error: unknown) =>
    typeof error === 'object' && error !== null && 'status' in error && error.status === 404,
  setClientStateValue: vi.fn(() => Promise.resolve()),
}));

const downloads = vi.hoisted(() => ({ downloadBlob: vi.fn(), downloadText: vi.fn() }));

const covers = vi.hoisted(() => ({ recordProjectCover: vi.fn() }));
const fontTransport = vi.hoisted(() => ({
  download: vi.fn(),
  remove: vi.fn(async () => {}),
  upload: vi.fn(),
  validate: vi.fn(async () => {}),
}));
vi.mock('./invk/fontTransport', () => ({ createFontArchiveTransport: () => fontTransport }));

const transport = vi.hoisted(() => ({
  coverExtensionForMime: () => 'webp',
  createAssetExportTransport: () => ({
    fetchImageBytes: transport.fetchImageBytes,
    fetchImageThumbnail: transport.fetchImageThumbnail,
    fetchVideoBytes: transport.fetchVideoBytes,
  }),
  createStagingBoard: vi.fn(() => Promise.resolve('staging-board')),
  deleteArchiveImages: vi.fn(() => Promise.resolve()),
  deleteArchiveVideos: vi.fn(() => Promise.resolve()),
  deleteStagingBoard: vi.fn(() => Promise.resolve()),
  fetchImageBytes: vi.fn((imageName: string): Promise<Uint8Array | null> =>
    Promise.resolve(new TextEncoder().encode(`bytes:${imageName}`))
  ),
  fetchImageThumbnail: vi.fn(() => Promise.resolve(null)),
  fetchVideoBytes: vi.fn((videoName: string): Promise<Uint8Array | null> =>
    Promise.resolve(new TextEncoder().encode(`bytes:${videoName}`))
  ),
  findExistingImageNames: vi.fn((_names: readonly string[]) => Promise.resolve(new Set<string>())),
  findExistingVideoNames: vi.fn((_names: readonly string[]) => Promise.resolve(new Set<string>())),
  mimeForEntryName: () => 'image/png',
  getBoardProjectId: vi.fn((): Promise<string | null> => Promise.resolve(null)),
  placeBoardInProject: vi.fn(() => Promise.resolve()),
  starImages: vi.fn((_names: readonly string[]) => Promise.resolve({ failed: [] as string[] })),
  starVideos: vi.fn((_names: readonly string[]) => Promise.resolve({ failed: [] as string[] })),
  uploadArchiveImage: vi.fn((_bytes: Uint8Array, fileName: string) =>
    Promise.resolve({ height: 1, imageName: `server-${fileName}`, width: 1 })
  ),
  uploadArchiveVideo: vi.fn((_bytes: Uint8Array, fileName: string) =>
    Promise.resolve({ videoName: `server-${fileName}` })
  ),
  uploadBoardImage: vi.fn((_bytes: Uint8Array, fileName: string) =>
    Promise.resolve({ height: 1, imageName: `board-${fileName}`, width: 1 })
  ),
  uploadBoardVideo: vi.fn((_bytes: Uint8Array, fileName: string) =>
    Promise.resolve({ videoName: `board-${fileName}` })
  ),
}));

vi.mock('./api', async (importOriginal) => ({
  ...(await importOriginal<typeof apiModule>()),
  ...api,
}));
vi.mock('./covers', async (importOriginal) => ({
  ...(await importOriginal<typeof coversModule>()),
  recordProjectCover: covers.recordProjectCover,
}));
vi.mock('@platform/browser/downloadBlob', () => downloads);
// Preserve real cancellation predicates so cancellation cannot masquerade as missing assets.
vi.mock('./invk/assetTransport', async (importOriginal) => ({
  ...(await importOriginal<typeof assetTransportModule>()),
  ...transport,
}));

let projectFile: typeof projectFileModule;
let persistence: typeof persistenceModule;

const deferred = <T>() => {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((resolvePromise) => {
    resolve = resolvePromise;
  });

  return { promise, resolve };
};

const rasterImageLayer = (id: string, imageName: string) => ({
  blendMode: 'normal' as const,
  id,
  isEnabled: true,
  isLocked: false,
  name: id,
  opacity: 1,
  source: { image: { height: 1, imageName, width: 1 }, type: 'image' as const },
  transform: { rotation: 0, scaleX: 1, scaleY: 1, x: 0, y: 0 },
  type: 'raster' as const,
});

const projectWithRestorableAssets = (includeVideo = true) => {
  const project = createDraftProject([]);

  return {
    ...project,
    canvas: {
      ...project.canvas,
      document: {
        ...project.canvas.document,
        stacks: stacksFrom([rasterImageLayer('restored-image', 'archive-image.png')]),
      },
    },
    // A video only a workflow input would name: the document carries it wherever the split puts the field.
    ...(includeVideo
      ? { invocation: { ...project.invocation, futureVideoInput: { video_name: 'archive-video.mp4' } } }
      : {}),
  };
};

const capturedArchive = (): File => {
  const [blob, fileName] = downloads.downloadBlob.mock.calls.at(-1)! as [Blob, string];

  return new File([blob], fileName);
};

/** The server answers with the board it claimed, and with the workspace the create stored beside the content. */
const acceptCreate = (): void => {
  api.createProjectSettled.mockImplementation(
    (request: {
      board_id?: string;
      data?: Record<string, unknown>;
      minimum_canvas_schema_version?: number;
      name: string;
      project_id?: string;
      workspace?: Record<string, unknown>;
    }) =>
      Promise.resolve({
        board_id: request.board_id ?? 'server-created-board',
        created_at: '2026-06-10 10:00:00.000',
        data: request.data ?? {},
        minimum_canvas_schema_version: request.minimum_canvas_schema_version ?? 2,
        name: request.name,
        project_id: request.project_id ?? '',
        revision: 1,
        updated_at: '2026-06-10 10:00:00.000',
        workspace: request.workspace
          ? { data: request.workspace, revision: 1, updated_at: '2026-06-10 10:00:00.000' }
          : null,
      })
  );
};

/** The workspace the create carried, as the request names it. */
const createdWorkspace = (call = 0): Record<string, unknown> =>
  (api.createProjectSettled.mock.calls[call]![0] as { workspace: Record<string, unknown> }).workspace;

beforeEach(async () => {
  vi.resetModules();
  vi.resetAllMocks();

  projectFile = await import('./projectFile');
  persistence = await import('./syncedPersistence');
});

describe('exportOpenProject', () => {
  it("writes an open project's document after its canvas pixels reach it", async () => {
    const { registerOpenProject, unregisterOpenProject } = await import('./syncStore');
    const requested = { ...createDraftProject([]), name: 'Before barrier' };
    const order: string[] = [];
    api.getProject.mockResolvedValue({
      data: persistence.serializeProjectDocument(requested),
      name: requested.name,
      project_id: requested.id,
      revision: 1,
    });
    registerOpenProject(requested.id, {
      close: vi.fn(),
      current: vi.fn(() => {
        order.push('current');
        return { ...requested, name: 'After barrier' };
      }),
      deleteOnServer: vi.fn(),
      flush: vi.fn(() => Promise.resolve<ProjectPushOutcome>({ documentJson: '{}', kind: 'acknowledged' })),
      flushPixels: vi.fn(() => {
        order.push('flushPixels');
        return Promise.resolve();
      }),
      markDeleted: vi.fn(),
      rename: vi.fn(),
      unmarkDeleted: vi.fn(),
    });

    try {
      await projectFile.exportOpenProject(requested);
    } finally {
      unregisterOpenProject(requested.id);
    }

    expect(order.slice(0, 2)).toEqual(['flushPixels', 'current']);
    expect(downloads.downloadBlob.mock.calls[0]![1]).toBe('After barrier.invk');
  });
});

describe('exportLibraryProject', () => {
  it('exports a closed project straight from its server record', async () => {
    const document = persistence.serializeProjectDocument({ ...createDraftProject([]), name: 'Closed' });

    api.getProject.mockResolvedValue({ data: document, name: 'Closed', project_id: 'p1', revision: 3 });

    await projectFile.exportLibraryProject('p1');

    expect(api.getProject).toHaveBeenCalledWith('p1', expect.anything());
    expect(downloads.downloadBlob.mock.calls[0]![1]).toBe('Closed.invk');
  });

  it('canonicalizes a supported legacy server record before exporting it', async () => {
    const document = {
      ...persistence.serializeProjectDocument({ ...createDraftProject([]), name: 'Legacy' }),
      events: [{ id: 'legacy-event' }],
      graphHistory: [{ id: 'legacy-graph' }],
      queue: { items: [{ id: 'legacy-queue' }] },
    };

    api.getProject.mockResolvedValue({ data: document, name: 'Legacy', project_id: 'p1', revision: 3 });

    await projectFile.exportLibraryProject('p1');

    const { readArchive, readEntryText } = await import('./invk/archive');
    const [blob] = downloads.downloadBlob.mock.calls.at(-1)! as [Blob];
    const entries = await readArchive(new Uint8Array(await blob.arrayBuffer()));
    const exported = JSON.parse(readEntryText(entries.get('project.json')!)) as Record<string, unknown>;

    expect(exported.documentSchemaVersion).toBe(4);
    expect(exported).not.toHaveProperty('events');
    expect(exported).not.toHaveProperty('graphHistory');
    expect(exported).not.toHaveProperty('queue');
  });

  it('exports a future-schema server record verbatim for recovery', async () => {
    const document = { documentSchemaVersion: 5, futureField: { value: 42 }, id: 'future', name: 'Future' };

    api.getProject.mockResolvedValue({
      data: document,
      minimum_canvas_schema_version: 3,
      minimum_document_schema_version: 5,
      name: 'Future',
      project_id: 'p1',
      revision: 3,
      workspace: null,
    });

    await projectFile.exportLibraryProject('p1');

    const { readArchive, readEntryText } = await import('./invk/archive');
    const [blob] = downloads.downloadBlob.mock.calls.at(-1)! as [Blob];
    const entries = await readArchive(new Uint8Array(await blob.arrayBuffer()));

    expect(JSON.parse(readEntryText(entries.get('project.json')!))).toEqual(document);
  });

  it('stamps a recovery export with the server floor when it is above the content format', async () => {
    const document = { documentSchemaVersion: 4, futureField: { value: 42 }, id: 'future', name: 'Future' };

    api.getProject.mockResolvedValue({
      data: document,
      minimum_canvas_schema_version: 3,
      minimum_document_schema_version: 6,
      name: 'Future',
      project_id: 'p1',
      revision: 3,
      workspace: null,
    });

    await projectFile.exportLibraryProject('p1');

    const { readArchive, readEntryText } = await import('./invk/archive');
    const [blob] = downloads.downloadBlob.mock.calls.at(-1)! as [Blob];
    const entries = await readArchive(new Uint8Array(await blob.arrayBuffer()));

    expect(JSON.parse(readEntryText(entries.get('project.json')!))).toEqual(document);
    expect(JSON.parse(readEntryText(entries.get('manifest.json')!))).toMatchObject({ documentSchemaVersion: 6 });
  });

  /** Flush open projects before export to include unacknowledged edits. */
  it('flushes an open project before reading its record', async () => {
    const { registerOpenProject, unregisterOpenProject } = await import('./syncStore');
    const order: string[] = [];
    const flush = vi.fn(() => {
      order.push('flush');
      return Promise.resolve<ProjectPushOutcome>({ documentJson: '{}', kind: 'acknowledged' });
    });

    api.getProject.mockImplementation(() => {
      order.push('get');

      return Promise.resolve({
        data: persistence.serializeProjectDocument({ ...createDraftProject([]), name: 'Open' }),
        name: 'Open',
        project_id: 'p1',
        revision: 3,
      });
    });
    registerOpenProject('p1', {
      close: vi.fn(),
      deleteOnServer: vi.fn(),
      flush,
      current: vi.fn(() => undefined),
      flushPixels: vi.fn(() => {
        order.push('flushPixels');
        return Promise.resolve();
      }),
      markDeleted: vi.fn(),
      rename: vi.fn(),
      unmarkDeleted: vi.fn(),
    });

    try {
      await projectFile.exportLibraryProject('p1');
    } finally {
      unregisterOpenProject('p1');
    }

    expect(flush).toHaveBeenCalledTimes(1);
    expect(order).toEqual(['flushPixels', 'flush', 'get']);
  });

  /** Require an acknowledged flush before reading/exporting server bytes. */
  it('refuses to export a project whose flush never reached the server', async () => {
    const { registerOpenProject, unregisterOpenProject } = await import('./syncStore');

    registerOpenProject('p1', {
      close: vi.fn(),
      deleteOnServer: vi.fn(),
      flush: vi.fn(() => Promise.resolve<ProjectPushOutcome>({ documentJson: '{}', kind: 'unsynced' })),
      current: vi.fn(() => undefined),
      flushPixels: vi.fn(() => Promise.resolve()),
      markDeleted: vi.fn(),
      rename: vi.fn(),
      unmarkDeleted: vi.fn(),
    });

    try {
      await expect(projectFile.exportLibraryProject('p1')).rejects.toMatchObject({
        name: 'ProjectFlushError',
        reason: 'unsynced',
      });
    } finally {
      unregisterOpenProject('p1');
    }

    expect(api.getProject).not.toHaveBeenCalled();
    expect(downloads.downloadBlob).not.toHaveBeenCalled();
  });
});

/** Partial-loss outcomes must reach callers. */
describe('what a transfer reports', () => {
  const projectWithImages = () => {
    const project = createDraftProject([]);

    return {
      ...project,
      canvas: {
        ...project.canvas,
        document: {
          ...project.canvas.document,
          stacks: stacksFrom([rasterImageLayer('l1', 'a.png'), rasterImageLayer('l2', 'b.png')]),
        },
      },
      name: 'Two layers',
    };
  };

  it('names the assets the server would not serve', async () => {
    const document = { ...persistence.serializeProjectDocument(createDraftProject([])), ...projectWithImages() };

    api.getProject.mockResolvedValue({ data: document, name: 'Two layers', project_id: 'p1', revision: 1 });
    transport.fetchImageBytes.mockImplementation((imageName: string) =>
      Promise.resolve(imageName === 'b.png' ? null : new TextEncoder().encode('bytes'))
    );

    const outcome = await projectFile.exportLibraryProject('p1');

    expect(outcome.documentReferenceIssues).toEqual([{ kind: 'image', name: 'b.png', reason: 'fetch-failed' }]);
    expect(outcome.fileName).toBe('Two layers.invk');
  });
});

/** Copy imported board media to fresh identities; adopting existing names would move another board's media. */
describe('importing a project board', () => {
  const boardProject = () => {
    const project = createDraftProject([]);

    return {
      ...project,
      canvas: {
        ...project.canvas,
        document: { ...project.canvas.document, stacks: stacksFrom([rasterImageLayer('l1', 'shared.png')]) },
      },
      name: 'Board project',
    };
  };

  const inboxItems: ProjectBoardItemDTO[] = [
    { category: 'general', created_at: '2026-03-04T05:06:07.100Z', kind: 'image', name: 'shared.png', starred: true },
    {
      category: 'user',
      created_at: '2026-03-04T05:06:07.200Z',
      kind: 'image',
      name: 'unreferenced.png',
      starred: false,
    },
    { category: 'general', created_at: '2026-03-04T05:06:07.300Z', kind: 'video', name: 'clip.mp4', starred: false },
  ];
  const boardSnapshot = (): ProjectBoardSnapshotDTO => ({
    boards: [{ archived: false, board_id: 'source-inbox', is_inbox: true, items: inboxItems, name: 'Board project' }],
  });
  const exportedBoardArchive = async (): Promise<File> => {
    api.getProjectBoardSnapshot.mockResolvedValue(boardSnapshot());
    await projectFile.exportOpenProject(boardProject());

    return capturedArchive();
  };

  const uploadedBoardNames = () => transport.uploadBoardImage.mock.calls.map(([, fileName]) => fileName);

  it('stages the board, restores its media under fresh names, and claims it on create', async () => {
    acceptCreate();

    const archive = await exportedBoardArchive();
    const outcome = await projectFile.importProjectFile(archive);

    expect(transport.createStagingBoard).toHaveBeenCalledWith('Board project', expect.anything());
    expect(uploadedBoardNames().sort()).toEqual(['shared.png', 'unreferenced.png']);
    expect(transport.uploadBoardImage).toHaveBeenCalledWith(expect.anything(), 'unreferenced.png', {
      boardId: 'staging-board',
      category: 'user',
      contentType: 'image/png',
      // The source's creation time travels through the file, so the copy sorts as the original did.
      createdAt: '2026-03-04T05:06:07.200Z',
      signal: expect.anything(),
    });
    expect(transport.uploadBoardVideo).toHaveBeenCalledWith(
      expect.anything(),
      'clip.mp4',
      expect.objectContaining({ createdAt: '2026-03-04T05:06:07.300Z' })
    );
    expect(api.createProjectSettled.mock.calls[0]![0]).toMatchObject({ board_id: 'staging-board' });
    expect(outcome.boardItemIssues).toEqual([]);
    expect(outcome.documentReferenceIssues).toEqual([]);
  });

  it('drops library links on import: a portable file never acquires a write target', async () => {
    acceptCreate();
    api.getProjectBoardSnapshot.mockResolvedValue(boardSnapshot());
    const project = boardProject();
    await projectFile.exportOpenProject({
      ...project,
      workflows: {
        ...project.workflows,
        entries: project.workflows.entries.map((entry) => ({
          ...entry,
          source: { libraryWorkflowId: 'lib-1', revision: 2 },
        })),
      },
    });

    await projectFile.importProjectFile(capturedArchive());

    const { data } = api.createProjectSettled.mock.calls[0]![0] as {
      data: { workflows: { entries: { document: { id: string }; source?: unknown }[] } };
    };

    expect(data.workflows.entries).toHaveLength(1);
    expect(data.workflows.entries[0]).not.toHaveProperty('source');
  });

  it('refuses an incompatible archive before staging or restoring any media', async () => {
    const { binaryEntry, readArchive, readEntryText, textEntry, writeArchive } = await import('./invk/archive');

    await projectFile.exportOpenProject(boardProject());

    const original = capturedArchive();
    const entries = await readArchive(new Uint8Array(await original.arrayBuffer()));
    const manifest = JSON.parse(readEntryText(entries.get('manifest.json')!)) as Record<string, unknown>;

    const rewrittenEntries = new Map([...entries].map(([path, bytes]) => [path, binaryEntry(bytes)]));

    rewrittenEntries.set(
      'manifest.json',
      textEntry(JSON.stringify({ ...manifest, minimumCanvasSchemaVersion: MAX_SUPPORTED_CANVAS_SCHEMA_VERSION + 1 }))
    );
    const archive = new File([await writeArchive(rewrittenEntries)], original.name);

    await expect(projectFile.importProjectFile(archive)).rejects.toMatchObject({ reason: 'unsupported-version' });

    expect(transport.createStagingBoard).not.toHaveBeenCalled();
    expect(transport.uploadBoardImage).not.toHaveBeenCalled();
    expect(transport.uploadBoardVideo).not.toHaveBeenCalled();
    expect(api.createProjectSettled).not.toHaveBeenCalled();
  });

  it('deletes the media it created and then the staging board when the create fails', async () => {
    const account = await import('@platform/state/accountLifecycle');
    const primaryFailure = new ProjectCreateAbsentError(new Error('project create rejected'));

    account.accountLifecycle.activate('board-rollback-user');

    const archive = await exportedBoardArchive();

    api.createProjectSettled.mockRejectedValue(primaryFailure);

    await expect(projectFile.importProjectFile(archive)).rejects.toBe(primaryFailure);

    expect(transport.deleteArchiveImages).toHaveBeenCalledWith(
      ['board-shared.png', 'board-unreferenced.png'],
      expect.anything()
    );
    expect(transport.deleteArchiveVideos).toHaveBeenCalledWith(['board-clip.mp4'], expect.anything());
    expect(transport.deleteStagingBoard).toHaveBeenCalledWith('staging-board', expect.anything());
    account.accountLifecycle.invalidate();
  });

  it('leaves the staging board alone when a rejected create may already have landed', async () => {
    const account = await import('@platform/state/accountLifecycle');
    const primaryFailure = new Error('connection ended after create');

    account.accountLifecycle.activate('board-ambiguous-user');

    const archive = await exportedBoardArchive();

    api.createProjectSettled.mockRejectedValue(primaryFailure);

    await expect(projectFile.importProjectFile(archive)).rejects.toBe(primaryFailure);

    expect(transport.deleteStagingBoard).not.toHaveBeenCalled();
    expect(transport.deleteArchiveImages).not.toHaveBeenCalled();
    account.accountLifecycle.invalidate();
  });
});

describe('importProjectFile', () => {
  it('round-trips an exported project under a fresh id', async () => {
    const project = { ...createDraftProject([]), name: 'Exported project' };

    acceptCreate();
    await projectFile.exportOpenProject(project);

    const { record } = await projectFile.importProjectFile(capturedArchive());

    expect(record.project_id).not.toBe(project.id);
    expect(record.name).toBe('Exported project');

    const createRequest = api.createProjectSettled.mock.calls[0]![0] as {
      data: Record<string, unknown>;
      project_id: string;
    };

    expect(createRequest.data.id).toBe(createRequest.project_id);
  });

  it('carries a sequence and its clip media through export and import at document schema 5', async () => {
    const sequence = { clips: [{ id: 'clip', source: { in: 0, out: 1, stream: 'video', videoName: 'cut.mp4' } }] };
    const project = { ...createDraftProject([]), name: 'Cut', sequence };

    acceptCreate();
    await projectFile.exportOpenProject(project);
    const { readArchive, readEntryText } = await import('./invk/archive');
    const entries = await readArchive(new Uint8Array(await capturedArchive().arrayBuffer()));
    expect(JSON.parse(readEntryText(entries.get('manifest.json')!))).toMatchObject({ documentSchemaVersion: 5 });
    expect(transport.fetchVideoBytes).toHaveBeenCalledWith('cut.mp4', expect.anything());

    await projectFile.importProjectFile(capturedArchive());

    const createRequest = api.createProjectSettled.mock.calls[0]![0] as {
      data: { sequence: typeof sequence };
      minimum_document_schema_version: number;
    };
    expect(createRequest.minimum_document_schema_version).toBe(5);
    expect(createRequest.data.sequence.clips[0]!.source).toEqual({
      ...sequence.clips[0]!.source,
      videoName: 'server-cut.mp4',
    });
  });

  it('carries a noise adjustment through export and import at canvas schema 5', async () => {
    const noise = {
      amount: 0.2,
      distribution: 'gaussian' as const,
      grain: 'chroma' as const,
      id: 'noise',
      isEnabled: true,
      response: 'midtones' as const,
      seed: 12,
      size: 2,
      type: 'noise' as const,
    };
    const draft = createDraftProject([]);
    const project = {
      ...draft,
      canvas: {
        ...draft.canvas,
        document: {
          ...draft.canvas.document,
          stacks: stacksFrom([
            {
              ...rasterImageLayer('grain', 'unused.png'),
              adjustments: [noise],
              source: { bitmap: null, type: 'paint' as const },
            },
          ]),
          version: 5 as const,
        },
        version: 5 as const,
      },
      name: 'Grain',
    };

    acceptCreate();
    await projectFile.exportOpenProject(project);
    const { readArchive, readEntryText } = await import('./invk/archive');
    const entries = await readArchive(new Uint8Array(await capturedArchive().arrayBuffer()));
    expect(JSON.parse(readEntryText(entries.get('manifest.json')!))).toMatchObject({ minimumCanvasSchemaVersion: 5 });

    await projectFile.importProjectFile(capturedArchive());

    const createRequest = api.createProjectSettled.mock.calls[0]![0] as {
      data: { canvas: { document: { stacks: { raster: { adjustments?: unknown }[] } }; version: number } };
      minimum_canvas_schema_version: number;
    };
    expect(createRequest.minimum_canvas_schema_version).toBe(5);
    expect(createRequest.data.canvas.version).toBe(5);
    expect(createRequest.data.canvas.document.stacks.raster[0]?.adjustments).toEqual([noise]);
  });

  it('carries a typed control layer through export and import at canvas schema 6', async () => {
    const typed = {
      ...createControlLayer({ base: null, id: 'pose', name: 'Pose' }),
      controlType: 'pose' as const,
      detection: null,
    };
    const draft = createDraftProject([]);
    const project = {
      ...draft,
      canvas: {
        ...draft.canvas,
        document: { ...draft.canvas.document, stacks: stacksFrom([typed]), version: 6 as const },
        version: 6 as const,
      },
      name: 'Pose',
    };

    acceptCreate();
    await projectFile.exportOpenProject(project);
    const { readArchive, readEntryText } = await import('./invk/archive');
    const entries = await readArchive(new Uint8Array(await capturedArchive().arrayBuffer()));
    expect(JSON.parse(readEntryText(entries.get('manifest.json')!))).toMatchObject({ minimumCanvasSchemaVersion: 6 });

    await projectFile.importProjectFile(capturedArchive());

    const createRequest = api.createProjectSettled.mock.calls[0]![0] as {
      data: { canvas: { document: { stacks: { control: Record<string, unknown>[] } }; version: number } };
      minimum_canvas_schema_version: number;
    };
    expect(createRequest.minimum_canvas_schema_version).toBe(6);
    expect(createRequest.data.canvas.version).toBe(6);
    expect(createRequest.data.canvas.document.stacks.control[0]).toMatchObject({
      controlType: 'pose',
      detection: null,
    });
  });

  describe('Auto-switch of an imported project', () => {
    /** A project as a build before Auto-switch saved it: the old progress toggle, no mode. */
    const legacySettingsProject = () => {
      const project = createDraftProject([]);
      const { viewerAutoSwitch: _mode, ...settings } = project.settings;

      return {
        ...project,
        settings: { ...settings, showProgressImagesInViewer: false } as unknown as typeof project.settings,
      };
    };

    it('starts an archive from before the mode on In progress, as a new project', async () => {
      acceptCreate();
      await projectFile.exportOpenProject(legacySettingsProject());

      await projectFile.importProjectFile(capturedArchive());

      expect(createdWorkspace()).toMatchObject({ settings: { viewerAutoSwitch: 'progress' } });
    });
  });

  /** Strip installation state on import too; skipped references cannot be remapped or reported. */
  it('strips a stranger’s gallery selection from a document it did not write', async () => {
    acceptCreate();
    const envelope = {
      document: {
        ...createDraftProject([]),
        name: 'Handed over',
        widgetInstances: {
          'gallery-1': {
            state: {
              values: {
                compareImage: { imageName: 'theirs-compare.png', imageUrl: '' },
                selectedImage: { imageName: 'theirs-selected.png', kind: 'image' },
                selectedImageNames: ['image:theirs-selected.png'],
              },
            },
            typeId: 'gallery',
          },
        },
      },
      kind: 'invokeai-project',
      version: 1,
    };
    const file = new File([JSON.stringify(envelope)], 'handed-over.invokeproject.json');

    await projectFile.importProjectFile(file);

    const { data } = api.createProjectSettled.mock.calls[0]![0] as { data: Record<string, unknown> };
    const serialized = JSON.stringify(data);

    expect(serialized).not.toContain('theirs-compare.png');
    expect(serialized).not.toContain('theirs-selected.png');
  });

  it('refuses a damaged document before any asset or project mutation', async () => {
    const { binaryEntry, textEntry, writeArchive } = await import('./invk/archive');
    const blob = await writeArchive(
      new Map([
        [
          'manifest.json',
          textEntry(
            JSON.stringify({
              appVersion: '7.0',
              contents: 'workbench-project',
              createdAt: '',
              name: 'No layout',
              version: 2,
            })
          ),
        ],
        [
          'project.json',
          textEntry(
            JSON.stringify({
              imageName: 'missing-layout.png',
              name: 'No layout',
              video_name: 'missing-layout.mp4',
            })
          ),
        ],
        ['images/missing-layout.png', binaryEntry(new Uint8Array([1]))],
        ['videos/missing-layout.mp4', binaryEntry(new Uint8Array([2]))],
      ])
    );

    await expect(projectFile.importProjectFile(new File([blob], 'broken.invk'))).rejects.toMatchObject({
      reason: 'damaged',
    });
    expect(transport.createStagingBoard).not.toHaveBeenCalled();
    expect(transport.findExistingImageNames).not.toHaveBeenCalled();
    expect(transport.findExistingVideoNames).not.toHaveBeenCalled();
    expect(transport.uploadArchiveImage).not.toHaveBeenCalled();
    expect(transport.uploadArchiveVideo).not.toHaveBeenCalled();
    expect(api.createProjectSettled).not.toHaveBeenCalled();
    expect(covers.recordProjectCover).not.toHaveBeenCalled();
  });

  it('canonicalizes a legacy document before restoring assets and persisting it', async () => {
    const { binaryEntry, textEntry, writeArchive } = await import('./invk/archive');
    const project = createDraftProject([]);
    const document = {
      ...persistence.serializeProjectDocument(project),
      canvas: {
        ...project.canvas,
        document: {
          ...project.canvas.document,
          stacks: stacksFrom([rasterImageLayer('image-layer', 'legacy.png')]),
        },
      },
      futureDocumentKey: { survives: true },
      invocation: { sourceId: 'project-graph' },
      name: ' Legacy project ',
    };
    const blob = await writeArchive(
      new Map([
        [
          'manifest.json',
          textEntry(
            JSON.stringify({
              appVersion: '7.0',
              contents: 'workbench-project',
              createdAt: '',
              name: 'Legacy project',
              version: 2,
            })
          ),
        ],
        ['project.json', textEntry(JSON.stringify(document))],
        ['images/legacy.png', binaryEntry(new Uint8Array([1]))],
      ])
    );

    acceptCreate();

    await projectFile.importProjectFile(new File([blob], 'legacy.invk'));

    const createRequest = api.createProjectSettled.mock.calls[0]![0] as {
      data: Record<string, unknown>;
      minimum_document_schema_version: number;
    };
    const workspace = createdWorkspace() as { invocation: { sourceId: string } };
    const canvas = createRequest.data.canvas as {
      document: { stacks: { raster: Array<{ source: { image: { imageName: string } } }> } };
    };

    // Created split, as the editor would save it: fields of neither half do not survive.
    expect(createRequest.minimum_document_schema_version).toBe(4);
    expect(createRequest.data).not.toHaveProperty('futureDocumentKey');
    expect(workspace.invocation.sourceId).toBe('workflow');
    expect(canvas.document.stacks.raster[0]?.source.image.imageName).toBe('server-legacy.png');
  });

  it('imports the shipped legacy JSON envelope under a fresh canonical identity without restoring assets', async () => {
    const legacyDocument = {
      ...persistence.serializeProjectDocument(projectWithRestorableAssets(false)),
      futureDocumentKey: { survives: true },
      id: 'legacy-project-id',
      invocation: { sourceId: 'project-graph' },
      name: ' Legacy JSON project ',
    };
    const file = new File(
      [
        JSON.stringify({
          document: legacyDocument,
          exportedAt: '2026-01-01T00:00:00.000Z',
          kind: 'invokeai-project',
          version: 1,
        }),
      ],
      'Legacy JSON project.invokeproject.json',
      { type: 'application/json' }
    );

    acceptCreate();

    const { record } = await projectFile.importProjectFile(file);
    const request = api.createProjectSettled.mock.calls[0]![0] as {
      data: Record<string, unknown>;
      name: string;
      project_id: string;
    };

    expect(record.name).toBe('Legacy JSON project');
    expect(request.project_id).not.toBe('legacy-project-id');
    expect(request.data.id).toBe(request.project_id);
    expect(createdWorkspace()).toMatchObject({ invocation: { sourceId: 'workflow' } });
    // Even a file without boards stages an inbox first: the create claims it and the workspace opens on it.
    expect(transport.createStagingBoard).toHaveBeenCalledExactlyOnceWith('Legacy JSON project', expect.anything());
    expect(api.createProjectSettled.mock.calls[0]![0]).toMatchObject({ board_id: 'staging-board' });
    expect(transport.findExistingImageNames).not.toHaveBeenCalled();
    expect(transport.findExistingVideoNames).not.toHaveBeenCalled();
    expect(transport.uploadArchiveImage).not.toHaveBeenCalled();
    expect(transport.uploadArchiveVideo).not.toHaveBeenCalled();
  });

  it('rolls back every authoritative uploaded identity when project creation fails without hiding that failure', async () => {
    const account = await import('@platform/state/accountLifecycle');
    const primaryFailure = new ProjectCreateAbsentError(new Error('project create rejected'));

    account.accountLifecycle.activate('rollback-user');
    await projectFile.exportOpenProject(projectWithRestorableAssets());
    api.createProjectSettled.mockRejectedValue(primaryFailure);
    transport.deleteArchiveImages.mockRejectedValueOnce(new Error('image cleanup failed'));
    transport.deleteArchiveVideos.mockRejectedValueOnce(new Error('video cleanup failed'));

    await expect(projectFile.importProjectFile(capturedArchive())).rejects.toBe(primaryFailure);

    expect(transport.deleteArchiveImages).toHaveBeenCalledWith(['server-archive-image.png'], expect.anything());
    expect(transport.deleteArchiveVideos).toHaveBeenCalledWith(['server-archive-video.mp4'], expect.anything());
    account.accountLifecycle.invalidate();
  });

  it('does not roll back when a rejected create is not proof the project is absent', async () => {
    const account = await import('@platform/state/accountLifecycle');
    const primaryFailure = new Error('connection ended after create');

    account.accountLifecycle.activate('ambiguous-response-user');
    await projectFile.exportOpenProject(projectWithRestorableAssets(false));
    api.createProjectSettled.mockRejectedValue(primaryFailure);

    await expect(projectFile.importProjectFile(capturedArchive())).rejects.toBe(primaryFailure);

    expect(transport.deleteArchiveImages).not.toHaveBeenCalled();
    expect(transport.deleteArchiveVideos).not.toHaveBeenCalled();
    account.accountLifecycle.invalidate();
  });

  it('does not issue destructive rollback requests under a different account', async () => {
    const account = await import('@platform/state/accountLifecycle');

    account.accountLifecycle.activate('rollback-user-a');
    await projectFile.exportOpenProject(projectWithRestorableAssets(false));
    transport.uploadArchiveImage.mockImplementationOnce((_bytes: Uint8Array, fileName: string) => {
      account.accountLifecycle.activate('rollback-user-b');

      return Promise.resolve({ height: 1, imageName: `server-${fileName}`, width: 1 });
    });

    await expect(projectFile.importProjectFile(capturedArchive())).rejects.toThrow('no longer active');

    expect(api.createProjectSettled).not.toHaveBeenCalled();
    expect(transport.deleteArchiveImages).not.toHaveBeenCalled();
    expect(transport.deleteArchiveVideos).not.toHaveBeenCalled();
    account.accountLifecycle.invalidate();
  });

  it('does not upload an account A file after local parsing completes under account B', async () => {
    const account = await import('@platform/state/accountLifecycle');

    acceptCreate();
    await projectFile.exportOpenProject({ ...createDraftProject([]), name: 'Account A project' });

    const file = capturedArchive();
    const bytes = await file.arrayBuffer();
    const contents = deferred<ArrayBuffer>();

    vi.spyOn(file, 'arrayBuffer').mockReturnValue(contents.promise);
    account.accountLifecycle.activate('project-import-a');

    const imported = projectFile.importProjectFile(file);

    account.accountLifecycle.activate('project-import-b');
    contents.resolve(bytes);

    await expect(imported).rejects.toThrow('no longer active');
    expect(api.createProjectSettled).not.toHaveBeenCalled();
    account.accountLifecycle.invalidate();
  });
});

describe('the exporter’s workspace in a project file', () => {
  const entriesOf = async (file: File) => {
    const { readArchive } = await import('./invk/archive');

    return readArchive(new Uint8Array(await file.arrayBuffer()));
  };
  const jsonEntry = async (file: File, entry: string) => {
    const { readEntryText } = await import('./invk/archive');
    const bytes = (await entriesOf(file)).get(entry);

    return bytes === undefined ? undefined : (JSON.parse(readEntryText(bytes)) as Record<string, unknown>);
  };
  const prompted = { ...createDraftProject([]), promptHistory: [{ negativePrompt: null, positivePrompt: 'mine' }] };

  it('carries it to the importer as their own, or leaves the importer a new project’s when left out', async () => {
    acceptCreate();
    await projectFile.exportOpenProject(prompted);
    const included = capturedArchive();
    await projectFile.exportOpenProject(prompted, { includeWorkspace: false });
    const leftOut = capturedArchive();

    expect(await jsonEntry(included, 'manifest.json')).toMatchObject({ documentSchemaVersion: 4, version: 3 });
    expect(await jsonEntry(included, 'workspace.json')).toMatchObject({ promptHistory: prompted.promptHistory });
    expect(await jsonEntry(leftOut, 'workspace.json')).toBeUndefined();
    expect(JSON.stringify(await jsonEntry(leftOut, 'project.json'))).not.toContain('mine');

    await projectFile.importProjectFile(included);
    await projectFile.importProjectFile(leftOut);

    expect(api.createProjectSettled.mock.calls.map(([request]) => request.minimum_document_schema_version)).toEqual([
      4, 4,
    ]);
    expect(createdWorkspace(0).promptHistory).toEqual(prompted.promptHistory);
    expect(createdWorkspace(1).promptHistory).toEqual(createDraftProject([]).promptHistory);
  });

  it('refuses a file whose content a newer document schema wrote, before any mutation', async () => {
    const { binaryEntry, textEntry, writeArchive } = await import('./invk/archive');
    await projectFile.exportOpenProject(prompted);
    const entries = await entriesOf(capturedArchive());
    const manifest = await jsonEntry(capturedArchive(), 'manifest.json');
    const rewritten = new Map([...entries].map(([path, bytes]) => [path, binaryEntry(bytes)]));
    rewritten.set('manifest.json', textEntry(JSON.stringify({ ...manifest, documentSchemaVersion: 6 })));

    await expect(
      projectFile.importProjectFile(new File([await writeArchive(rewritten)], 'newer.invk'))
    ).rejects.toMatchObject({ message: 'Project requires document schema 6.', reason: 'unsupported-version' });
    expect(transport.createStagingBoard).not.toHaveBeenCalled();
    expect(api.createProjectSettled).not.toHaveBeenCalled();
  });
});

describe('embedded font project imports', () => {
  const fontProject = async () => {
    const { sha256Hex } = await import('@platform/browser/sha256');
    const bytes = new Uint8Array([0, 1, 0, 0, 4, 5, 6]);
    const font = {
      contentHash: await sha256Hex(bytes),
      family: 'Example',
      id: 'source-font',
      label: 'Example Regular',
    };
    const project = createDraftProject([]);
    const layer = {
      ...rasterImageLayer('text', 'unused.png'),
      source: {
        align: 'left' as const,
        color: '#ffffff',
        content: 'Portable typography',
        fontFamily: 'Example',
        fontRef: font,
        fontSize: 40,
        fontWeight: 400,
        lineHeight: 1.2,
        type: 'text' as const,
      },
    };
    project.canvas.document.stacks = stacksFrom([layer]);
    fontTransport.download.mockResolvedValue({ bytes, filename: 'Example.ttf' });
    fontTransport.upload.mockResolvedValue({ created: true, font: { ...font, id: 'imported-font' } });
    await projectFile.exportOpenProject(project, { includeFonts: true });
    return capturedArchive();
  };

  it('validates included fonts, installs them privately, and persists remapped references', async () => {
    const archive = await fontProject();
    acceptCreate();
    const result = await projectFile.importProjectFile(archive);
    const { collectFontDependencies } = await import('./invk/fonts');
    expect(collectFontDependencies(result.record.data)[0]?.references).toEqual(['imported-font']);
    expect(fontTransport.validate).toHaveBeenCalledTimes(1);
    expect(fontTransport.upload).toHaveBeenCalledTimes(1);
    expect(fontTransport.remove).not.toHaveBeenCalled();
  });

  it('cleans up newly installed fonts only when failed project creation proves absence', async () => {
    const archive = await fontProject();
    const { ProjectCreateAbsentError: AbsentError } = await import('./api');
    api.createProjectSettled.mockRejectedValue(new AbsentError(new Error('rejected')));
    await expect(projectFile.importProjectFile(archive)).rejects.toBeInstanceOf(AbsentError);
    expect(fontTransport.remove).toHaveBeenCalledWith('imported-font', expect.any(AbortSignal));
    fontTransport.remove.mockClear();
    api.createProjectSettled.mockRejectedValue(new Error('Unknown create outcome'));
    await expect(projectFile.importProjectFile(archive)).rejects.toThrow('Unknown create outcome');
    expect(fontTransport.remove).not.toHaveBeenCalled();
  });
});

describe('importing every board of a project', () => {
  const boardProject = () => {
    const project = createDraftProject([]);

    return {
      ...project,
      canvas: {
        ...project.canvas,
        document: { ...project.canvas.document, stacks: stacksFrom([rasterImageLayer('l1', 'shared.png')]) },
      },
      name: 'Board project',
    };
  };
  const multiBoardSnapshot = (): ProjectBoardSnapshotDTO => ({
    boards: [
      {
        archived: false,
        board_id: 'source-inbox',
        is_inbox: true,
        items: [
          {
            category: 'general',
            created_at: '2026-03-04T05:06:07.100Z',
            kind: 'image',
            name: 'shared.png',
            starred: true,
          },
        ],
        name: 'Board project',
      },
      {
        archived: true,
        board_id: 'source-old',
        is_inbox: false,
        items: [
          {
            category: 'general',
            created_at: '2026-03-04T05:06:07.400Z',
            kind: 'image',
            name: 'old.png',
            starred: false,
          },
        ],
        name: 'Old façades',
      },
      { archived: false, board_id: 'source-empty', is_inbox: false, items: [], name: 'Site plan refs' },
    ],
  });
  const exportedArchive = async (): Promise<File> => {
    acceptCreate();
    api.getProjectBoardSnapshot.mockResolvedValue(multiBoardSnapshot());
    await projectFile.exportOpenProject(boardProject());

    return capturedArchive();
  };

  it('stages a board per archive board, claims the inbox on create, then moves the rest in', async () => {
    const archive = await exportedArchive();
    transport.createStagingBoard
      .mockResolvedValueOnce('staging-inbox')
      .mockResolvedValueOnce('staging-old')
      .mockResolvedValueOnce('staging-empty');

    const outcome = await projectFile.importProjectFile(archive);

    // Named for the user: the inbox after the project, the others after themselves, in the archive's order.
    expect((transport.createStagingBoard.mock.calls as unknown[][]).map((call) => call[0])).toEqual([
      'Board project',
      'Old façades',
      'Site plan refs',
    ]);
    expect(
      (transport.uploadBoardImage.mock.calls as unknown[][]).map((call) => [
        call[1],
        (call[2] as { boardId?: string } | undefined)?.boardId,
      ])
    ).toEqual([
      ['shared.png', 'staging-inbox'],
      ['old.png', 'staging-old'],
    ]);
    expect(api.createProjectSettled.mock.calls[0]![0]).toMatchObject({ board_id: 'staging-inbox' });
    // Only once the project exists: the staged members move in, archived as they were.
    const projectId = outcome.record.project_id;
    expect(transport.placeBoardInProject.mock.calls).toEqual([
      ['staging-old', projectId, true, expect.anything()],
      ['staging-empty', projectId, false, expect.anything()],
    ]);
    // Board lists refreshed before the moves finished would still show the members in the Library.
    expect(api.invalidateBoardLists).toHaveBeenCalledOnce();
    expect(api.invalidateBoardLists.mock.invocationCallOrder[0]).toBeGreaterThan(
      transport.placeBoardInProject.mock.invocationCallOrder[1]!
    );
    expect(outcome.boardIssues).toEqual([]);
    expect(outcome.boardItemIssues).toEqual([]);
  });

  it('deletes every staging board when the create provably did not happen', async () => {
    const archive = await exportedArchive();
    transport.createStagingBoard
      .mockResolvedValueOnce('staging-inbox')
      .mockResolvedValueOnce('staging-old')
      .mockResolvedValueOnce('staging-empty');
    api.createProjectSettled.mockRejectedValueOnce(new ProjectCreateAbsentError(new Error('refused')));

    await expect(projectFile.importProjectFile(archive)).rejects.toBeInstanceOf(ProjectCreateAbsentError);

    expect((transport.deleteStagingBoard.mock.calls as unknown[][]).map((call) => call[0]).sort()).toEqual([
      'staging-empty',
      'staging-inbox',
      'staging-old',
    ]);
    expect(transport.placeBoardInProject).not.toHaveBeenCalled();
  });
});
