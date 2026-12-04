import openapi from '@api/openapi.json';
import { ApiError } from '@platform/transport/http';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { INVK_MAX_ARCHIVE_BYTES } from './archive';

// The server's cap on one body's name list; the gallery's backend tests hold every name list to the same cap.
const SERVER_CAP = openapi.components.schemas.Body_star_images_in_list.properties.image_names.maxItems;

const mocks = vi.hoisted(() => ({ apiFetch: vi.fn(), apiFetchJson: vi.fn(), apiFetchRaw: vi.fn() }));

vi.mock('@platform/transport/http', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  apiFetch: mocks.apiFetch,
  apiFetchJson: mocks.apiFetchJson,
  apiFetchRaw: mocks.apiFetchRaw,
}));

import {
  copyImagesToBoard,
  copyVideosToBoard,
  createAssetResponseReader,
  createStagingBoard,
  deleteArchiveImages,
  deleteArchiveVideos,
  deleteStagingBoard,
  fetchImageBytes,
  fetchImageThumbnail,
  fetchVideoBytes,
  findExistingVideoNames,
  placeBoardInProject,
  starImages,
  starVideos,
  uploadArchiveImage,
  uploadBoardImage,
  uploadBoardVideo,
} from './assetTransport';

/** The query string is the contract with the upload route; these pin it by hand. */
const uploadQuery = (): URLSearchParams =>
  new URLSearchParams((mocks.apiFetch.mock.calls.at(-1)![0] as string).split('?')[1]);

describe('findExistingVideoNames', () => {
  it('returns a video name when its lookup succeeds', async () => {
    mocks.apiFetchRaw.mockResolvedValue(new Response(null, { status: 200 }));

    await expect(findExistingVideoNames(['present.mp4'])).resolves.toEqual(new Set(['present.mp4']));
  });

  it.each([403, 404])('treats a %i video lookup as absent', async (status) => {
    mocks.apiFetchRaw.mockResolvedValue(new Response(null, { status }));

    await expect(findExistingVideoNames(['missing.mp4'])).resolves.toEqual(new Set());
  });

  it.each([401, 422, 500])('rejects a %i video lookup with an ApiError', async (status) => {
    mocks.apiFetchRaw.mockResolvedValue(new Response('lookup failed', { status }));

    await expect(findExistingVideoNames(['failed.mp4'])).rejects.toBeInstanceOf(ApiError);
  });

  it('propagates a network rejection unchanged', async () => {
    const networkError = new Error('network unavailable');
    mocks.apiFetchRaw.mockRejectedValue(networkError);

    await expect(findExistingVideoNames(['unreachable.mp4'])).rejects.toBe(networkError);
  });
});

describe('import rollback transport', () => {
  beforeEach(() => {
    mocks.apiFetchJson.mockReset();
  });

  it('sends authoritative image and video identities to their batch-delete routes', async () => {
    // Import and assert unconditionally so a missing export cannot skip coverage.
    const signal = new AbortController().signal;

    mocks.apiFetchJson.mockResolvedValue({});
    await deleteArchiveImages(['server-image.png'], signal);
    await deleteArchiveVideos(['server-video.mp4'], signal);

    expect(mocks.apiFetchJson).toHaveBeenNthCalledWith(1, '/api/v1/images/delete', {
      body: JSON.stringify({ image_names: ['server-image.png'] }),
      method: 'POST',
      signal,
    });
    expect(mocks.apiFetchJson).toHaveBeenNthCalledWith(2, '/api/v1/videos/delete', {
      body: JSON.stringify({ video_names: ['server-video.mp4'] }),
      method: 'POST',
      signal,
    });
  });

  it.each([
    ['image', deleteArchiveImages, 'image_names'],
    ['video', deleteArchiveVideos, 'video_names'],
  ] as const)('chunks %s cleanup to the server request ceiling', async (_, cleanUp, requestKey) => {
    const names = Array.from({ length: SERVER_CAP + 1 }, (_, index) => `media-${String(index)}`);

    mocks.apiFetchJson.mockResolvedValue({});
    await cleanUp(names);

    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
    expect(
      mocks.apiFetchJson.mock.calls.map(([, options]) => JSON.parse(options.body as string)[requestKey].length)
    ).toEqual([SERVER_CAP, 1]);
  });

  it('still sends later image cleanup batches after one fails, then reports the failure', async () => {
    const names = Array.from({ length: 2_001 }, (_, index) => `image-${String(index)}.png`);
    const failure = new ApiError('cleanup failed', 500);

    mocks.apiFetchJson.mockResolvedValueOnce({}).mockRejectedValueOnce(failure).mockResolvedValueOnce({});

    await expect(deleteArchiveImages(names)).rejects.toBe(failure);
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(3);
  });
});

describe('board media transport', () => {
  beforeEach(() => {
    mocks.apiFetch.mockReset();
    mocks.apiFetchJson.mockReset();
  });

  it.each([
    [
      'image',
      () =>
        uploadBoardImage(new Uint8Array([1]), 'archived.png', {
          boardId: 'staging',
          category: 'control',
          contentType: 'image/png',
        }),
      { height: 2, image_name: 'fresh.png', width: 3 },
      { height: 2, imageName: 'fresh.png', width: 3 },
      { board_id: 'staging', image_category: 'control', is_intermediate: 'false' },
    ],
    [
      'video',
      () => uploadBoardVideo(new Uint8Array([1]), 'archived.mp4', { boardId: 'staging', category: 'user' }),
      { video_name: 'fresh.mp4' },
      { videoName: 'fresh.mp4' },
      { board_id: 'staging', is_intermediate: 'false', video_category: 'user' },
    ],
  ])('uploads a %s onto the staging board under its archived category', async (_kind, upload, dto, expected, query) => {
    mocks.apiFetch.mockResolvedValue(new Response(JSON.stringify(dto), { status: 201 }));

    await expect(upload()).resolves.toEqual(expected);
    expect(Object.fromEntries(uploadQuery())).toEqual(query);
  });

  it.each([
    ['image', uploadBoardImage, { height: 2, image_name: 'fresh.png', width: 3 }],
    ['video', uploadBoardVideo, { video_name: 'fresh.mp4' }],
  ])('sends the source creation time of an uploaded %s so the server records it', async (_kind, upload, dto) => {
    mocks.apiFetch.mockResolvedValue(new Response(JSON.stringify(dto), { status: 201 }));

    await upload(new Uint8Array([1]), 'archived.bin', {
      boardId: 'staging',
      category: 'general',
      createdAt: '2026-03-04T05:06:07.123Z',
    });

    expect(uploadQuery().get('created_at')).toBe('2026-03-04T05:06:07.123Z');
  });

  /** Document-reference uploads remain private and unboarded. */
  it('keeps document-reference uploads unboarded and private', async () => {
    mocks.apiFetch.mockResolvedValue(
      new Response(JSON.stringify({ height: 1, image_name: 'fresh.png', width: 1 }), { status: 201 })
    );

    await uploadArchiveImage(new Uint8Array([1]), 'referenced.png');

    expect(Object.fromEntries(uploadQuery())).toEqual({ image_category: 'other', is_intermediate: 'false' });
  });

  it('reports every name the star endpoints did not confirm', async () => {
    mocks.apiFetchJson
      .mockResolvedValueOnce({ starred_images: ['kept.png'] })
      .mockResolvedValueOnce({ starred_videos: ['kept.mp4'] });

    await expect(starImages(['kept.png', 'skipped.png'])).resolves.toEqual({ failed: ['skipped.png'] });
    await expect(starVideos(['kept.mp4', 'skipped.mp4'])).resolves.toEqual({ failed: ['skipped.mp4'] });
  });

  it('asks for nothing when there is nothing to star', async () => {
    await expect(starImages([])).resolves.toEqual({ failed: [] });
    await expect(starVideos([])).resolves.toEqual({ failed: [] });
    expect(mocks.apiFetchJson).not.toHaveBeenCalled();
  });

  it.each([
    ['images', copyImagesToBoard, 'image_names', 'image_name', 'source_image_name'],
    ['videos', copyVideosToBoard, 'video_names', 'video_name', 'source_video_name'],
  ] as const)(
    'chunks project %s copies to the server request ceiling',
    async (_, copy, requestKey, nameKey, sourceKey) => {
      const extension = requestKey === 'image_names' ? 'png' : 'mp4';
      const names = Array.from({ length: SERVER_CAP + 1 }, (_, index) => `media-${String(index)}.${extension}`);

      mocks.apiFetchJson.mockImplementation((_path: string, options: { body: string }) => {
        const requested = JSON.parse(options.body)[requestKey] as string[];

        return Promise.resolve({
          copied: requested.map((name) => ({ [nameKey]: `copy-${name}`, [sourceKey]: name })),
          failed: [],
        });
      });

      await expect(copy(names, 'staging')).resolves.toMatchObject({ copied: { length: names.length }, failed: [] });
      expect(mocks.apiFetchJson).toHaveBeenCalledTimes(2);
      expect(
        mocks.apiFetchJson.mock.calls.map(([, options]) => JSON.parse(options.body as string)[requestKey].length)
      ).toEqual([SERVER_CAP, 1]);
    }
  );

  it('finishes an in-flight copy batch after cancellation so its identities remain available for rollback', async () => {
    const controller = new AbortController();
    const names = Array.from({ length: SERVER_CAP + 1 }, (_, index) => `media-${String(index)}.png`);

    mocks.apiFetchJson.mockImplementation((_path: string, options: { body: string; signal?: AbortSignal }) => {
      const requested = JSON.parse(options.body).image_names as string[];
      controller.abort();

      return Promise.resolve({
        copied: requested.map((name) => ({ image_name: `copy-${name}`, source_image_name: name })),
        failed: [],
      });
    });

    await expect(copyImagesToBoard(names, 'staging', controller.signal)).resolves.toMatchObject({
      copied: { length: SERVER_CAP },
      failed: [names.at(-1)],
    });
    expect(mocks.apiFetchJson).toHaveBeenCalledTimes(1);
    expect(mocks.apiFetchJson.mock.calls[0]![1].signal).toBeUndefined();
  });

  it.each([
    ['image', starImages, 'image_names', 'starred_images'],
    ['video', starVideos, 'video_names', 'starred_videos'],
  ] as const)('chunks %s starring to the server request ceiling', async (_, star, requestKey, responseKey) => {
    const names = Array.from({ length: SERVER_CAP + 1 }, (_, index) => `media-${String(index)}`);

    mocks.apiFetchJson.mockImplementation((_path: string, options: { body: string }) => {
      const requested = JSON.parse(options.body)[requestKey] as string[];

      return Promise.resolve({ [responseKey]: requested });
    });

    await expect(star(names)).resolves.toEqual({ failed: [] });
    expect(
      mocks.apiFetchJson.mock.calls.map(([, options]) => JSON.parse(options.body as string)[requestKey].length)
    ).toEqual([SERVER_CAP, 1]);
  });

  it('reports a failed image star batch as unstarred and still stars the rest', async () => {
    const names = Array.from({ length: SERVER_CAP + 1 }, (_, index) => `image-${String(index)}.png`);

    mocks.apiFetchJson
      .mockRejectedValueOnce(new ApiError('star failed', 500))
      .mockResolvedValueOnce({ starred_images: [names[SERVER_CAP]] });

    await expect(starImages(names)).resolves.toEqual({ failed: names.slice(0, SERVER_CAP) });
  });

  it('creates a staging board by name and truncates it as the backend would', async () => {
    mocks.apiFetchJson.mockResolvedValue({ board_id: 'staging' });

    await expect(createStagingBoard('x'.repeat(320))).resolves.toBe('staging');

    const [url, options] = mocks.apiFetchJson.mock.calls[0]! as [string, { method: string }];

    expect(new URLSearchParams(url.split('?')[1]).get('board_name')).toBe('x'.repeat(300));
    expect(options.method).toBe('POST');
  });

  /** The backend counts characters; a name of 300 emoji is 600 UTF-16 units and must arrive whole. */
  it('measures a staging board name in characters, never splitting an emoji', async () => {
    mocks.apiFetchJson.mockResolvedValue({ board_id: 'staging' });

    await createStagingBoard('😀'.repeat(300));
    await createStagingBoard(`${'x'.repeat(299)}😀😀`);

    const names = mocks.apiFetchJson.mock.calls.map(([url]) =>
      new URLSearchParams((url as string).split('?')[1]).get('board_name')
    );

    expect(names).toEqual(['😀'.repeat(300), `${'x'.repeat(299)}😀`]);
  });

  it('moves a staging board into a project, archiving it only when the source had', async () => {
    mocks.apiFetchJson.mockResolvedValue({});

    await placeBoardInProject('staged', 'project-1', false);
    await placeBoardInProject('staged', 'project-1', true);

    expect(mocks.apiFetchJson.mock.calls.map(([url, options]) => [url, (options as { body: string }).body])).toEqual([
      ['/api/v1/boards/staged', '{"project_id":"project-1"}'],
      ['/api/v1/boards/staged', '{"project_id":"project-1","archived":true}'],
    ]);
    expect((mocks.apiFetchJson.mock.calls[0]![1] as { method: string }).method).toBe('PATCH');
  });

  /** Untracked media that landed on the board while the import ran must survive as Uncategorized. */
  it('deletes a staging board without taking its media with it', async () => {
    mocks.apiFetchJson.mockResolvedValue({});

    await deleteStagingBoard('staging');

    expect(mocks.apiFetchJson).toHaveBeenCalledWith('/api/v1/boards/staging?include_images=false', {
      method: 'DELETE',
      signal: undefined,
    });
  });
});

describe('export asset response limits', () => {
  it('rejects an oversized Content-Length before materializing the body', async () => {
    const response = new Response(null, {
      headers: { 'content-length': String(INVK_MAX_ARCHIVE_BYTES + 1) },
      status: 200,
    });
    const arrayBuffer = vi.spyOn(response, 'arrayBuffer');

    mocks.apiFetchRaw.mockResolvedValue(response);

    await expect(fetchImageBytes('too-large.png')).rejects.toMatchObject({ reason: 'too-large' });
    expect(arrayBuffer).not.toHaveBeenCalled();
  });

  it('rejects and cancels a stream that crosses the per-response ceiling', async () => {
    const cancel = vi.fn();
    const atLimit = { byteLength: INVK_MAX_ARCHIVE_BYTES } as Uint8Array;
    const oneByte = { byteLength: 1 } as Uint8Array;
    let chunk = 0;
    const response = new Response(
      new ReadableStream<Uint8Array>({
        cancel,
        pull(controller) {
          controller.enqueue(chunk === 0 ? atLimit : oneByte);
          chunk += 1;
        },
      }),
      { status: 200 }
    );
    const arrayBuffer = vi.spyOn(response, 'arrayBuffer');

    mocks.apiFetchRaw.mockResolvedValue(response);

    await expect(fetchVideoBytes('too-large.mp4')).rejects.toMatchObject({ reason: 'too-large' });
    expect(cancel).toHaveBeenCalledTimes(1);
    expect(arrayBuffer).not.toHaveBeenCalled();
  });

  it('streams thumbnail chunks into the returned bytes', async () => {
    const response = new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(new Uint8Array([1, 2]));
          controller.enqueue(new Uint8Array([3, 4]));
          controller.close();
        },
      }),
      { headers: { 'content-type': 'image/png' }, status: 200 }
    );
    const arrayBuffer = vi.spyOn(response, 'arrayBuffer');

    mocks.apiFetchRaw.mockResolvedValue(response);

    await expect(fetchImageThumbnail('cover.png')).resolves.toEqual({
      bytes: new Uint8Array([1, 2, 3, 4]),
      contentType: 'image/png',
    });
    expect(arrayBuffer).not.toHaveBeenCalled();
  });

  it('accepts the cumulative boundary and refuses the next declared byte before reading it', async () => {
    const readResponse = createAssetResponseReader();
    const atLimit = { byteLength: INVK_MAX_ARCHIVE_BYTES } as Uint8Array;
    const firstResponse = new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          controller.enqueue(atLimit);
          controller.close();
        },
      })
    );

    await expect(readResponse(firstResponse)).resolves.toBe(atLimit);

    const cancel = vi.fn(() => Promise.resolve());
    const getReader = vi.fn(() => ({
      cancel,
      read: vi
        .fn()
        .mockResolvedValueOnce({ done: false, value: new Uint8Array([1]) })
        .mockResolvedValueOnce({ done: true, value: undefined }),
      releaseLock: vi.fn(),
    }));
    const nextResponse = {
      body: { cancel, getReader },
      headers: new Headers({ 'content-length': '1' }),
    } as unknown as Response;

    await expect(readResponse(nextResponse)).rejects.toMatchObject({ reason: 'too-large' });
    expect(cancel).toHaveBeenCalledTimes(1);
    expect(getReader).not.toHaveBeenCalled();
  });

  it('cancels a pending reader as soon as its signal is aborted', async () => {
    let settleRead: (result: ReadableStreamReadResult<Uint8Array>) => void = () => undefined;
    const pendingRead = new Promise<ReadableStreamReadResult<Uint8Array>>((resolve) => {
      settleRead = resolve;
    });
    const cancel = vi.fn(() => {
      settleRead({ done: true, value: undefined });

      return Promise.resolve();
    });
    const reader = {
      cancel,
      read: vi.fn(() => pendingRead),
      releaseLock: vi.fn(),
    };
    const response = {
      body: { cancel: vi.fn(() => Promise.resolve()), getReader: vi.fn(() => reader) },
      headers: new Headers(),
    } as unknown as Response;
    const controller = new AbortController();
    const read = createAssetResponseReader()(response, controller.signal);

    controller.abort(new DOMException('The operation was aborted.', 'AbortError'));
    await Promise.resolve();

    const cancellationCallsWhileReadWasPending = cancel.mock.calls.length;

    if (cancellationCallsWhileReadWasPending === 0) {
      settleRead({ done: true, value: undefined });
    }

    await expect(read).rejects.toBe(controller.signal.reason);
    expect(cancellationCallsWhileReadWasPending).toBe(1);
    expect(cancel).toHaveBeenCalledTimes(1);
    expect(reader.releaseLock).toHaveBeenCalledTimes(1);
  });
});
