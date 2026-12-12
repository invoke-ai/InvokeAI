import { accountLifecycle } from '@platform/state/accountLifecycle';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  confirmGalleryImageStillMissing,
  getGalleryImageNameFromUrl,
  getGalleryImageRecoveryRevision,
  isGalleryImageMissing,
  reportGalleryImageFailure,
  subscribeGalleryImageMissing,
  subscribeGalleryImageRecovery,
} from './imageRecovery';
import { getGalleryImageFullUrl, getGalleryImageThumbnailUrl } from './imageUrls';

const SECOND = 1_000;

class FakeDocument extends EventTarget {
  visibilityState: DocumentVisibilityState = 'visible';

  show(): void {
    this.visibilityState = 'visible';
    this.dispatchEvent(new Event('visibilitychange'));
  }
}

let fakeDocument: FakeDocument;
/** What the server answers every image read with right now. */
let serverStatus: number;
const fetchMock = vi.fn<(url: string, init?: RequestInit) => Promise<Response>>();
const requestedUrls = () => fetchMock.mock.calls.map(([url]) => url);

const answer = (status: number, contentType = 'image/webp') =>
  new Response(status === 200 ? 'image' : null, { headers: { 'content-type': contentType }, status });
const imageName = (index: number) => `image-${String(index)}.png`;
const thumbnail = (index: number) => `/api/v1/images/i/${imageName(index)}/thumbnail`;
const full = (index: number) => getGalleryImageFullUrl(imageName(index));

describe('Gallery image recovery probe', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    fakeDocument = new FakeDocument();
    serverStatus = 409;
    fetchMock.mockReset().mockImplementation(() => Promise.resolve(answer(serverStatus)));
    vi.stubGlobal('document', fakeDocument);
    vi.stubGlobal('fetch', fetchMock);
    // A fresh account lifetime per test: it also drops whatever probe the previous test left.
    accountLifecycle.activate('image-recovery-user');
  });

  afterEach(() => {
    accountLifecycle.invalidate();
    vi.unstubAllGlobals();
    vi.useRealTimers();
  });

  it('asks about one failed image per interval for as long as a move runs, then reloads every failed image once', async () => {
    const revision = getGalleryImageRecoveryRevision();
    const listener = vi.fn();
    const unsubscribe = subscribeGalleryImageRecovery(listener);

    // A screen of tiles fails at once, some of them twice.
    for (let index = 0; index < 40; index += 1) {
      reportGalleryImageFailure(thumbnail(index), 0);
    }
    reportGalleryImageFailure(thumbnail(3), 0);

    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(requestedUrls()).toEqual([thumbnail(0)]);

    // 409: asked again 15 s later, then every 30 s, for as long as the move runs.
    await vi.advanceTimersByTimeAsync(15 * SECOND - 1);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    for (let probe = 3; probe <= 22; probe += 1) {
      await vi.advanceTimersByTimeAsync(30 * SECOND - 1);
      expect(fetchMock).toHaveBeenCalledTimes(probe - 1);
      await vi.advanceTimersByTimeAsync(1);
      expect(fetchMock).toHaveBeenCalledTimes(probe);
    }
    expect(new Set(requestedUrls())).toEqual(new Set([thumbnail(0)]));
    expect(getGalleryImageRecoveryRevision()).toBe(revision);
    // The probe reads the status itself, uncached, under the account's lifetime.
    expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({ cache: 'no-store' });

    // The move ends: the next probe sees the image served and every failed image reloads, once.
    serverStatus = 200;
    await vi.advanceTimersByTimeAsync(30 * SECOND);
    expect(fetchMock).toHaveBeenCalledTimes(23);
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 1);
    expect(listener).toHaveBeenCalledOnce();

    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);
    expect(fetchMock).toHaveBeenCalledTimes(23);
    expect(vi.getTimerCount()).toBe(0);
    unsubscribe();
  });

  it('stops probing an image the server says is missing', async () => {
    const revision = getGalleryImageRecoveryRevision();
    serverStatus = 404;
    reportGalleryImageFailure(thumbnail(1), 0);

    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(requestedUrls()).toEqual([thumbnail(1)]);

    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
    expect(getGalleryImageRecoveryRevision()).toBe(revision);
  });

  it('drops a missing image and goes on to the next failed one', async () => {
    fetchMock.mockImplementation((url) => Promise.resolve(answer(url === thumbnail(1) ? 404 : 409)));
    reportGalleryImageFailure(thumbnail(1), 0);
    reportGalleryImageFailure(thumbnail(2), 0);

    // Once the server has answered, the next failed image is asked about at once, not another interval later.
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(requestedUrls()).toEqual([thumbnail(1)]);
    await vi.advanceTimersByTimeAsync(1);
    expect(requestedUrls()).toEqual([thumbnail(1), thumbnail(2)]);

    await vi.advanceTimersByTimeAsync(15 * SECOND);
    expect(requestedUrls()).toEqual([thumbnail(1), thumbnail(2), thumbnail(2)]);
  });

  it('marks an image the server answers 410 for as missing, once, and never asks about it again', async () => {
    const revision = getGalleryImageRecoveryRevision();
    const listener = vi.fn();
    const unsubscribe = subscribeGalleryImageMissing(listener);
    serverStatus = 410;
    reportGalleryImageFailure(thumbnail(1), 0);
    expect(isGalleryImageMissing(imageName(1))).toBe(false);

    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(isGalleryImageMissing(imageName(1))).toBe(true);
    expect(isGalleryImageMissing(imageName(2))).toBe(false);
    expect(listener).toHaveBeenCalledOnce();

    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
    expect(getGalleryImageRecoveryRevision()).toBe(revision);
    unsubscribe();
  });

  it('classifies a screen of missing images in parallel within a bound, not one interval each', async () => {
    let inFlight = 0;
    let mostInFlight = 0;
    fetchMock.mockImplementation(
      () =>
        new Promise((resolve) => {
          inFlight += 1;
          mostInFlight = Math.max(mostInFlight, inFlight);
          setTimeout(() => {
            inFlight -= 1;
            resolve(answer(410));
          }, 50);
        })
    );
    for (let index = 0; index < 60; index += 1) {
      reportGalleryImageFailure(thumbnail(index), 0);
    }

    await vi.advanceTimersByTimeAsync(2 * SECOND + 2 * SECOND);

    for (let index = 0; index < 60; index += 1) {
      expect(isGalleryImageMissing(imageName(index))).toBe(true);
    }
    expect(mostInFlight).toBeGreaterThan(1);
    expect(mostInFlight).toBeLessThanOrEqual(4);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('keeps asking about one image at a time while a move answers 409, even beside missing images', async () => {
    fetchMock.mockImplementation((url) => Promise.resolve(answer(url === thumbnail(1) ? 410 : 409)));
    for (let index = 1; index <= 6; index += 1) {
      reportGalleryImageFailure(thumbnail(index), 0);
    }

    await vi.advanceTimersByTimeAsync(2 * SECOND);
    await vi.advanceTimersByTimeAsync(1);
    // The first answer was definitive, so the rest go out together; they are all refused, and then it waits.
    expect(requestedUrls()).toEqual([thumbnail(1), thumbnail(2), thumbnail(3), thumbnail(4), thumbnail(5)]);

    await vi.advanceTimersByTimeAsync(15 * SECOND);
    expect(requestedUrls().slice(5)).toEqual([thumbnail(2)]);
  });

  it('goes back to one request at a time once the failed images are drained', async () => {
    serverStatus = 410;
    for (let index = 1; index <= 3; index += 1) {
      reportGalleryImageFailure(thumbnail(index), 0);
    }
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    await vi.advanceTimersByTimeAsync(1);
    expect(fetchMock).toHaveBeenCalledTimes(3);

    // A move starts; failures reported now are asked about one at a time.
    serverStatus = 409;
    for (let index = 4; index <= 6; index += 1) {
      reportGalleryImageFailure(thumbnail(index), 0);
    }
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(fetchMock).toHaveBeenCalledTimes(4);
  });

  it('reads the image name from the gallery URLs it is handed, whatever query they carry', () => {
    for (const name of ['a.png', 'with space & more.png', 'ü-ö.png']) {
      expect(getGalleryImageNameFromUrl(getGalleryImageThumbnailUrl(name))).toBe(name);
      expect(getGalleryImageNameFromUrl(`${getGalleryImageFullUrl(name)}?gallery_image_recovery=3`)).toBe(name);
    }
    expect(getGalleryImageNameFromUrl('/api/v1/videos/i/clip.mp4/thumbnail')).toBeNull();
    expect(getGalleryImageNameFromUrl('/api/v1/images/i/a.png/urls')).toBeNull();
  });

  it('marks the image, not the URL: a missing thumbnail makes the full image missing too', async () => {
    serverStatus = 410;
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);

    expect(isGalleryImageMissing(imageName(1))).toBe(true);
    expect(requestedUrls()).toEqual([thumbnail(1)]);
  });

  describe('before a deletion', () => {
    const markMissing = async (index: number) => {
      serverStatus = 410;
      reportGalleryImageFailure(thumbnail(index), 0);
      await vi.advanceTimersByTimeAsync(2 * SECOND);
      fetchMock.mockClear();
    };

    it('asks the server for the original again, uncached, and proceeds only while it answers 410', async () => {
      await markMissing(1);

      await expect(confirmGalleryImageStillMissing(imageName(1))).resolves.toBe('missing');

      expect(requestedUrls()).toEqual([full(1)]);
      expect(fetchMock.mock.calls[0]?.[1]).toMatchObject({ cache: 'no-store', method: 'HEAD' });
      expect(isGalleryImageMissing(imageName(1))).toBe(true);
    });

    it.each([
      ['the file is back', 200, 'available'],
      ['the image is unknown', 404, 'unknown'],
    ])('clears the mark and refuses when %s (%i)', async (_case, status, expected) => {
      await markMissing(1);
      const listener = vi.fn();
      const unsubscribe = subscribeGalleryImageMissing(listener, imageName(1));
      serverStatus = status;

      await expect(confirmGalleryImageStillMissing(imageName(1))).resolves.toBe(expected);

      expect(isGalleryImageMissing(imageName(1))).toBe(false);
      expect(listener).toHaveBeenCalledOnce();
      unsubscribe();
    });

    it.each([409, 503])('refuses but keeps the mark when the server answers %i', async (status) => {
      await markMissing(1);
      serverStatus = status;

      await expect(confirmGalleryImageStillMissing(imageName(1))).resolves.toBe('unknown');

      expect(isGalleryImageMissing(imageName(1))).toBe(true);
    });

    it('refuses but keeps the mark when the server cannot be reached', async () => {
      await markMissing(1);
      fetchMock.mockRejectedValue(new TypeError('Failed to fetch'));

      await expect(confirmGalleryImageStillMissing(imageName(1))).resolves.toBe('unknown');

      expect(isGalleryImageMissing(imageName(1))).toBe(true);
    });

    it('gives up after the timeout it is given, answering unknown and keeping the mark', async () => {
      await markMissing(1);
      fetchMock.mockImplementation(
        (_url, init) =>
          new Promise<Response>((_resolve, reject) => {
            init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
          })
      );
      const pending = confirmGalleryImageStillMissing(imageName(1), 3 * SECOND);

      await vi.advanceTimersByTimeAsync(3 * SECOND - 1);
      expect(vi.getTimerCount()).toBe(1);
      await vi.advanceTimersByTimeAsync(1);

      await expect(pending).resolves.toBe('unknown');
      expect(isGalleryImageMissing(imageName(1))).toBe(true);
      expect(vi.getTimerCount()).toBe(0);
    });

    it('refuses once the account has changed', async () => {
      await markMissing(1);
      const pending = confirmGalleryImageStillMissing(imageName(1));
      accountLifecycle.activate('image-recovery-other-user');

      await expect(pending).resolves.toBe('unknown');
    });
  });

  describe('when the tab is shown again', () => {
    const markMissingNames = async (indexes: number[]) => {
      serverStatus = 410;
      for (const index of indexes) {
        reportGalleryImageFailure(thumbnail(index), 0);
      }
      await vi.advanceTimersByTimeAsync(2 * SECOND + 10);
      expect(indexes.every((index) => isGalleryImageMissing(imageName(index)))).toBe(true);
    };
    /** What a mounted tile does: reads the name for as long as it shows it. */
    const read = (indexes: number[]) =>
      indexes.map((index) => subscribeGalleryImageMissing(() => undefined, imageName(index)));

    it('asks about every marked image that is read and forgets the ones whose file is back', async () => {
      await markMissingNames([1, 2, 3]);
      const unsubscribe = read([1, 2, 3]);
      fetchMock.mockReset().mockImplementation((url) => Promise.resolve(answer(url === full(2) ? 200 : 410)));

      fakeDocument.show();
      await vi.advanceTimersByTimeAsync(0);

      expect([...requestedUrls()].sort()).toEqual([full(1), full(2), full(3)]);
      expect([1, 2, 3].map((index) => isGalleryImageMissing(imageName(index)))).toEqual([true, false, true]);
      unsubscribe.forEach((release) => release());
    });

    it('asks at most four at a time', async () => {
      const indexes = [0, 1, 2, 3, 4, 5, 6, 7, 8];
      await markMissingNames(indexes);
      const unsubscribe = read(indexes);
      let inFlight = 0;
      let peak = 0;
      fetchMock.mockReset().mockImplementation(async () => {
        inFlight += 1;
        peak = Math.max(peak, inFlight);
        await Promise.resolve();
        inFlight -= 1;
        return answer(410);
      });

      fakeDocument.show();
      await vi.advanceTimersByTimeAsync(0);

      expect(fetchMock).toHaveBeenCalledTimes(9);
      expect(peak).toBe(4);
      unsubscribe.forEach((release) => release());
    });

    it('asks only about the images something still shows, however often the tab is shown, and drops the rest', async () => {
      await markMissingNames([0, 1, 2, 3, 4, 5]);
      const unsubscribe = read([1, 4]);
      fetchMock.mockReset().mockImplementation(() => Promise.resolve(answer(410)));

      for (let shown = 0; shown < 3; shown += 1) {
        fakeDocument.show();
        await vi.advanceTimersByTimeAsync(0);
      }

      expect(fetchMock).toHaveBeenCalledTimes(2 * 3);
      expect(new Set(requestedUrls())).toEqual(new Set([full(1), full(4)]));
      expect([0, 1, 2, 3, 4, 5].map((index) => isGalleryImageMissing(imageName(index)))).toEqual([
        false,
        true,
        false,
        false,
        true,
        false,
      ]);
      unsubscribe.forEach((release) => release());
    });

    it.each([409, 503])('keeps the marks and ends the round when the server answers %i', async (status) => {
      const indexes = [0, 1, 2, 3, 4, 5, 6, 7];
      await markMissingNames(indexes);
      const unsubscribe = read(indexes);
      fetchMock.mockReset().mockImplementation(() => Promise.resolve(answer(status)));

      fakeDocument.show();
      await vi.advanceTimersByTimeAsync(0);

      // One batch of four was asked; nothing after it.
      expect(fetchMock).toHaveBeenCalledTimes(4);
      expect(indexes.every((index) => isGalleryImageMissing(imageName(index)))).toBe(true);
      unsubscribe.forEach((release) => release());
    });

    it('keeps the marks when the server cannot be reached', async () => {
      await markMissingNames([1]);
      const unsubscribe = read([1]);
      fetchMock.mockReset().mockRejectedValue(new TypeError('Failed to fetch'));

      fakeDocument.show();
      await vi.advanceTimersByTimeAsync(0);

      expect(isGalleryImageMissing(imageName(1))).toBe(true);
      unsubscribe.forEach((release) => release());
    });

    it('leaves the next account alone when an answer arrives after the account changed', async () => {
      await markMissingNames([1]);
      const unsubscribe = read([1]);
      let resolveAnswer: (response: Response) => void = () => undefined;
      fetchMock.mockReset().mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveAnswer = resolve;
          })
      );

      fakeDocument.show();
      await vi.advanceTimersByTimeAsync(0);
      accountLifecycle.activate('image-recovery-other-user');
      fetchMock.mockReset().mockImplementation(() => Promise.resolve(answer(410)));
      reportGalleryImageFailure(thumbnail(1), 0);
      await vi.advanceTimersByTimeAsync(2 * SECOND + 10);
      expect(isGalleryImageMissing(imageName(1))).toBe(true);

      resolveAnswer(answer(200));
      await vi.advanceTimersByTimeAsync(0);

      expect(isGalleryImageMissing(imageName(1))).toBe(true);
      unsubscribe.forEach((release) => release());
    });
  });

  it('forgets the missing images of an account when it ends', async () => {
    serverStatus = 410;
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(isGalleryImageMissing(imageName(1))).toBe(true);

    accountLifecycle.activate('image-recovery-other-user');

    expect(isGalleryImageMissing(imageName(1))).toBe(false);
  });

  it('does not take a page served in place of the image for the image', async () => {
    const revision = getGalleryImageRecoveryRevision();
    fetchMock.mockImplementation(() => Promise.resolve(answer(200, 'text/html')));
    reportGalleryImageFailure(thumbnail(1), 0);

    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(getGalleryImageRecoveryRevision()).toBe(revision);
  });

  it('does not reload again an image that still fails while the server serves it', async () => {
    const revision = getGalleryImageRecoveryRevision();
    serverStatus = 200;
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 1);

    // The reloaded image fails again (a broken file, say) although the server answers 200 for it.
    reportGalleryImageFailure(thumbnail(1), revision + 1);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 1);

    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('recovers a reloaded image again when a later move refuses it', async () => {
    const revision = getGalleryImageRecoveryRevision();
    serverStatus = 200;
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 1);

    // A second move refuses the reloaded image; it recovers when that move ends too.
    serverStatus = 409;
    reportGalleryImageFailure(thumbnail(1), revision + 1);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    serverStatus = 200;
    await vi.advanceTimersByTimeAsync(15 * SECOND);
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 2);
  });

  it('keeps waiting through a server restart mid-move, then reloads every failed image once', async () => {
    const revision = getGalleryImageRecoveryRevision();
    const listener = vi.fn();
    const unsubscribe = subscribeGalleryImageRecovery(listener);
    // The server goes down mid-move (connections refused), comes back unavailable, resumes the move, then serves.
    const answers: (() => Promise<Response>)[] = [
      () => Promise.reject(new TypeError('Failed to fetch')),
      () => Promise.reject(new TypeError('Failed to fetch')),
      () => Promise.reject(new TypeError('Failed to fetch')),
      () => Promise.resolve(answer(503)),
      () => Promise.resolve(answer(502)),
      () => Promise.resolve(answer(409)),
      () => Promise.resolve(answer(200)),
    ];
    fetchMock.mockImplementation(() => answers[fetchMock.mock.calls.length - 1]!());
    for (let index = 0; index < 3; index += 1) {
      reportGalleryImageFailure(thumbnail(index), 0);
    }

    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);

    expect(fetchMock).toHaveBeenCalledTimes(answers.length);
    // No answer drained the failed images: the one that kept being asked about recovered them all.
    expect(new Set(requestedUrls())).toEqual(new Set([thumbnail(0)]));
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 1);
    expect(listener).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
    unsubscribe();
  });

  it('recovers an image that fails on its plain URL during a later short move', async () => {
    const revision = getGalleryImageRecoveryRevision();
    serverStatus = 200;
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 1);

    // A short move runs; a tile mounted during it fails on the plain URL, and the move is over by the first probe.
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 2);
  });

  it('does not ask again after the account change aborts its request', async () => {
    fetchMock.mockImplementation(
      (_url, init) =>
        new Promise((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        })
    );
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(fetchMock).toHaveBeenCalledOnce();

    accountLifecycle.activate('image-recovery-other-user');
    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);

    expect(fetchMock).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
  });

  it('pauses while the tab is hidden and asks as soon as it is shown', async () => {
    fakeDocument.visibilityState = 'hidden';
    reportGalleryImageFailure(thumbnail(1), 0);

    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);
    expect(fetchMock).not.toHaveBeenCalled();
    expect(vi.getTimerCount()).toBe(0);

    fakeDocument.show();
    await vi.advanceTimersByTimeAsync(0);
    expect(requestedUrls()).toEqual([thumbnail(1)]);
  });

  it('stops for good when the account changes, and forgets the old account’s images', async () => {
    const revision = getGalleryImageRecoveryRevision();
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(fetchMock).toHaveBeenCalledOnce();
    const firstSignal = fetchMock.mock.calls[0]?.[1]?.signal;

    accountLifecycle.activate('image-recovery-other-user');
    expect(firstSignal?.aborted).toBe(true);
    serverStatus = 200;
    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);
    expect(fetchMock).toHaveBeenCalledOnce();
    expect(vi.getTimerCount()).toBe(0);
    expect(getGalleryImageRecoveryRevision()).toBe(revision);

    // A failure in the new account starts its own probe, which never asks about the old account's image.
    reportGalleryImageFailure(thumbnail(2), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);
    expect(requestedUrls()).toEqual([thumbnail(1), thumbnail(2)]);
    expect(getGalleryImageRecoveryRevision()).toBe(revision + 1);
  });

  it('stops a probe whose request is out when the account changes', async () => {
    const revision = getGalleryImageRecoveryRevision();
    let resolveAnswer!: (response: Response) => void;
    fetchMock.mockImplementationOnce(
      () =>
        new Promise((resolve) => {
          resolveAnswer = resolve;
        })
    );
    reportGalleryImageFailure(thumbnail(1), 0);
    await vi.advanceTimersByTimeAsync(2 * SECOND);

    accountLifecycle.activate('image-recovery-other-user');
    resolveAnswer(answer(200));
    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);

    expect(fetchMock).toHaveBeenCalledOnce();
    expect(getGalleryImageRecoveryRevision()).toBe(revision);
  });

  it('ignores failures reported for an account lifetime that has ended', async () => {
    const staleOwner = accountLifecycle.capture();
    accountLifecycle.activate('image-recovery-other-user');

    reportGalleryImageFailure(thumbnail(1), 0, staleOwner);
    await vi.advanceTimersByTimeAsync(10 * 60 * SECOND);

    expect(fetchMock).not.toHaveBeenCalled();
  });
});
