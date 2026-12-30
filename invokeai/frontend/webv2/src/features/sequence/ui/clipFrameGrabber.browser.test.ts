import { afterEach, describe, expect, it, vi } from 'vitest';

import { createClipFrameGrabber } from './clipFrameGrabber';

const FIXTURE_VIDEO_URL = '/scripts/mock-assets/fixture-video.mp4';
const FRAME = 72_000; // 10 fps

afterEach(() => vi.restoreAllMocks());

describe('createClipFrameGrabber', () => {
  it('grabs a requested frame into a picture, and revokes every picture on reset', async () => {
    const revoke = vi.spyOn(URL, 'revokeObjectURL');
    const grabber = createClipFrameGrabber(() => Promise.resolve(FIXTURE_VIDEO_URL));
    const notified = vi.fn();
    grabber.subscribe(notified);

    grabber.request('fixture.mp4', 5 * FRAME, FRAME);

    await expect.poll(() => grabber.peek('fixture.mp4', 5 * FRAME), { timeout: 5000 }).toMatch(/^blob:/);
    const url = grabber.peek('fixture.mp4', 5 * FRAME)!;
    expect(notified).toHaveBeenCalled();
    expect(await fetch(url).then((response) => response.blob())).toMatchObject({ type: 'image/jpeg' });

    grabber.reset();
    expect(revoke).toHaveBeenCalledWith(url);
    expect(grabber.peek('fixture.mp4', 5 * FRAME)).toBeNull();
  });

  it('drops a request withdrawn before its turn, and draws nothing for a video that will not load', async () => {
    const grabber = createClipFrameGrabber((name) =>
      Promise.resolve(name === 'missing.mp4' ? '/missing.mp4' : FIXTURE_VIDEO_URL)
    );

    grabber.request('missing.mp4', 0, FRAME);
    grabber.request('fixture.mp4', 0, FRAME);
    // Both pool elements are busy, so this one waits in the queue until it is withdrawn.
    const withdraw = grabber.request('fixture.mp4', 3 * FRAME, FRAME);
    withdraw();

    await expect.poll(() => grabber.peek('fixture.mp4', 0), { timeout: 5000 }).toMatch(/^blob:/);
    await new Promise((resolve) => {
      setTimeout(resolve, 300);
    });
    expect(grabber.peek('fixture.mp4', 3 * FRAME)).toBeNull();
    expect(grabber.peek('missing.mp4', 0)).toBeNull();
    grabber.reset();
  });

  it('loads nothing for a request whose video was still being looked up at reset', async () => {
    const create = vi.spyOn(URL, 'createObjectURL');
    let settle: (url: string) => void = () => {};
    const grabber = createClipFrameGrabber(
      () =>
        new Promise((resolve) => {
          settle = resolve;
        })
    );

    grabber.request('fixture.mp4', 0, FRAME);
    grabber.reset();
    settle(FIXTURE_VIDEO_URL);
    await new Promise((resolve) => {
      setTimeout(resolve, 500);
    });

    expect(create).not.toHaveBeenCalled();
  });

  it('asks again for a video whose lookup timed out, instead of giving it up', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    try {
      const resolveUrl = vi.fn(() => new Promise<string | null>(() => {}));
      const grabber = createClipFrameGrabber(resolveUrl);

      grabber.request('stalled.mp4', 0, FRAME);
      await vi.advanceTimersByTimeAsync(10_000);
      grabber.request('stalled.mp4', 0, FRAME);
      await vi.advanceTimersByTimeAsync(0);

      expect(resolveUrl).toHaveBeenCalledTimes(2);
      grabber.reset();
    } finally {
      vi.useRealTimers();
    }
  });
});
