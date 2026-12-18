import { createFrameUrlCache } from '@features/sequence/core/clipFrames';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';

const POOL_SIZE = 2;
const CACHE_LIMIT = 300;
/** Twice the tile height, for high-density screens. */
const PICTURE_HEIGHT = 96;
const WAIT_MS = 10_000;
const TIMED_OUT = Symbol('timed out');

interface Job {
  at: number;
  frame: number;
  key: string;
  videoName: string;
  waiters: number;
}

interface Slot {
  busy: boolean;
  video: HTMLVideoElement;
  videoName: string | null;
}

const frameKey = (videoName: string, at: number) => `${at}:${videoName}`;

/**
 * Pictures of video frames, grabbed one at a time per hidden video through a small pool and kept in a bounded cache.
 * A request nobody waits for any more leaves the queue; a video that will not load is not tried again.
 */
export const createClipFrameGrabber = (resolveUrl: (videoName: string) => Promise<string | null>) => {
  // Pictures mounted tiles show, by key and count: evicting one would blank it until the tile remounts.
  const shown = new Map<string, number>();
  const cache = createFrameUrlCache(CACHE_LIMIT, (key) => shown.has(key));
  const listeners = new Set<() => void>();
  const queue: Job[] = [];
  const running = new Set<string>();
  const failed = new Set<string>();
  const sources = new Map<string, Promise<string | null | typeof TIMED_OUT>>();
  const waits = new Set<(ok: boolean) => void>();
  let slots: Slot[] = [];
  let generation = 0;

  const waitFor = (video: HTMLVideoElement, event: 'loadeddata' | 'seeked') =>
    new Promise<boolean>((resolve) => {
      const finish = (ok: boolean) => {
        clearTimeout(timer);
        waits.delete(finish);
        video.removeEventListener(event, succeed);
        video.removeEventListener('error', fail);
        resolve(ok);
      };
      const succeed = () => finish(true);
      const fail = () => finish(false);
      const timer = setTimeout(fail, WAIT_MS);
      waits.add(finish);
      video.addEventListener(event, succeed);
      video.addEventListener('error', fail);
    });

  const resolveSource = (videoName: string): Promise<string | null | typeof TIMED_OUT> =>
    new Promise((resolve) => {
      const timer = setTimeout(() => resolve(TIMED_OUT), WAIT_MS);
      resolveUrl(videoName)
        .catch(() => null)
        .then((url) => {
          clearTimeout(timer);
          resolve(url);
        });
    });

  const grab = async (slot: Slot, job: Job, started: number): Promise<string | null> => {
    if (failed.has(job.videoName)) {
      return null;
    }
    if (!sources.has(job.videoName)) {
      sources.set(job.videoName, resolveSource(job.videoName));
    }
    const src = await sources.get(job.videoName);
    if (started !== generation) {
      return null;
    }
    if (src === TIMED_OUT) {
      // A stalled lookup is asked again next time; only a video that does not exist or will not decode is given up.
      sources.delete(job.videoName);
      return null;
    }
    const { video } = slot;
    if (slot.videoName !== job.videoName) {
      slot.videoName = job.videoName;
      if (src) {
        video.src = src;
      }
      if (!src || !(await waitFor(video, 'loadeddata'))) {
        slot.videoName = null;
        if (started === generation && (!src || video.error)) {
          failed.add(job.videoName);
        }
        return null;
      }
    }
    // Mid-frame, so float rounding cannot land on the frame before.
    video.currentTime = (job.at + job.frame / 2) / TICKS_PER_SECOND;
    if (!(await waitFor(video, 'seeked')) || !video.videoWidth || !video.videoHeight) {
      return null;
    }
    const canvas = document.createElement('canvas');
    canvas.height = PICTURE_HEIGHT;
    canvas.width = Math.round((PICTURE_HEIGHT * video.videoWidth) / video.videoHeight);
    try {
      canvas.getContext('2d')?.drawImage(video, 0, 0, canvas.width, canvas.height);
      const blob = await new Promise<Blob | null>((resolve) => {
        canvas.toBlob(resolve, 'image/jpeg', 0.8);
      });
      return blob ? URL.createObjectURL(blob) : null;
    } catch {
      // A cross-origin video taints the canvas.
      return null;
    }
  };

  const run = async (slot: Slot, job: Job) => {
    const started = generation;
    slot.busy = true;
    running.add(job.key);
    const url = await grab(slot, job, started).catch(() => null);
    if (started !== generation) {
      if (url) {
        URL.revokeObjectURL(url);
      }
      return;
    }
    slot.busy = false;
    running.delete(job.key);
    if (url) {
      cache.set(job.key, url);
      listeners.forEach((listener) => listener());
    }
    pump();
  };

  const pump = () => {
    if (slots.length === 0) {
      slots = Array.from({ length: POOL_SIZE }, () => {
        const video = document.createElement('video');
        video.muted = true;
        video.preload = 'auto';
        return { busy: false, video, videoName: null };
      });
    }
    for (const slot of slots) {
      if (slot.busy || queue.length === 0) {
        continue;
      }
      // Prefer a frame of the video this element already holds: switching sources reloads the file.
      const index = Math.max(
        0,
        queue.findIndex((job) => job.videoName === slot.videoName)
      );
      void run(slot, queue.splice(index, 1)[0]!);
    }
  };

  return {
    peek: (videoName: string, at: number): string | null => cache.peek(frameKey(videoName, at)) ?? null,
    /** Keeps a frame's picture cached while a tile shows it, until the returned function is called. */
    hold: (videoName: string, at: number): (() => void) => {
      const key = frameKey(videoName, at);
      shown.set(key, (shown.get(key) ?? 0) + 1);
      return () => {
        const count = (shown.get(key) ?? 1) - 1;
        if (count > 0) {
          shown.set(key, count);
        } else {
          shown.delete(key);
        }
      };
    },
    /** Asks for a frame until the returned function is called; a cached or failed one asks for nothing. */
    request: (videoName: string, at: number, frame: number): (() => void) => {
      const key = frameKey(videoName, at);
      if (cache.get(key) !== undefined || failed.has(videoName) || running.has(key)) {
        return () => {};
      }
      let job = queue.find((queued) => queued.key === key);
      if (!job) {
        job = { at, frame, key, videoName, waiters: 0 };
        queue.push(job);
      }
      job.waiters += 1;
      const mine = job;
      pump();
      return () => {
        mine.waiters -= 1;
        const index = queue.indexOf(mine);
        if (mine.waiters === 0 && index >= 0) {
          queue.splice(index, 1);
        }
      };
    },
    subscribe: (listener: () => void) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    /** Stops all work, releases the videos and revokes every picture; later requests start afresh. */
    reset: () => {
      generation += 1;
      queue.length = 0;
      running.clear();
      waits.forEach((finish) => finish(false));
      slots.forEach(({ video }) => {
        video.removeAttribute('src');
        video.load();
      });
      slots = [];
      failed.clear();
      sources.clear();
      cache.clear();
      listeners.forEach((listener) => listener());
    },
  };
};

export type ClipFrameGrabber = ReturnType<typeof createClipFrameGrabber>;
