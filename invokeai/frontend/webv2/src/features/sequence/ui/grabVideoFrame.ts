const WAIT_MS = 10_000;

const settle = (video: HTMLVideoElement, event: 'loadeddata' | 'seeked') =>
  new Promise<boolean>((resolve) => {
    const finish = (ok: boolean) => {
      clearTimeout(timer);
      video.removeEventListener(event, succeed);
      video.removeEventListener('error', fail);
      resolve(ok);
    };
    const succeed = () => finish(true);
    const fail = () => finish(false);
    const timer = setTimeout(fail, WAIT_MS);
    video.addEventListener(event, succeed);
    video.addEventListener('error', fail);
  });

/** The frame at `seconds` of a loaded video as a PNG, or null when it will not seek or decode. */
const grabAt = async (video: HTMLVideoElement, seconds: number): Promise<Blob | null> => {
  try {
    video.currentTime = seconds;
    if (!(await settle(video, 'seeked')) || !video.videoWidth || !video.videoHeight) {
      return null;
    }
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d')?.drawImage(video, 0, 0);
    return await new Promise<Blob | null>((resolve) => {
      canvas.toBlob(resolve, 'image/png');
    });
  } catch {
    // A cross-origin video taints the canvas.
    return null;
  }
};

/** Full-size frames of a video as PNGs, read in turn from one element so it loads once; null for each that fails. */
export const grabVideoFrames = async (url: string, seconds: readonly number[]): Promise<(Blob | null)[]> => {
  const video = document.createElement('video');
  video.muted = true;
  video.preload = 'auto';
  try {
    video.src = url;
    if (!(await settle(video, 'loadeddata'))) {
      return seconds.map(() => null);
    }
    const frames: (Blob | null)[] = [];
    for (const at of seconds) {
      frames.push(await grabAt(video, at));
    }
    return frames;
  } finally {
    video.removeAttribute('src');
    video.load();
  }
};
