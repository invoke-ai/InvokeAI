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

/** One full-size frame of a video as a PNG, or null when it will not load or decode. */
export const grabVideoFrame = async (url: string, seconds: number): Promise<Blob | null> => {
  const video = document.createElement('video');
  video.muted = true;
  video.preload = 'auto';
  try {
    video.src = url;
    if (!(await settle(video, 'loadeddata'))) {
      return null;
    }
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
  } finally {
    video.removeAttribute('src');
    video.load();
  }
};
