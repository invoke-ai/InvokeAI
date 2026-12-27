import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const clipboardMock = vi.hoisted(() => ({
  canCopyImage: vi.fn<() => boolean>(() => true),
  copyImage: vi.fn<(blob: Blob) => Promise<void>>(() => Promise.resolve()),
}));

vi.mock('@platform/browser/clipboard', () => ({
  canCopyImage: clipboardMock.canCopyImage,
  copyImage: clipboardMock.copyImage,
}));

import { copyVideoFrame } from './videoFrameUtils';

describe('copyVideoFrame error boundaries', () => {
  const readyVideo = () => ({ readyState: 2, videoHeight: 480, videoWidth: 640 }) as unknown as HTMLVideoElement;

  const stubCanvas = ({
    drawImage = vi.fn(),
    getContext,
    toBlob = (cb: BlobCallback) => cb(new Blob(['png'], { type: 'image/png' })),
  }: {
    drawImage?: ReturnType<typeof vi.fn>;
    getContext?: () => unknown;
    toBlob?: (cb: BlobCallback) => void;
  } = {}) => {
    const context = { drawImage };
    const canvas = { getContext: getContext ?? (() => context), height: 0, toBlob, width: 0 };
    vi.stubGlobal('HTMLMediaElement', { HAVE_CURRENT_DATA: 2 });
    vi.stubGlobal('document', { createElement: vi.fn(() => canvas) });
  };

  beforeEach(() => {
    clipboardMock.canCopyImage.mockReset().mockReturnValue(true);
    clipboardMock.copyImage.mockReset().mockResolvedValue(undefined);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('maps draw, tainted canvas, encode, and clipboard write failures to typed reasons', async () => {
    stubCanvas({ getContext: () => null });
    expect(await copyVideoFrame(readyVideo(), () => true)).toEqual({ ok: false, reason: 'draw-failed' });

    stubCanvas({
      drawImage: vi.fn(() => {
        throw new Error('decode failed');
      }),
    });
    expect(await copyVideoFrame(readyVideo(), () => true)).toEqual({ ok: false, reason: 'draw-failed' });

    stubCanvas({
      toBlob: () => {
        throw new DOMException('tainted', 'SecurityError');
      },
    });
    expect(await copyVideoFrame(readyVideo(), () => true)).toEqual({ ok: false, reason: 'draw-failed' });

    stubCanvas({ toBlob: (cb) => cb(null) });
    expect(await copyVideoFrame(readyVideo(), () => true)).toEqual({ ok: false, reason: 'encode-failed' });

    stubCanvas({
      toBlob: () => {
        throw new Error('encode crash');
      },
    });
    expect(await copyVideoFrame(readyVideo(), () => true)).toEqual({ ok: false, reason: 'encode-failed' });

    stubCanvas();
    clipboardMock.copyImage.mockRejectedValueOnce(new Error('denied'));
    expect(await copyVideoFrame(readyVideo(), () => true)).toEqual({ ok: false, reason: 'clipboard-failed' });
  });
});
