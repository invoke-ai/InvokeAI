type VideoFrameCopyFailureReason =
  | 'clipboard-failed'
  | 'draw-failed'
  | 'encode-failed'
  | 'not-ready'
  | 'stale'
  | 'unsupported';

export type VideoFrameCopyResult = { ok: true } | { ok: false; reason: VideoFrameCopyFailureReason };

export const VIDEO_FRAME_COPY_FAILURE_KEYS: Record<VideoFrameCopyFailureReason, string> = {
  'clipboard-failed': 'common.videoPlayer.copyCurrentFrameWriteFailed',
  'draw-failed': 'common.videoPlayer.copyCurrentFrameDrawFailed',
  'encode-failed': 'common.videoPlayer.copyCurrentFrameEncodeFailed',
  'not-ready': 'common.videoPlayer.copyCurrentFrameNotReady',
  stale: 'common.videoPlayer.copyCurrentFrameStale',
  unsupported: 'common.videoPlayer.copyCurrentFrameUnsupported',
};
