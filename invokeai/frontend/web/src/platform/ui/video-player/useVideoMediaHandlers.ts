import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { useCallback, useRef, useState, type RefObject } from 'react';

import type { VideoFrameCopyResult } from './videoFrameCopyKeys';

import { copyVideoFrame, isVideoFrameCopyAvailable } from './videoFrameUtils';

interface UseVideoMediaHandlersOptions {
  isExtraCurrent?: () => boolean;
  onCopyAvailabilityChange?: (isAvailable: boolean) => void;
  refreshCookie: () => Promise<boolean>;
  videoRef: RefObject<HTMLVideoElement | null>;
}

/**
 * Shared frame-copy and one-shot protected-media recovery handlers for video surfaces.
 * Refreshes the protected-media cookie once per selection (until manual retry) before surfacing a failure overlay.
 */
export const useVideoMediaHandlers = ({
  isExtraCurrent,
  onCopyAvailabilityChange,
  refreshCookie,
  videoRef,
}: UseVideoMediaHandlersOptions) => {
  const [hasFailed, setHasFailed] = useState(false);
  const automaticRefreshUsedRef = useRef(false);
  const pendingRefreshRef = useRef<Promise<boolean> | null>(null);

  const publishCopyAvailability = useCallback(() => {
    onCopyAvailabilityChange?.(isVideoFrameCopyAvailable(videoRef.current));
  }, [onCopyAvailabilityChange, videoRef]);

  const copyCurrentFrame = useCallback((): Promise<VideoFrameCopyResult> => {
    const video = videoRef.current;
    const accountScope = captureAccountScope();
    return copyVideoFrame(
      video,
      () => videoRef.current === video && isAccountScopeCurrent(accountScope) && (!isExtraCurrent || isExtraCurrent())
    );
  }, [isExtraCurrent, videoRef]);

  const handleVideoError = useCallback(() => {
    publishCopyAvailability();
    const video = videoRef.current;

    if (!video || pendingRefreshRef.current !== null) {
      return;
    }

    if (automaticRefreshUsedRef.current) {
      setHasFailed(true);
      return;
    }

    automaticRefreshUsedRef.current = true;
    const accountScope = captureAccountScope();
    const refresh = refreshCookie();
    pendingRefreshRef.current = refresh;

    const finishRefresh = (refreshed: boolean): void => {
      if (pendingRefreshRef.current !== refresh) {
        return;
      }

      pendingRefreshRef.current = null;

      if (videoRef.current !== video || !isAccountScopeCurrent(accountScope) || (isExtraCurrent && !isExtraCurrent())) {
        return;
      }

      if (refreshed) {
        video.load();
      } else {
        setHasFailed(true);
      }
    };

    void refresh.then(finishRefresh, () => finishRefresh(false));
  }, [isExtraCurrent, publishCopyAvailability, refreshCookie, videoRef]);

  const handleRetry = useCallback(() => {
    const video = videoRef.current;

    if (video) {
      automaticRefreshUsedRef.current = false;
      pendingRefreshRef.current = null;
      setHasFailed(false);
      video.load();
    }

    publishCopyAvailability();
  }, [publishCopyAvailability, videoRef]);

  return { copyCurrentFrame, handleRetry, handleVideoError, hasFailed, publishCopyAvailability };
};
