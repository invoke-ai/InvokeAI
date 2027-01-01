import type { GalleryItemRef, GalleryVideoItem } from '@features/gallery/contracts';

import { Badge, Box } from '@chakra-ui/react';
import { useDraggable } from '@dnd-kit/core';
import { toGalleryItemRef } from '@features/gallery/contracts';
import { getGalleryItemDragData, getGalleryItemDragId } from '@features/gallery/utility';
import { refreshProtectedMediaCookie } from '@features/identity';
import { useWorkflowNotifications } from '@features/workflow/ui/WorkflowUiContext';
import { Tooltip } from '@platform/ui/Tooltip';
import { useVideoMediaHandlers } from '@platform/ui/video-player/useVideoMediaHandlers';
import { VideoFailureOverlay } from '@platform/ui/video-player/VideoFailureOverlay';
import { VIDEO_FRAME_COPY_FAILURE_KEYS } from '@platform/ui/video-player/videoFrameCopyKeys';
import {
  FIRST_FRAME_SEEK_SECONDS,
  isVideoFrameCopyAvailable,
  seekVideo,
} from '@platform/ui/video-player/videoFrameUtils';
import { VideoPlayer } from '@platform/ui/video-player/VideoPlayer';
import { GripHorizontalIcon } from 'lucide-react';
import {
  memo,
  useCallback,
  useId,
  useImperativeHandle,
  useMemo,
  useRef,
  useSyncExternalStore,
  type MouseEvent,
  type Ref,
} from 'react';
import { useTranslation } from 'react-i18next';

const subscribeFullscreenChange = (listener: () => void): (() => void) => {
  document.addEventListener('fullscreenchange', listener);

  return () => document.removeEventListener('fullscreenchange', listener);
};
const getFullscreenElement = (): Element | null => document.fullscreenElement;
const getNoFullscreenElement = (): Element | null => null;

const hasAncestorWithId = (element: Element | null, id: string): boolean => {
  for (let current = element; current !== null; current = current.parentElement) {
    if (current.id === id) {
      return true;
    }
  }
  return false;
};

export interface CurrentImageVideoController {
  copyCurrentFrame(): Promise<void>;
}

interface CurrentImageVideoSurfaceProps {
  controllerRef: Ref<CurrentImageVideoController>;
  item: GalleryVideoItem;
  nodeId: string;
  onCopyAvailabilityChange: (surfaceKey: string, isAvailable: boolean) => void;
  playerSize: 'compact' | 'full';
  surfaceKey: string;
}

const CurrentImageVideoSurfaceComponent = ({
  controllerRef,
  item,
  nodeId,
  onCopyAvailabilityChange,
  playerSize,
  surfaceKey,
}: CurrentImageVideoSurfaceProps) => {
  const { t } = useTranslation();
  const notifications = useWorkflowNotifications();
  const surfaceId = useId();
  const localVideoRef = useRef<HTMLVideoElement | null>(null);
  const fullscreenElement = useSyncExternalStore(
    subscribeFullscreenChange,
    getFullscreenElement,
    getNoFullscreenElement
  );
  const isFullscreen = hasAncestorWithId(fullscreenElement, surfaceId);
  const itemRef = useMemo(() => toGalleryItemRef(item), [item]);
  const reportCopyAvailability = useCallback(
    (isAvailable: boolean) => onCopyAvailabilityChange(surfaceKey, isAvailable),
    [onCopyAvailabilityChange, surfaceKey]
  );
  const {
    copyCurrentFrame: copyFrame,
    handleRetry,
    handleVideoError,
    hasFailed,
    publishCopyAvailability,
  } = useVideoMediaHandlers({
    onCopyAvailabilityChange: reportCopyAvailability,
    refreshCookie: refreshProtectedMediaCookie,
    videoRef: localVideoRef,
  });

  const setVideoElementRef = useCallback(
    (element: HTMLVideoElement | null) => {
      localVideoRef.current = element;
      if (element) {
        element.disablePictureInPicture = true;
      }
      reportCopyAvailability(isVideoFrameCopyAvailable(element));
    },
    [reportCopyAvailability]
  );

  const copyCurrentFrame = useCallback(async () => {
    const result = await copyFrame();

    if (result.ok) {
      notifications.success(t('common.videoPlayer.copyCurrentFrameSuccess'));
      return;
    }

    notifications.error(t(VIDEO_FRAME_COPY_FAILURE_KEYS[result.reason]));
  }, [copyFrame, notifications, t]);

  useImperativeHandle(controllerRef, () => ({ copyCurrentFrame }), [copyCurrentFrame]);

  const handleLoadedMetadata = useCallback(() => {
    publishCopyAvailability();
    const video = localVideoRef.current;
    if (video && video.paused && video.currentTime === 0) {
      seekVideo(video, FIRST_FRAME_SEEK_SECONDS);
    }
  }, [publishCopyAvailability]);

  const handleRetryClick = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      event.preventDefault();
      event.stopPropagation();
      handleRetry();
    },
    [handleRetry]
  );

  const failureOverlay = useMemo(
    () =>
      hasFailed ? (
        <VideoFailureOverlay
          height={item.height}
          poster={item.thumbnailUrl}
          size="compact"
          testId="current-image-video-failure"
          width={item.width}
          onRetry={handleRetryClick}
        />
      ) : null,
    [handleRetryClick, hasFailed, item.height, item.thumbnailUrl, item.width]
  );

  return (
    // Only block canvas wheel zoom while the player is fullscreen so the hidden canvas behind it stays still.
    <Box
      bg="black"
      className={isFullscreen ? 'nodrag nopan nowheel' : 'nodrag nopan'}
      h="full"
      id={surfaceId}
      position="relative"
      w="full"
    >
      <VideoPlayer
        ref={setVideoElementRef}
        aria-label={item.name}
        defaultLoop
        fps={item.fps}
        overlay={failureOverlay}
        poster={item.thumbnailUrl}
        size={playerSize}
        src={item.fullUrl}
        onCanPlay={publishCopyAvailability}
        onEmptied={publishCopyAvailability}
        onError={handleVideoError}
        onLoadedData={publishCopyAvailability}
        onLoadedMetadata={handleLoadedMetadata}
        onPlaying={publishCopyAvailability}
        onResize={publishCopyAvailability}
        onSeeked={publishCopyAvailability}
        onWaiting={publishCopyAvailability}
      />
      <CurrentMediaDragGrip itemRef={itemRef} nodeId={nodeId} />
    </Box>
  );
};

const CurrentMediaDragGrip = ({ itemRef, nodeId }: { itemRef: GalleryItemRef; nodeId: string }) => {
  const { t } = useTranslation();
  const dragData = useMemo(() => getGalleryItemDragData([itemRef]), [itemRef]);
  const { isDragging, listeners, setNodeRef } = useDraggable({
    data: dragData,
    id: getGalleryItemDragId(itemRef, 'workflow-current-image', nodeId),
  });
  const label = t('widgets.preview.dragVideo');

  return (
    <Tooltip content={label}>
      <Badge
        ref={setNodeRef}
        {...listeners}
        className="nodrag nopan"
        cursor={isDragging ? 'grabbing' : 'grab'}
        data-testid="current-image-media-drag-grip"
        insetInlineStart="50%"
        opacity={isDragging ? 0.55 : 0.82}
        position="absolute"
        top="2"
        touchAction="none"
        transform="translateX(-50%)"
        variant="solid"
        zIndex="2"
      >
        <GripHorizontalIcon aria-hidden="true" size={12} />
      </Badge>
    </Tooltip>
  );
};

export default memo(CurrentImageVideoSurfaceComponent);
