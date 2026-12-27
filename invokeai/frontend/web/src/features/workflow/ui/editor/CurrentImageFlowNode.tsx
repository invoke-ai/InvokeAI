import type { GalleryItem, GalleryItemRef, GeneratedImageContract } from '@features/gallery/contracts';
import type { QueueActiveSession } from '@features/queue/contracts';
import type { NodeProps } from '@xyflow/react';

import { Box, Flex, HStack, Icon, ProgressCircle, Spinner, Text, VisuallyHidden } from '@chakra-ui/react';
import { useDraggable } from '@dnd-kit/core';
import {
  getSelectedGalleryItemFromValues,
  isGalleryImageItem,
  legacyGeneratedImageToGalleryItem,
  toGalleryItemKey,
  toGalleryItemRef,
} from '@features/gallery/contracts';
import { useGalleryItemContextMenu } from '@features/gallery/react';
import { getGalleryItemDragData, getGalleryItemDragId } from '@features/gallery/utility';
import {
  getAutoSwitchFollowedLive,
  getDeterminateProgressPercent,
  getQueueActiveSessions,
  getQueueProgressSessions,
} from '@features/queue/contracts';
import {
  useActiveProgressTargets,
  useFollowedProgressTargets,
  useFramedProgressTargets,
  useQueueItemProgressImage,
  useQueueItemSlotProgress,
} from '@features/queue/react';
import {
  CURRENT_IMAGE_DEFAULT_HEIGHT,
  CURRENT_IMAGE_DEFAULT_WIDTH,
  CURRENT_IMAGE_MAX_SIZE,
  CURRENT_IMAGE_MIN_HEIGHT,
  CURRENT_IMAGE_MIN_WIDTH,
  clampCurrentImageHeight,
  clampCurrentImageWidth,
} from '@features/workflow/core/types';
import {
  getWorkflowNodeHeaderProps,
  getWorkflowNodeShellProps,
  useIsWorkflowImageExport,
  WorkflowNodeHeaderButton,
} from '@features/workflow/ui/nodeChrome';
import { useProjectGraphCommands } from '@features/workflow/ui/useProjectGraphCommands';
import { useWorkflowProjectSelector } from '@features/workflow/ui/WorkflowUiContext';
import { canCopyImage } from '@platform/browser/clipboard';
import { createDeferredModule } from '@platform/react/deferredModule';
import { useMountEffect } from '@platform/react/useMountEffect';
import { shallowEqual } from '@platform/state/selectors';
import { Button } from '@platform/ui/Button';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { ResizeCorner, trackResizeDrag, usePointerDrag } from '@platform/ui/ResizeHandle';
import { StreamingImageFrame } from '@platform/ui/streaming-image/StreamingImageFrame';
import {
  imageUrlToStreamingSource,
  progressImageToStreamingSource,
} from '@platform/ui/streaming-image/streamingImageSource';
import { Tooltip } from '@platform/ui/Tooltip';
import { useStoreApi } from '@xyflow/react';
import { CopyIcon, EllipsisVerticalIcon, RotateCcwIcon } from 'lucide-react';
import {
  memo,
  useCallback,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type MouseEvent,
  type PointerEvent,
  type ReactNode,
} from 'react';
import { useTranslation } from 'react-i18next';

import type * as CurrentImageVideoSurfaceModule from './CurrentImageVideoSurface';
import type { CurrentImageVideoController } from './CurrentImageVideoSurface';
import type { CurrentImageFlowNode as CurrentImageFlowNodeType } from './flowAdapters';

const KEYBOARD_RESIZE_STEP_PX = 32;
/** Ignore sub-3px pointer jitter (such as the first click of a double-click) before committing a resize. */
const RESIZE_DRAG_THRESHOLD_PX = 3;
/** Below this width, collapse the dimension pill to an icon and hide status text visually so the title stays readable. */
const COMPACT_HEADER_WIDTH = 280;
/** Switch VideoPlayer to compact controls when the box is too tight for full transport + volume + fullscreen. */
const COMPACT_VIDEO_MIN_WIDTH = 280;
const COMPACT_VIDEO_MIN_HEIGHT = 220;

// Deferred so the video player stays out of the editor's initial chunk and a failed load offers an in-place retry.
const currentImageVideoSurface = createDeferredModule(() => import('./CurrentImageVideoSurface'));

interface DisplayedGalleryMedia {
  item: GalleryItem;
  /** Full selected GalleryItem opens the menu without refetching; legacy recentImages fall back to a ref. */
  menuTarget: GalleryItem | GalleryItemRef;
}

interface NodeDimensions {
  height: number;
  width: number;
}

/**
 * Pick the displayed live frame via the queue feature's shared auto-switch policy (`getAutoSwitchFollowedLive`).
 * Track percentage only on that live session while it is running (never overlay another slot's percentage onto a
 * settling frame), falling back to a running session only when no live frame session is followed.
 */
const resolveCurrentImageActiveSession = (
  sessions: readonly QueueActiveSession[]
): { liveSession: QueueActiveSession | null; trackedSession: QueueActiveSession | null } => {
  const liveSession = getAutoSwitchFollowedLive('progress', false, sessions, null);
  const trackedSession = liveSession
    ? liveSession.state === 'running'
      ? liveSession
      : null
    : (sessions.filter((session) => session.state === 'running').at(-1) ?? null);
  return { liveSession, trackedSession };
};

const isFullGalleryItem = (media: GalleryItem | GalleryItemRef): media is GalleryItem => 'fullUrl' in media;

const resolveDisplayedGalleryMedia = (values: Record<string, unknown>): DisplayedGalleryMedia | null => {
  const selected = getSelectedGalleryItemFromValues(values);
  if (selected) {
    return { item: selected, menuTarget: selected };
  }

  const recentImages = Array.isArray(values.recentImages) ? (values.recentImages as GeneratedImageContract[]) : [];
  const latest = recentImages[0];
  if (!latest) {
    return null;
  }

  const item = legacyGeneratedImageToGalleryItem(latest);
  return { item, menuTarget: toGalleryItemRef(item) };
};

const isSameDisplayedGalleryMedia = (a: DisplayedGalleryMedia | null, b: DisplayedGalleryMedia | null): boolean =>
  a === b ||
  (a !== null &&
    b !== null &&
    isFullGalleryItem(a.menuTarget) === isFullGalleryItem(b.menuTarget) &&
    shallowEqual(a.item, b.item));

const isTargetInFullscreen = (target: EventTarget | null): boolean =>
  target instanceof Node && Boolean(target.ownerDocument?.fullscreenElement?.contains(target));

const CurrentImageEditorNode = ({ data, selected }: NodeProps<CurrentImageFlowNodeType>) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const flowStore = useStoreApi();
  const startDrag = usePointerDrag();

  // Select only the shown media item so unrelated gallery changes (board filter, page, scroll) do not re-render.
  const displayedMedia = useWorkflowProjectSelector(
    (project) => resolveDisplayedGalleryMedia(project.galleryValues),
    isSameDisplayedGalleryMedia
  );
  const displayedItem = displayedMedia?.item ?? null;
  const projectId = useWorkflowProjectSelector((project) => project.id);
  const workflowId = useWorkflowProjectSelector((project) => project.activeWorkflowId);
  const queueItems = useWorkflowProjectSelector((project) => project.queueItems);

  const activeTargets = useActiveProgressTargets();
  const followedTargets = useFollowedProgressTargets();
  const framedTargets = useFramedProgressTargets();

  const sessions = useMemo(
    () => getQueueActiveSessions(queueItems, activeTargets, followedTargets, framedTargets),
    [queueItems, activeTargets, followedTargets, framedTargets]
  );
  const { liveSession, trackedSession } = useMemo(() => resolveCurrentImageActiveSession(sessions), [sessions]);
  const hasRunningSession = useMemo(() => sessions.some((session) => session.state === 'running'), [sessions]);
  const hasQueuedSlot = useMemo(
    () => getQueueProgressSessions(queueItems, sessions).some((session) => session.state === 'queued'),
    [queueItems, sessions]
  );

  const projectProgressImage = useQueueItemProgressImage(liveSession?.queueItemId ?? '', liveSession?.itemIndex ?? 0);
  const slotProgress = useQueueItemSlotProgress(trackedSession?.queueItemId ?? '', trackedSession?.itemIndex ?? 0);

  const displayedItemKey = useMemo(() => (displayedItem ? toGalleryItemKey(displayedItem) : null), [displayedItem]);
  const hasLiveFrame = Boolean(projectProgressImage);
  const isGenerating = hasLiveFrame || hasRunningSession;
  const isWaiting = !isGenerating && hasQueuedSlot;
  const isShowingVideo = !hasLiveFrame && displayedItem?.kind === 'video';
  const progressPercent = trackedSession ? getDeterminateProgressPercent(slotProgress?.percentage) : null;

  const videoSurfaceKey =
    displayedItem?.kind === 'video' && displayedItemKey ? `${displayedItemKey}:${displayedItem.fullUrl}` : null;

  const node = data.documentNode;
  // Select saved size from the synchronous project store so drag release commits and clears preview in one batch.
  const savedSize = useWorkflowProjectSelector((project) => {
    const currentNode = project.projectGraph.nodes.find((candidate) => candidate.id === node.id);
    const sourceNode = currentNode?.type === 'current_image' ? currentNode : node;
    return {
      height: clampCurrentImageHeight(sourceNode.data.height),
      width: clampCurrentImageWidth(sourceNode.data.width),
    };
  });
  const savedWidth = savedSize.width;
  const savedHeight = savedSize.height;
  const [dragPreview, setDragPreview] = useState<NodeDimensions | null>(null);

  const displayWidth = dragPreview?.width ?? savedWidth;
  const displayHeight = dragPreview?.height ?? savedHeight;
  const isCustomSize = displayWidth !== CURRENT_IMAGE_DEFAULT_WIDTH || displayHeight !== CURRENT_IMAGE_DEFAULT_HEIGHT;
  const isCompactHeader = displayWidth < COMPACT_HEADER_WIDTH;
  const videoPlayerSize =
    displayWidth < COMPACT_VIDEO_MIN_WIDTH || displayHeight < COMPACT_VIDEO_MIN_HEIGHT ? 'compact' : 'full';

  const videoControllerRef = useRef<CurrentImageVideoController | null>(null);
  const resizeHandleRef = useRef<HTMLDivElement | null>(null);
  const activeDragRef = useRef<AbortController | null>(null);
  const [copyReadyVideoKey, setCopyReadyVideoKey] = useState<string | null>(null);
  const [videoLoadAttempt, setVideoLoadAttempt] = useState(0);
  const [failedVideoLoadKey, setFailedVideoLoadKey] = useState<string | null>(null);
  const videoLoadKey = videoSurfaceKey ? `${videoSurfaceKey}:${videoLoadAttempt}` : null;
  const hasVideoChunkLoadFailed = isShowingVideo && videoLoadKey !== null && failedVideoLoadKey === videoLoadKey;
  const canCopyVideoFrame = isShowingVideo && videoSurfaceKey !== null && copyReadyVideoKey === videoSurfaceKey;

  const handleVideoCopyAvailabilityChange = useCallback((surfaceKey: string, isAvailable: boolean) => {
    setCopyReadyVideoKey((prev) => (isAvailable ? surfaceKey : prev === surfaceKey ? null : prev));
  }, []);

  const handleVideoLoadFailedChange = useCallback((loadKey: string, isFailed: boolean) => {
    setFailedVideoLoadKey((prev) => (isFailed ? loadKey : prev === loadKey ? null : prev));
  }, []);

  const retryVideoSurfaceLoad = useCallback(() => {
    setVideoLoadAttempt((attempt) => attempt + 1);
  }, []);

  const handleCopyCurrentFrame = useCallback((event: MouseEvent<HTMLButtonElement>) => {
    event.preventDefault();
    event.stopPropagation();
    void videoControllerRef.current?.copyCurrentFrame();
  }, []);

  const resetSize = useCallback(
    (event: MouseEvent<HTMLElement> | KeyboardEvent<HTMLElement>) => {
      event.preventDefault();
      event.stopPropagation();
      activeDragRef.current?.abort();
      activeDragRef.current = null;
      setDragPreview(null);
      editGraph(
        { height: undefined, nodeId: node.id, type: 'setCurrentImageNodeSize', width: undefined },
        { projectId, workflowId }
      );
      resizeHandleRef.current?.focus();
    },
    [editGraph, node.id, projectId, workflowId]
  );

  const handleResizePointerDown = useCallback(
    (event: PointerEvent<HTMLDivElement>) => {
      if (event.button !== 0) {
        return;
      }
      event.stopPropagation();

      const handle = event.currentTarget;
      const target = { projectId, workflowId };
      const zoom = flowStore.getState().transform[2] || 1;
      const startWidth = displayWidth;
      const startHeight = displayHeight;
      let hasCrossedThreshold = false;
      let liveWidth = startWidth;
      let liveHeight = startHeight;

      const session = startDrag(event, {
        cursor: 'nwse-resize',
        onEnd: (reason) => {
          setDragPreview(null);
          if (
            reason !== 'release' ||
            !hasCrossedThreshold ||
            (liveWidth === savedWidth && liveHeight === savedHeight)
          ) {
            return;
          }

          editGraph({ height: liveHeight, nodeId: node.id, type: 'setCurrentImageNodeSize', width: liveWidth }, target);
        },
        onMove: (deltaX, deltaY) => {
          if (!hasCrossedThreshold && Math.hypot(deltaX, deltaY) < RESIZE_DRAG_THRESHOLD_PX) {
            return;
          }
          hasCrossedThreshold = true;
          liveWidth = clampCurrentImageWidth(startWidth + deltaX / zoom);
          liveHeight = clampCurrentImageHeight(startHeight + deltaY / zoom);
          setDragPreview((prev) =>
            prev?.width === liveWidth && prev.height === liveHeight ? prev : { height: liveHeight, width: liveWidth }
          );
        },
      });

      activeDragRef.current = session;
      handle.setAttribute('data-dragging', '');
      trackResizeDrag(session.signal);
      session.signal.addEventListener('abort', () => handle.removeAttribute('data-dragging'), { once: true });
    },
    [
      displayHeight,
      displayWidth,
      editGraph,
      flowStore,
      node.id,
      projectId,
      savedHeight,
      savedWidth,
      startDrag,
      workflowId,
    ]
  );

  const handleResizeKeyDown = useCallback(
    (event: KeyboardEvent<HTMLDivElement>) => {
      const step = event.shiftKey ? KEYBOARD_RESIZE_STEP_PX * 2 : KEYBOARD_RESIZE_STEP_PX;
      const targets: Partial<Record<string, [number, number]>> = {
        ArrowDown: [displayWidth, displayHeight + step],
        ArrowLeft: [displayWidth - step, displayHeight],
        ArrowRight: [displayWidth + step, displayHeight],
        ArrowUp: [displayWidth, displayHeight - step],
        End: [CURRENT_IMAGE_MAX_SIZE, CURRENT_IMAGE_MAX_SIZE],
        Home: [CURRENT_IMAGE_MIN_WIDTH, CURRENT_IMAGE_MIN_HEIGHT],
      };
      const target = targets[event.key];
      if (!target) {
        return;
      }
      event.preventDefault();
      event.stopPropagation();
      activeDragRef.current?.abort();
      activeDragRef.current = null;
      setDragPreview(null);
      const nextWidth = clampCurrentImageWidth(target[0]);
      const nextHeight = clampCurrentImageHeight(target[1]);
      if (nextWidth !== savedWidth || nextHeight !== savedHeight) {
        editGraph(
          { height: nextHeight, nodeId: node.id, type: 'setCurrentImageNodeSize', width: nextWidth },
          { projectId, workflowId }
        );
      }
    },
    [displayHeight, displayWidth, editGraph, node.id, projectId, savedHeight, savedWidth, workflowId]
  );

  const title = node.data.label || t('widgets.workflow.addNodeDialog.currentImageTitle');
  const shownMediaRef = useMemo<GalleryItemRef | null>(
    () => (!hasLiveFrame && displayedItem ? toGalleryItemRef(displayedItem) : null),
    [displayedItem, hasLiveFrame]
  );
  const draggableImageRef = shownMediaRef?.kind === 'image' ? shownMediaRef : null;
  const shownMediaMenuTarget = !hasLiveFrame && displayedMedia ? displayedMedia.menuTarget : null;
  const openItemMenu = useGalleryItemContextMenu(shownMediaMenuTarget);
  const handleMediaContextMenu = useCallback(
    (event: MouseEvent<HTMLElement>) => {
      // The gallery menu portals under document.body, which sits behind a fullscreen top-layer video.
      // Stop propagation without preventDefault so ReactFlow's node menu stays closed and the browser menu opens.
      if (isTargetInFullscreen(event.target)) {
        event.stopPropagation();
        return;
      }
      openItemMenu?.(event);
    },
    [openItemMenu]
  );
  const imageActionsLabel = t('widgets.preview.imageActions');
  const fallbackImage = useMemo(
    () =>
      displayedItem && isGalleryImageItem(displayedItem)
        ? imageUrlToStreamingSource({
            alt: displayedItem.name || title,
            height: displayedItem.height,
            kind: 'fallback',
            src: displayedItem.fullUrl,
            width: displayedItem.width,
          })
        : null,
    [displayedItem, title]
  );
  const videoPosterFallback = useMemo(() => {
    if (!displayedItem || displayedItem.kind !== 'video') {
      return null;
    }
    const posterSource = imageUrlToStreamingSource({
      alt: displayedItem.name,
      height: displayedItem.height,
      kind: 'fallback',
      src: displayedItem.thumbnailUrl,
      width: displayedItem.width,
    });
    return (
      <Box bg="black" className="nodrag nopan" h="full" position="relative" w="full">
        <StreamingImageFrame fallbackImage={posterSource} fit="contain" h="full" liveImage={null} w="full" />
      </Box>
    );
  }, [displayedItem]);
  const renderVideoSurface = useCallback(
    (module: typeof CurrentImageVideoSurfaceModule) =>
      displayedItem?.kind === 'video' && videoSurfaceKey ? (
        <module.default
          controllerRef={videoControllerRef}
          item={displayedItem}
          nodeId={node.id}
          playerSize={videoPlayerSize}
          surfaceKey={videoSurfaceKey}
          onCopyAvailabilityChange={handleVideoCopyAvailabilityChange}
        />
      ) : null,
    [displayedItem, handleVideoCopyAvailabilityChange, node.id, videoPlayerSize, videoSurfaceKey]
  );
  const renderVideoLoadError = useCallback(
    () =>
      videoLoadKey ? (
        <CurrentImageVideoLoadError
          loadKey={videoLoadKey}
          poster={videoPosterFallback}
          onFailedChange={handleVideoLoadFailedChange}
          onRetry={retryVideoSurfaceLoad}
        />
      ) : null,
    [handleVideoLoadFailedChange, retryVideoSurfaceLoad, videoLoadKey, videoPosterFallback]
  );
  const liveImage = useMemo(() => progressImageToStreamingSource(projectProgressImage), [projectProgressImage]);

  const copyUnavailableReason = !canCopyImage()
    ? t('common.copyUnavailable')
    : !canCopyVideoFrame
      ? t('common.videoPlayer.copyCurrentFrameNotReady')
      : undefined;
  const resetSizeLabel = t('widgets.workflow.currentImageResetSize', {
    height: displayHeight,
    width: displayWidth,
  });
  const showCopyVideoFrameButton = isShowingVideo && !hasVideoChunkLoadFailed;
  const showItemMenuButton = Boolean(openItemMenu);
  const endsWithHeaderButton = showItemMenuButton || (isCustomSize ? isCompactHeader : showCopyVideoFrameButton);

  return (
    <Box
      data-is-selected={selected}
      data-workflow-node-shell="true"
      display="flex"
      flexDirection="column"
      h={`${displayHeight}px`}
      overflow="hidden"
      position="relative"
      w={`${displayWidth}px`}
      {...getWorkflowNodeShellProps({ selected })}
    >
      <Flex {...getWorkflowNodeHeaderProps({ endsWithButton: endsWithHeaderButton })} flexShrink={0} gap="1.5">
        <MiddleTruncate data-testid="current-image-node-title" flex="1" fontWeight="600" minW="0" text={title} />
        <HStack className="nodrag nopan" flexShrink={0} gap="1" ms="auto">
          {isGenerating ? (
            isCompactHeader ? (
              <VisuallyHidden data-node-status-indicator="true">{t('widgets.workflow.generating')}</VisuallyHidden>
            ) : (
              <Text color="brand.solid" data-node-status-indicator="true" fontSize="xs">
                {t('widgets.workflow.generating')}
              </Text>
            )
          ) : isWaiting ? (
            isCompactHeader ? (
              <VisuallyHidden data-node-status-indicator="true">{t('common.status.waiting')}</VisuallyHidden>
            ) : (
              <Text color="fg.muted" data-node-status-indicator="true" fontSize="xs">
                {t('common.status.waiting')}
              </Text>
            )
          ) : null}
          {showCopyVideoFrameButton ? (
            <WorkflowNodeHeaderButton
              aria-label={t('widgets.preview.copyCurrentFrame')}
              color="fg.muted"
              content={t('widgets.preview.copyCurrentFrame')}
              data-testid="current-image-copy-video-frame"
              unavailableReason={copyUnavailableReason}
              onClick={handleCopyCurrentFrame}
            >
              <Icon as={CopyIcon} boxSize="3.5" />
            </WorkflowNodeHeaderButton>
          ) : null}
          {isCustomSize ? (
            isCompactHeader ? (
              <WorkflowNodeHeaderButton
                aria-label={resetSizeLabel}
                color="fg.muted"
                content={resetSizeLabel}
                data-testid="current-image-node-reset-size"
                onClick={resetSize}
              >
                <Icon as={RotateCcwIcon} boxSize="3.5" />
              </WorkflowNodeHeaderButton>
            ) : (
              <Tooltip content={resetSizeLabel}>
                <Button
                  aria-label={resetSizeLabel}
                  color="fg.muted"
                  data-testid="current-image-node-reset-size"
                  fontSize="xs"
                  fontVariantNumeric="tabular-nums"
                  gap="1"
                  h="5"
                  minW="0"
                  px="1.5"
                  size="xs"
                  variant="subtle"
                  onClick={resetSize}
                >
                  {`${displayWidth}×${displayHeight}`}
                  <Icon aria-hidden as={RotateCcwIcon} boxSize="3" />
                </Button>
              </Tooltip>
            )
          ) : null}
          {showItemMenuButton ? (
            <WorkflowNodeHeaderButton
              aria-haspopup="menu"
              aria-label={imageActionsLabel}
              content={imageActionsLabel}
              onClick={openItemMenu}
            >
              <Icon as={EllipsisVerticalIcon} boxSize="3.5" />
            </WorkflowNodeHeaderButton>
          ) : null}
        </HStack>
      </Flex>

      {isGenerating ? (
        <Box bg="bg.muted" flexShrink={0} h="2px" overflow="hidden" position="relative" w="full">
          <Box
            animationDuration={progressPercent === null ? 'var(--wb-motion-duration-slow)' : undefined}
            animationIterationCount={
              progressPercent === null ? 'var(--wb-motion-animation-iteration-count)' : undefined
            }
            animationName={progressPercent === null ? 'pulse' : undefined}
            bg="brand.solid"
            h="full"
            transition="width var(--wb-motion-duration-slow) ease"
            w={progressPercent === null ? 'full' : `${progressPercent}%`}
          />
        </Box>
      ) : null}

      <Box
        flex="1"
        minH="0"
        overflow="hidden"
        position="relative"
        w="full"
        onContextMenu={openItemMenu || isShowingVideo ? handleMediaContextMenu : undefined}
      >
        {isShowingVideo && displayedItem?.kind === 'video' && videoLoadKey ? (
          <currentImageVideoSurface.Deferred
            key={videoLoadKey}
            fallback={videoPosterFallback}
            render={renderVideoSurface}
            renderError={renderVideoLoadError}
          />
        ) : (
          <DraggableCurrentImage itemRef={draggableImageRef}>
            <StreamingImageFrame fallbackImage={fallbackImage} fit="contain" h="full" liveImage={liveImage} w="full">
              <Flex align="center" color="fg.subtle" fontSize="xs" h="full" justify="center" px="4" textAlign="center">
                {t('widgets.workflow.currentImageEmpty')}
              </Flex>
            </StreamingImageFrame>
          </DraggableCurrentImage>
        )}

        {isGenerating ? (
          <Flex
            align="center"
            aria-hidden="true"
            bg="bg/85"
            bottom={isShowingVideo ? undefined : '2'}
            color="fg"
            data-testid="current-image-progress-badge"
            gap="1.5"
            left="2"
            pointerEvents="none"
            position="absolute"
            px={progressPercent !== null ? '2' : '1'}
            py="1"
            rounded="full"
            shadow="sm"
            top={isShowingVideo ? '2' : undefined}
            zIndex="1"
          >
            {progressPercent === null ? (
              <Spinner borderWidth="2px" boxSize="3.5" />
            ) : (
              <ProgressCircle.Root size="xs" value={progressPercent}>
                <ProgressCircle.Circle>
                  <ProgressCircle.Track />
                  <ProgressCircle.Range stroke="currentColor" strokeLinecap="round" />
                </ProgressCircle.Circle>
              </ProgressCircle.Root>
            )}
            {progressPercent !== null ? (
              <Text fontSize="xs" fontVariantNumeric="tabular-nums" fontWeight="600">
                {`${progressPercent}%`}
              </Text>
            ) : null}
          </Flex>
        ) : null}
      </Box>

      {/* Dedicated footer strip keeps the platform ResizeCorner clear of VideoPlayer's Fullscreen control. */}
      <Flex
        align="center"
        bg="bg.subtle"
        borderTopWidth="1px"
        className="nodrag nopan"
        flexShrink={0}
        h="4"
        position="relative"
        w="full"
      >
        <ResizeCorner
          ref={resizeHandleRef}
          data-testid="current-image-node-resize-handle"
          label={t('widgets.workflow.currentImageResizeHandle')}
          valueMax={CURRENT_IMAGE_MAX_SIZE}
          valueMin={CURRENT_IMAGE_MIN_WIDTH}
          valueNow={displayWidth}
          valueText={t('widgets.floating.resizeValue', { height: displayHeight, width: displayWidth })}
          onDoubleClick={resetSize}
          onKeyDown={handleResizeKeyDown}
          onPointerDown={handleResizePointerDown}
        />
      </Flex>
    </Box>
  );
};

/** Error overlay shown when the deferred video player chunk fails to load, with an in-place retry button. */
const CurrentImageVideoLoadError = ({
  loadKey,
  onFailedChange,
  onRetry,
  poster,
}: {
  loadKey: string;
  onFailedChange: (loadKey: string, isFailed: boolean) => void;
  onRetry: () => void;
  poster: ReactNode;
}) => {
  const { t } = useTranslation();

  useMountEffect(() => {
    onFailedChange(loadKey, true);
    return () => onFailedChange(loadKey, false);
  });

  const handleRetryClick = useCallback(
    (event: MouseEvent<HTMLButtonElement>) => {
      event.preventDefault();
      event.stopPropagation();
      onRetry();
    },
    [onRetry]
  );

  return (
    <Box bg="black" className="nodrag nopan" h="full" position="relative" w="full">
      {poster}
      <Flex
        align="center"
        bg="blackAlpha.700"
        data-testid="current-image-video-load-error"
        direction="column"
        gap="2.5"
        inset="0"
        justify="center"
        position="absolute"
        px="3"
        role="alert"
        textAlign="center"
      >
        <Text color="white" fontSize="sm" fontWeight="semibold">
          {t('common.videoPlayer.videoFailed')}
        </Text>
        <Button aria-label={t('common.retry')} size="sm" onClick={handleRetryClick}>
          {t('common.retry')}
        </Button>
      </Flex>
    </Box>
  );
};

/** The image under the node's frame, draggable wherever gallery images can be dropped. */
const DraggableCurrentImage = ({ children, itemRef }: { children: ReactNode; itemRef: GalleryItemRef | null }) => {
  const disabledId = useId();
  const dragData = useMemo(() => (itemRef ? getGalleryItemDragData([itemRef]) : undefined), [itemRef]);
  // Pointer drags only, as the Preview frame's: the image is no tab stop, so the canvas keeps its own keys. The header's
  // button is the keyboard's way to the item menu.
  const { listeners, setNodeRef } = useDraggable({
    data: dragData,
    disabled: !itemRef,
    id: itemRef
      ? getGalleryItemDragId(itemRef, 'workflow-current-image', disabledId)
      : `workflow-current-image:disabled:${disabledId}`,
  });

  return (
    // `nodrag`: the canvas leaves the pointer to the image drag rather than moving the node.
    <Box ref={setNodeRef} className="nodrag" cursor={itemRef ? 'grab' : undefined} h="full" w="full" {...listeners}>
      {children}
    </Box>
  );
};

const CurrentImageSnapshotNode = ({ data, selected }: NodeProps<CurrentImageFlowNodeType>) => {
  const { t } = useTranslation();
  const node = data.documentNode;
  const width = clampCurrentImageWidth(node.data.width);

  return (
    <Box
      data-is-selected={selected}
      data-workflow-node-shell="true"
      w={`${width}px`}
      {...getWorkflowNodeShellProps({ selected })}
    >
      <Flex {...getWorkflowNodeHeaderProps()}>
        <MiddleTruncate
          data-workflow-export-node-title="true"
          data-workflow-export-static-node-content="true"
          flex="1"
          fontWeight="600"
          minW="0"
          text={node.data.label || t('widgets.workflow.addNodeDialog.currentImageTitle')}
        />
      </Flex>
    </Box>
  );
};

const CurrentImageFlowNodeComponent = (props: NodeProps<CurrentImageFlowNodeType>) => {
  const isWorkflowImageExport = useIsWorkflowImageExport();

  return isWorkflowImageExport ? <CurrentImageSnapshotNode {...props} /> : <CurrentImageEditorNode {...props} />;
};

export const CurrentImageFlowNode = memo(CurrentImageFlowNodeComponent);
