import type { GalleryItemRef, GalleryVideoItem } from '@features/gallery';
import type { VideoWidgetValues } from '@features/video/core/types';
import type { VideoModelSwitchLoss, VideoSection } from '@features/video/core/videoPolicies';
import type { syncVideoWidgetValuesWithModels } from '@features/video/core/widgetValues';
import type { ExternalStoreCore } from '@platform/state/externalStoreCore';
import type { ReactNode } from 'react';

import { createContext, use, useMemo } from 'react';

/** The persisted open state of each Video section, kept with Generate's under the same per-user preference. */
export const VIDEO_SECTION_IDS = {
  components: 'video-components',
  concepts: 'video-concepts',
  conditioningClip: 'video-conditioning-clip',
  dimensions: 'video-dimensions',
  frames: 'video-frames',
  guidance: 'video-guidance',
  references: 'video-references',
  render: 'video-render',
  source: 'video-source',
} as const satisfies Record<VideoSection, string>;

/** Workbench supplies this UI port because features cannot import workbench. */
export interface VideoUiAdapter {
  /** Reveal this media's board, page, and cell in Gallery and show Preview. */
  findInGallery(ref: GalleryItemRef): void;
  /**
   * Where an upload made from the panel lands, resolved when the upload starts from the listing of every readable
   * board: the Gallery's auto-add board while that listing lets the account add to it, else the project's inbox; `none`
   * is Uncategorized.
   */
  getUploadBoardId(): Promise<string>;
  /** Notices about this project; `undoable` reports a change that already happened, with its Undo. */
  notifications: {
    info(title: string): void;
    undoable(title: string, notice: { onUndo: () => void; supersedes: string }): void;
  };
  /** Functional patches run synchronously against the originating project's latest normalized values. */
  patchValues(
    values: Partial<VideoWidgetValues> | ((current: VideoWidgetValues) => Partial<VideoWidgetValues>),
    origin?: 'user' | 'system'
  ): void;
  /**
   * Select item in Preview and request looping this window. Returns its playback token, or null if Preview could not be
   * raised and no request was made.
   */
  playVideoSpanInPreview(span: { endSeconds: number; item: GalleryVideoItem; startSeconds: number }): number | null;
  projectId: string;
  rawValues: Record<string, unknown>;
  /**
   * The timeline region whose values the panel shows and edits in place of its own (see `VideoRegionView`); none while
   * it edits its own. `ownChanged`: the panel's own values changed meanwhile, unseen.
   */
  region?: (Omit<VideoRegionView, 'values'> & { ownChanged: boolean; release(): void }) | null;
  /** Where a write started now lands once it completes: the region shown now, or the panel's own values. */
  pinTarget?(): VideoUiTarget;
  /** Read this project's raw panel values at call time without subscribing, for writes that complete asynchronously. */
  readValues(): Record<string, unknown>;
  /** A board refused an upload or is gone: read the listing uploads are routed by again, at once. */
  refreshBoardDestinations(): void;
  reportError(message: string): void;
  showPromptSyntaxHighlighting: boolean;
  touchGalleryImages(): void;
  /** What Preview is doing with the last span it was asked to play, for the button that asked. */
  videoSpanPlayback: VideoSpanPlaybackPort;
}

/** A write target pinned when an action starts (`pinTarget`); `patchValues` says false when it is gone. */
export interface VideoUiTarget {
  patchValues(values: Parameters<VideoUiAdapter['patchValues']>[0]): boolean;
  readValues(): Record<string, unknown> | null;
}

/** A timeline region as the panel shows it (`VideoRegionBinding.read`). */
export interface VideoRegionView {
  values: VideoWidgetValues;
  /** Its name on the timeline; empty while it has none. */
  name: string;
  /** Its saved model is not installed: the panel's stands in until the region is edited or generated. */
  modelMissing: boolean;
  /** What that stand-in would drop from the region: its runs refuse and its settings are not edited meanwhile. */
  lost: readonly { count: number; key: VideoModelSwitchLoss['key'] | 'loras' }[];
  /** Its track is locked: its settings are shown, not edited. */
  locked: boolean;
}

/** A timeline region handed to the panel to show and edit in place of its own values. */
export interface VideoRegionBinding {
  regionId: string;
  /** The region now, given the panel's own (synced) values; null once it is gone. */
  read(
    panel: VideoWidgetValues,
    models: Parameters<typeof syncVideoWidgetValuesWithModels>[1] | undefined
  ): VideoRegionView | null;
  /** Saves `values` into the region as one timeline edit; `changed` names the fields, and `numFrames` resizes it. */
  write(values: VideoWidgetValues, changed: readonly string[]): void;
  /** Stops editing the region: deselects it. */
  release(): void;
}

/** The region the timeline of `projectId` last handed the panel; App holds one per session. */
export const VideoRegionBindingContext = createContext<ExternalStoreCore<{
  binding: VideoRegionBinding | null;
  projectId: string | null;
}> | null>(null);

/**
 * Reports the armed request token, or null after disarming. isPlaying mirrors the element; pause preserves the armed
 * window for native resume.
 */
export interface VideoSpanPlaybackState {
  isPlaying: boolean;
  pause(): void;
  token: number;
}

export interface VideoSpanPlaybackPort {
  getState(): VideoSpanPlaybackState | null;
  subscribe(listener: () => void): () => void;
}

/** The adapter's callbacks, which are stable for the lifetime of a project. */
export type VideoUiActions = Pick<
  VideoUiAdapter,
  | 'findInGallery'
  | 'getUploadBoardId'
  | 'notifications'
  | 'patchValues'
  | 'pinTarget'
  | 'playVideoSpanInPreview'
  | 'readValues'
  | 'refreshBoardDestinations'
  | 'reportError'
  | 'touchGalleryImages'
  | 'videoSpanPlayback'
>;

const VideoUiContext = createContext<VideoUiAdapter | null>(null);
/** Separate actions from the value-changing adapter so action-only consumers do not rerender on form edits. */
const VideoUiActionsContext = createContext<VideoUiActions | null>(null);

export const VideoUiProvider = ({ adapter, children }: { adapter: VideoUiAdapter; children: ReactNode }) => {
  const {
    findInGallery,
    getUploadBoardId,
    notifications,
    patchValues,
    pinTarget,
    playVideoSpanInPreview,
    readValues,
    refreshBoardDestinations,
    reportError,
    touchGalleryImages,
    videoSpanPlayback,
  } = adapter;
  const actions = useMemo<VideoUiActions>(
    () => ({
      findInGallery,
      getUploadBoardId,
      notifications,
      patchValues,
      pinTarget,
      playVideoSpanInPreview,
      readValues,
      refreshBoardDestinations,
      reportError,
      touchGalleryImages,
      videoSpanPlayback,
    }),
    [
      findInGallery,
      getUploadBoardId,
      notifications,
      patchValues,
      pinTarget,
      playVideoSpanInPreview,
      readValues,
      refreshBoardDestinations,
      reportError,
      touchGalleryImages,
      videoSpanPlayback,
    ]
  );

  return (
    <VideoUiActionsContext value={actions}>
      <VideoUiContext value={adapter}>{children}</VideoUiContext>
    </VideoUiActionsContext>
  );
};

export const useVideoUi = (): VideoUiAdapter => {
  const adapter = use(VideoUiContext);

  if (!adapter) {
    throw new Error('Video UI requires an App-composed VideoUiProvider.');
  }

  return adapter;
};

export const useVideoUiActions = (): VideoUiActions => {
  const actions = use(VideoUiActionsContext);

  if (!actions) {
    throw new Error('Video UI requires an App-composed VideoUiProvider.');
  }

  return actions;
};
