/**
 * Keep contracts implementation-free so persistence and presentation consumers do not load Queue runtime or widgets.
 */
export type {
  QueueHistoryItemStatus,
  QueueItem,
  QueueRunErrorCode,
  QueueState,
  QueueSubmissionRetry,
  QueueSubmissionSnapshot,
  RunRecord,
} from './core/historyTypes';
export type {
  QueueBackendGraph,
  QueueCounts,
  QueueCompiledSubmission,
  QueueItemDetailReadModel,
  QueueItemIdsReadModel,
  QueueItemProgress,
  QueueItemReadModel,
  QueueItemStatus,
  QueueNodeFieldValue,
  QueueProcessorReadModel,
  QueueQueryScope,
  QueueSeedStep,
  QueueSourceId,
  QueueStatusReadModel,
  QueueSubmissionPresentation,
  TerminalQueueItemStatus,
} from './core/types';
export {
  getQueueItemSnapshotBatchCount,
  getQueueItemSnapshotDimensions,
  getQueueItemSnapshotPositivePrompt,
} from './core/historySnapshot';
export {
  getFinishedImageCount,
  getProjectQueueIndicatorState,
  getQueueItemExpectedImageCount,
  getQueueProgressBarState,
  getQueueProgressBarValue,
  getQueueSummary,
  isOpenQueueItem,
  type ProjectQueueIndicatorState,
  type QueueProgressBarState,
  type QueueSummary,
} from './core/historySummary';
export {
  getDeterminateProgressFraction,
  getDeterminateProgressPercent,
  getProgressRailModel,
  getProgressRailSegmentValue,
  selectProjectProgressItemIds,
  type ProgressRailModel,
} from './core/progressRail';
export {
  BACKEND_SUBMITTABLE_SOURCE_IDS,
  isBackendSubmittableSourceId,
  shouldSubmitPendingQueueItem,
} from './core/submissionRules';
export { isSameSubmissionRetry, restoreSubmissionRetry, withoutSubmissionRetry } from './core/submissionRetry';
export { extractGenerationMeta, extractNamedGenerationMeta, type QueueGenerationMeta } from './core/generationMeta';
export { getQueueItemSnapshotLabel } from './core/itemLabels';
export { getQueueActivity, type QueueActivity } from './core/queueActivity';
export type { QueueBatchPage, QueueBatchSummary } from './core/lane';
export { describeQueueBatch } from './core/batchLabel';
export {
  planGenerateSubmissionBatch,
  type GeneratePromptBatchPlan,
  type GeneratePromptSubmission,
} from './core/promptBatch';
export {
  buildProjectQueueItemOriginPrefix,
  buildQueueItemOrigin,
  buildUtilityQueueItemOrigin,
  isTerminalBackendStatus,
  isUtilityQueueItemOrigin,
  isWebv2QueueItemOrigin,
  parseQueueItemOrigin,
  parseQueueItemOriginProjectId,
  type BackendSocketEvents,
  type InvocationCompleteEvent,
  type InvocationErrorEvent,
  type InvocationProgressEvent,
  type InvocationStartedEvent,
  type QueueItemStatusChangedEvent,
} from './data/events';

export {
  getAutoSwitchFollowedLive,
  getQueueActiveSessions,
  getQueueProgressSessions,
  isAutoSwitchPinHeld,
  isGalleryProgressItem,
  pickAutoSwitch,
  selectsLandedResult,
  type AutoSwitchLiveSlot,
  type AutoSwitchMode,
  type QueueActiveSession,
  type QueueProgressSession,
} from './core/activeSessions';
export type { QueueItemProgressTarget } from './core/types';
