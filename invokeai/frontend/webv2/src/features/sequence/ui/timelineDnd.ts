import { isGalleryItemDragData } from '@features/gallery/utility';

/** A track lane, or the space below the tracks (`trackId: null`) where a drop makes a new track. */
export interface TimelineLaneDropData {
  kind: 'timeline-lane';
  trackId: string | null;
}

export const isTimelineLaneDropData = (value: unknown): value is TimelineLaneDropData =>
  typeof value === 'object' &&
  value !== null &&
  (value as { kind?: unknown }).kind === 'timeline-lane' &&
  ((value as { trackId?: unknown }).trackId === null || typeof (value as { trackId?: unknown }).trackId === 'string');

export const acceptsTimelineDrag = (value: unknown): boolean =>
  isGalleryItemDragData(value) && value.items.some((item) => item.kind === 'video');

/** Marks a clip, region or transition on a lane: Space on one plays or pauses, Enter selects it. */
export const TIMELINE_ITEM_ATTRIBUTE = 'data-timeline-item';

/** Marks the element whose left edge is time zero; drops measure from it. */
export const TIMELINE_ORIGIN_ATTRIBUTE = 'data-timeline-origin';

/** A region: a single gallery image dropped on it becomes its start or end keyframe, whichever is nearer. */
export interface TimelineRegionDropData {
  kind: 'timeline-region';
  regionId: string;
}

export const isTimelineRegionDropData = (value: unknown): value is TimelineRegionDropData =>
  typeof value === 'object' &&
  value !== null &&
  (value as { kind?: unknown }).kind === 'timeline-region' &&
  typeof (value as { regionId?: unknown }).regionId === 'string';
