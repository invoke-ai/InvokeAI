import type { SequenceDocument } from '@features/sequence/core/document';
import type { EditError, EditResult } from '@features/sequence/core/edits';
import type { TimelineState, TimelineStore } from '@features/sequence/core/timelineStore';

import {
  PAST_LONGEST_RENDER,
  SLIDE_BACK_BLOCKED,
  TRANSITION_APART,
  TAKE_SOUND_BLOCKED,
  TAKE_TOO_SHORT,
} from '@features/sequence/core/edits';
import { type EqualityFn, shallowEqual, useExternalStoreSelector } from '@platform/state/selectors';
import { toaster } from '@platform/ui/toaster';
import { createContext, use, useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import type { ClipFrameGrabber } from './clipFrameGrabber';

const TimelineStoreContext = createContext<TimelineStore | null>(null);

export const TimelineStoreProvider = TimelineStoreContext.Provider;

const closedSessions = new WeakSet<TimelineStore>();
/** Ends the store's session: nothing saves or shows it any more, so work it started must not land in it. */
export const closeTimelineSession = (store: TimelineStore) => void closedSessions.add(store);
export const isTimelineSessionOpen = (store: TimelineStore) => !closedSessions.has(store);

export const useTimelineStore = (): TimelineStore => {
  const store = use(TimelineStoreContext);
  if (!store) {
    throw new Error('useTimelineStore needs a TimelineStoreProvider');
  }
  return store;
};

const ClipFrameGrabberContext = createContext<ClipFrameGrabber | null>(null);

export const ClipFrameGrabberProvider = ClipFrameGrabberContext.Provider;

export const useClipFrameGrabber = (): ClipFrameGrabber => {
  const grabber = use(ClipFrameGrabberContext);
  if (!grabber) {
    throw new Error('useClipFrameGrabber needs a ClipFrameGrabberProvider');
  }
  return grabber;
};

export const useTimeline = <Selected,>(
  selector: (state: TimelineState) => Selected,
  isEqual: EqualityFn<Selected> = shallowEqual
): Selected => {
  const store = useTimelineStore();
  return useExternalStoreSelector(store.subscribe, store.getSnapshot, selector, isEqual);
};

/** Runs a core edit command (see the store's `edit`) and tells the user when the core refuses it. */
export const useTimelineEdit = () => {
  const store = useTimelineStore();
  const { i18n } = useTranslation();

  // Stable across language changes, its notices speaking the language shown when it runs: holders such as the Video
  // panel's region binding keep it for the timeline's life.
  return useCallback(
    (command: (document: SequenceDocument) => EditResult, coalesce?: string): EditError | null => {
      const t = i18n.t.bind(i18n);
      let blockedRegionIds: string[] = [];
      const error = store.edit((document) => {
        const result = command(document);
        blockedRegionIds = result.ok ? result.blockedRegionIds : [];
        return result;
      }, coalesce);
      const blocked = store
        .getSnapshot()
        .document.regions.filter((region) => blockedRegionIds.includes(region.id))
        .map((region) => region.prompt.trim() || t('widgets.timeline.region.label'));
      if (blocked.length > 0) {
        toaster.create({
          description: t('widgets.timeline.notices.regionBlockedDescription', { names: blocked.join(', ') }),
          title: t('widgets.timeline.notices.regionBlocked', { count: blocked.length }),
          type: 'warning',
        });
      }
      if (error?.code === 'locked') {
        const track = store.getSnapshot().document.tracks.find((candidate) => candidate.id === error.trackId);
        toaster.create({ title: t('widgets.timeline.notices.locked', { track: track?.name ?? '' }), type: 'warning' });
      } else if (error?.code === 'invalid') {
        const takeSound = error.issues.find((issue) => issue.startsWith(TAKE_SOUND_BLOCKED));
        const trackOf = (issue: string) =>
          store.getSnapshot().document.tracks.find((track) => issue.endsWith(`: ${track.id}`))?.name ?? '';
        const tooShort = error.issues.some((issue) => issue.startsWith(TAKE_TOO_SHORT));
        if (takeSound || tooShort || error.issues.some((issue) => issue.startsWith(PAST_LONGEST_RENDER))) {
          toaster.create({
            description: takeSound
              ? t('widgets.timeline.notices.takeSoundDescription', { track: trackOf(takeSound) })
              : tooShort
                ? t('widgets.timeline.notices.takeTooShortDescription')
                : t('widgets.timeline.notices.longestRenderDescription'),
            title: t('widgets.timeline.notices.invalid'),
            type: 'warning',
          });
          return error;
        }
        const reason = error.issues.some((issue) => issue.startsWith(SLIDE_BACK_BLOCKED))
          ? 'slideBackDescription'
          : error.issues.some((issue) => issue.startsWith(TRANSITION_APART))
            ? 'transitionApartDescription'
            : error.issues.some((issue) => issue.startsWith('transition '))
              ? 'transitionDescription'
              : 'invalidDescription';
        toaster.create({
          description: t(`widgets.timeline.notices.${reason}`),
          title: t('widgets.timeline.notices.invalid'),
          type: 'warning',
        });
      }
      return error;
    },
    [i18n, store]
  );
};
