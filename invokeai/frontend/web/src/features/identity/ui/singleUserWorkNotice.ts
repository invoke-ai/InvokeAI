import type { TFunction } from 'i18next';

import { getSingleUserWork, type SingleUserWork } from '@features/identity/data/api';
import { getAuthSession } from '@features/identity/session';
import { captureAccountScope } from '@platform/state/accountLifecycle';
import { ACTION_TOAST_DURATION_MS, createActionToast } from '@platform/ui/toaster';
import { queryOptions } from '@tanstack/react-query';

// No React UI here: the sign-in screen loads eagerly, and the banner's dialog must not load with it.

/** Admin-only: the query must never run for another account (the backend refuses it with 403 anyway). */
export const singleUserWorkQuery = queryOptions({
  queryFn: ({ signal }) => getSingleUserWork(signal),
  queryKey: ['identity', 'singleUserWork'],
});

export const KIND_LABEL_KEYS: Record<keyof SingleUserWork, string> = {
  projects: 'users.singleUserWork.kinds.projects',
  boards: 'users.singleUserWork.kinds.boards',
  images: 'users.singleUserWork.kinds.images',
  videos: 'users.singleUserWork.kinds.videos',
  workflows: 'users.singleUserWork.kinds.workflows',
  style_presets: 'users.singleUserWork.kinds.style_presets',
  system_prompts: 'users.singleUserWork.kinds.system_prompts',
  wildcards: 'users.singleUserWork.kinds.wildcards',
  fonts: 'users.singleUserWork.kinds.fonts',
  queue_items: 'users.singleUserWork.kinds.queue_items',
  project_workspaces: 'users.singleUserWork.kinds.project_workspaces',
};

export const pendingKinds = (work: SingleUserWork): (keyof SingleUserWork)[] =>
  (Object.keys(KIND_LABEL_KEYS) as (keyof SingleUserWork)[]).filter((kind) => (work[kind] ?? 0) > 0);

/** Per origin by nature of `localStorage`: the notice shows once per account in each browser. */
const NOTICE_SHOWN_STORAGE_KEY_PREFIX = 'invokeai:v7:webv2:single-user-work-notice-shown:';

const wasNoticeShown = (userId: string): boolean => {
  try {
    return window.localStorage.getItem(`${NOTICE_SHOWN_STORAGE_KEY_PREFIX}${userId}`) === 'true';
  } catch {
    return false;
  }
};

const rememberNoticeShown = (userId: string): void => {
  try {
    window.localStorage.setItem(`${NOTICE_SHOWN_STORAGE_KEY_PREFIX}${userId}`, 'true');
  } catch {
    // Storage unavailable: the notice shows again at the next sign-in; the Users page shows the same state.
  }
};

/**
 * After an administrator signs in, points out work they can take on the Users page, once per account in each browser.
 * A toast: sign-in may land outside any project, where the workbench's notification center is not mounted.
 */
export const announceSingleUserWork = async (
  t: TFunction,
  userId: string,
  openUsersPage: () => void
): Promise<void> => {
  if (wasNoticeShown(userId)) {
    return;
  }
  const scope = captureAccountScope();
  // The account may have changed while this module loaded: the scope is the new account's.
  if (getAuthSession().user?.user_id !== userId) {
    return;
  }
  try {
    if (pendingKinds(await getSingleUserWork(scope.signal)).length === 0) {
      return;
    }
  } catch {
    return; // Only a hint; the Users page shows the same state.
  }
  const shown = createActionToast({
    actions: [{ label: t('users.singleUserWork.openUsers'), onClick: openUsersPage }],
    description: t('users.singleUserWork.notice'),
    duration: ACTION_TOAST_DURATION_MS,
    signal: scope.signal,
    title: t('users.singleUserWork.title'),
    type: 'info',
  });
  if (shown !== null) {
    rememberNoticeShown(userId);
  }
};
