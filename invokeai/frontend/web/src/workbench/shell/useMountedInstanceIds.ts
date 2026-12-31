import { useState } from 'react';

/** Per region. The built-in layouts place at most five together; the rest leaves room for widgets the user adds. */
export const MOUNTED_INSTANCE_LIMIT = 8;

/** Recently shown instances, reset per project because instance ids repeat across projects. */
export const useMountedInstanceIds = (
  activeId: string | undefined,
  resetKey: string,
  limit = MOUNTED_INSTANCE_LIMIT
): string[] => {
  const [remembered, setRemembered] = useState<{ ids: string[]; resetKey: string }>(() => ({
    ids: activeId === undefined ? [] : [activeId],
    resetKey,
  }));
  const ids = remembered.resetKey === resetKey ? remembered.ids : [];
  const next =
    activeId === undefined || ids.at(-1) === activeId
      ? ids
      : [...ids.filter((id) => id !== activeId), activeId].slice(-limit);

  if (next !== remembered.ids || resetKey !== remembered.resetKey) {
    setRemembered({ ids: next, resetKey });
  }

  return next;
};

/** Prepared instances take only the slots recently shown ones leave free. */
export const withPreparedInstances = (
  mountedIds: string[],
  preparedIds: readonly string[],
  limit = MOUNTED_INSTANCE_LIMIT
): string[] => {
  const added = preparedIds
    .filter((id) => !mountedIds.includes(id))
    .slice(0, Math.max(0, limit - Math.max(1, mountedIds.length)));

  return added.length === 0 ? mountedIds : [...mountedIds, ...added];
};

/** Excludes instances active in another region or floating window, so none mounts twice. */
export const withoutInstancesShownElsewhere = (
  mountedIds: string[],
  activeId: string | undefined,
  activeIdsElsewhere: readonly string[]
): string[] => {
  const kept = mountedIds.filter((id) => id === activeId || !activeIdsElsewhere.includes(id));

  return kept.length === mountedIds.length ? mountedIds : kept;
};

/** The `activeInstanceId` of every region except `region`, plus every floating instance id. */
export const getActiveInstanceIdsOutside = (
  widgetRegions: Record<string, { activeInstanceId: string }>,
  region: string | undefined,
  floatingWidgets?: Record<string, unknown>
): string[] => [
  ...Object.entries(widgetRegions)
    .filter(([name]) => name !== region)
    .map(([, regionState]) => regionState.activeInstanceId),
  ...Object.keys(floatingWidgets ?? {}),
];

export const areInstanceIdListsEqual = (left: readonly string[], right: readonly string[]): boolean =>
  left.length === right.length && left.every((id, index) => id === right[index]);
