import type { VideoWidgetValues } from '@features/video/core/types';

import { getModelsSnapshot, useModelsSelector } from '@features/models';
import { resolveVideoWidgetValues } from '@features/video/core/widgetValues';
import { use, useCallback, useMemo, useState, useSyncExternalStore } from 'react';

import {
  type VideoRegionBinding,
  VideoRegionBindingContext,
  type VideoUiAdapter,
  type VideoUiTarget,
} from './VideoUiContext';

type Patch = Parameters<VideoUiAdapter['patchValues']>[0];

const unsubscribed = () => () => {};
const unbound = () => null;
const HEIGHT_KEYS = new Set(['negativePromptHeightPx', 'positivePromptHeightPx']);

const loadedModels = () => {
  const snapshot = getModelsSnapshot();
  return snapshot.status === 'loaded' ? snapshot.models : undefined;
};

/**
 * Whether the panel's own values differ in anything but the prompt boxes' heights, which stay the panel's: a field
 * written anew that also reads differently. The model sync writing what the panel already showed
 * (`WidgetModelSyncRuntime`) is no change; resolution rebuilds objects, so those are compared by content.
 */
const ownSettingsChanged = (
  before: Record<string, unknown>,
  after: Record<string, unknown>,
  models: Parameters<typeof resolveVideoWidgetValues>[1]
) => {
  const written = [...new Set([...Object.keys(before), ...Object.keys(after)])].filter(
    (key) => !HEIGHT_KEYS.has(key) && !Object.is(before[key], after[key])
  );
  if (written.length === 0) {
    return false;
  }
  const was: Record<string, unknown> = { ...resolveVideoWidgetValues(before, models) };
  const is: Record<string, unknown> = { ...resolveVideoWidgetValues(after, models) };
  return written.some((key) => JSON.stringify(was[key]) !== JSON.stringify(is[key]));
};

/**
 * The Video panel's adapter while the timeline hands it a region (`VideoRegionBindingContext`): the region's values in
 * place of the panel's own, and writes saved into the region; the prompt boxes' heights stay the panel's. A write
 * whose region is gone, locked or would lose what its missing model held is dropped, never sent to the panel's own.
 */
export const useRegionBoundVideoUi = (base: VideoUiAdapter): VideoUiAdapter => {
  const bindings = use(VideoRegionBindingContext);
  const snapshot = useSyncExternalStore(
    bindings?.subscribe ?? unsubscribed,
    bindings?.getSnapshot ?? unbound,
    bindings?.getSnapshot ?? unbound
  );
  const { patchValues: patchOwn, projectId, rawValues, readValues: readOwn } = base;
  const binding = snapshot?.projectId === projectId ? snapshot.binding : null;
  const models = useModelsSelector((models) => (models.status === 'loaded' ? models.models : undefined), Object.is);
  const view = useMemo(
    () => binding?.read(resolveVideoWidgetValues(rawValues, models), models) ?? null,
    [binding, models, rawValues]
  );
  // Writes that land in the panel's own values while a region is shown (a recall, say) go unseen: say so.
  const [seen, setSeen] = useState({ changed: false, own: rawValues, regionId: binding?.regionId });
  if (seen.own !== rawValues || seen.regionId !== binding?.regionId) {
    const same = binding !== null && seen.regionId === binding.regionId;
    setSeen({
      changed: same && (seen.changed || ownSettingsChanged(seen.own, rawValues, models)),
      own: rawValues,
      regionId: binding?.regionId,
    });
  }

  const readRegion = useCallback(
    (target: VideoRegionBinding) => {
      const catalog = loadedModels();
      return target.read(resolveVideoWidgetValues(readOwn(), catalog), catalog);
    },
    [readOwn]
  );
  const writeTo = useCallback(
    (target: VideoRegionBinding, values: Patch, origin?: 'user' | 'system') => {
      const region = readRegion(target);
      if (!region || region.locked || region.lost.length > 0) {
        return false;
      }
      const patch = typeof values === 'function' ? values(region.values) : values;
      const heights: Partial<VideoWidgetValues> = {};
      const settings: Partial<VideoWidgetValues> = {};
      for (const [key, value] of Object.entries(patch)) {
        Object.assign(HEIGHT_KEYS.has(key) ? heights : settings, { [key]: value });
      }
      if (Object.keys(heights).length > 0) {
        patchOwn(heights, origin);
      }
      // Only a Frames edit resizes the region: a wider patch that sets frames too (a model switch, a reset) does not.
      const keys = Object.keys(settings);
      const changed = keys.every((key) => key === 'numFrames' || key === 'references')
        ? keys
        : keys.filter((key) => key !== 'numFrames');
      if (changed.length > 0) {
        target.write({ ...region.values, ...settings }, changed);
      }
      return true;
    },
    [patchOwn, readRegion]
  );
  const current = useCallback(() => {
    const state = bindings?.getSnapshot();
    return state?.projectId === projectId ? state.binding : null;
  }, [bindings, projectId]);
  const patchValues = useCallback<VideoUiAdapter['patchValues']>(
    (values, origin) => {
      const target = current();
      if (target) {
        writeTo(target, values, origin);
      } else {
        patchOwn(values, origin);
      }
    },
    [current, patchOwn, writeTo]
  );
  const readValues = useCallback(() => {
    const target = current();
    if (!target) {
      return readOwn();
    }
    const region = readRegion(target);
    return region ? { ...region.values } : {};
  }, [current, readOwn, readRegion]);
  // The target of the region shown in this render: a drop or upload begun now lands there when it resolves.
  const pinTarget = useCallback((): VideoUiTarget => {
    const target = binding;
    if (!target) {
      return {
        patchValues: (values) => {
          patchOwn(values);
          return true;
        },
        readValues: readOwn,
      };
    }
    return {
      patchValues: (values) => writeTo(target, values),
      readValues: () => {
        const region = readRegion(target);
        return region ? { ...region.values } : null;
      },
    };
  }, [binding, patchOwn, readOwn, readRegion, writeTo]);

  return useMemo(
    () =>
      binding && view
        ? {
            ...base,
            patchValues,
            pinTarget,
            rawValues: { ...view.values },
            readValues,
            region: {
              locked: view.locked,
              lost: view.lost,
              modelMissing: view.modelMissing,
              name: view.name,
              ownChanged: seen.changed,
              release: binding.release,
            },
          }
        : { ...base, patchValues, pinTarget, readValues, region: null },
    [base, binding, patchValues, pinTarget, readValues, seen.changed, view]
  );
};
