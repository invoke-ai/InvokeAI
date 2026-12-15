import { resolvedValues } from '@platform/core/resolvedValues.testing';
import { describe, expect, it } from 'vitest';

import {
  CANVAS_BBOX_OVERLAY_KEY,
  CANVAS_CHECKERBOARD_KEY,
  CANVAS_CLIP_TO_BBOX_KEY,
  CANVAS_INVERT_BRUSH_SCROLL_KEY,
  CANVAS_NEUTRAL_SURROUND_KEY,
  CANVAS_OUTPUT_ONLY_MASKED_REGIONS_KEY,
  CANVAS_RULE_OF_THIRDS_KEY,
  CANVAS_SETTINGS,
  CANVAS_SHOW_BBOX_KEY,
  CANVAS_SHOW_GRID_KEY,
  CANVAS_SHOW_PROGRESS_KEY,
  CANVAS_SNAP_TO_GRID_KEY,
  canvasSettingsEqual,
  readCanvasBooleanSetting,
  readCanvasScrollInput,
  resolveCanvasSettings,
} from './canvasSettings';

const settingByKey = (key: string) => {
  const found = CANVAS_SETTINGS.find((s) => s.key === key);
  if (!found) {
    throw new Error(`no setting for key ${key}`);
  }
  return found;
};

const DEFAULTS = {
  [CANVAS_BBOX_OVERLAY_KEY]: false,
  [CANVAS_CHECKERBOARD_KEY]: true,
  [CANVAS_CLIP_TO_BBOX_KEY]: false,
  [CANVAS_INVERT_BRUSH_SCROLL_KEY]: false,
  [CANVAS_NEUTRAL_SURROUND_KEY]: false,
  [CANVAS_OUTPUT_ONLY_MASKED_REGIONS_KEY]: true,
  [CANVAS_RULE_OF_THIRDS_KEY]: false,
  [CANVAS_SHOW_BBOX_KEY]: true,
  [CANVAS_SHOW_GRID_KEY]: false,
  [CANVAS_SHOW_PROGRESS_KEY]: true,
  [CANVAS_SNAP_TO_GRID_KEY]: true,
};

describe('canvasSettings persistence mapping', () => {
  it('applies each setting default when values are missing', () => {
    expect(resolveCanvasSettings(undefined)).toEqual(DEFAULTS);
    expect(resolveCanvasSettings(resolvedValues({}))).toEqual(DEFAULTS);
  });

  it('reads persisted booleans over the defaults', () => {
    const resolved = resolveCanvasSettings(
      resolvedValues({
        [CANVAS_BBOX_OVERLAY_KEY]: true,
        [CANVAS_CHECKERBOARD_KEY]: false,
        [CANVAS_CLIP_TO_BBOX_KEY]: true,
        [CANVAS_INVERT_BRUSH_SCROLL_KEY]: true,
        [CANVAS_NEUTRAL_SURROUND_KEY]: true,
        [CANVAS_OUTPUT_ONLY_MASKED_REGIONS_KEY]: false,
        [CANVAS_RULE_OF_THIRDS_KEY]: true,
        [CANVAS_SHOW_BBOX_KEY]: false,
        [CANVAS_SHOW_GRID_KEY]: true,
        [CANVAS_SHOW_PROGRESS_KEY]: false,
        [CANVAS_SNAP_TO_GRID_KEY]: false,
      })
    );
    expect(resolved).toEqual({
      [CANVAS_BBOX_OVERLAY_KEY]: true,
      [CANVAS_CHECKERBOARD_KEY]: false,
      [CANVAS_CLIP_TO_BBOX_KEY]: true,
      [CANVAS_INVERT_BRUSH_SCROLL_KEY]: true,
      [CANVAS_NEUTRAL_SURROUND_KEY]: true,
      [CANVAS_OUTPUT_ONLY_MASKED_REGIONS_KEY]: false,
      [CANVAS_RULE_OF_THIRDS_KEY]: true,
      [CANVAS_SHOW_BBOX_KEY]: false,
      [CANVAS_SHOW_GRID_KEY]: true,
      [CANVAS_SHOW_PROGRESS_KEY]: false,
      [CANVAS_SNAP_TO_GRID_KEY]: false,
    });
  });

  it('falls back to the default for a non-boolean persisted value', () => {
    expect(
      readCanvasBooleanSetting(
        resolvedValues({ [CANVAS_CHECKERBOARD_KEY]: 'nope' }),
        settingByKey(CANVAS_CHECKERBOARD_KEY)
      )
    ).toBe(true);
    expect(
      readCanvasBooleanSetting(resolvedValues({ [CANVAS_SHOW_GRID_KEY]: 1 }), settingByKey(CANVAS_SHOW_GRID_KEY))
    ).toBe(false);
  });

  it('reads the scroll input, falling back to auto-detection for anything unknown', () => {
    expect(readCanvasScrollInput(resolvedValues({ scrollInput: 'trackpad' }))).toBe('trackpad');
    expect(readCanvasScrollInput(resolvedValues({ scrollInput: true }))).toBe('auto');
    expect(readCanvasScrollInput(undefined)).toBe('auto');
  });

  it('maps every setting to a unique persisted key', () => {
    const keys = CANVAS_SETTINGS.map((s) => s.key);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it('gives every engine-backed store a distinct store id (other frontend-consumed settings have none)', () => {
    const stores = CANVAS_SETTINGS.map((s) => s.store).filter((s): s is NonNullable<typeof s> => s !== undefined);
    expect(new Set(stores).size).toBe(stores.length);
    expect(settingByKey(CANVAS_SHOW_PROGRESS_KEY).store).toBeUndefined();
    expect(settingByKey(CANVAS_OUTPUT_ONLY_MASKED_REGIONS_KEY).store).toBeUndefined();
  });
});

describe('canvasSettingsEqual', () => {
  it('is true for equal maps and false when any setting differs', () => {
    const base = resolveCanvasSettings(resolvedValues({}));
    expect(canvasSettingsEqual(base, resolveCanvasSettings(resolvedValues({})))).toBe(true);
    expect(canvasSettingsEqual(base, resolveCanvasSettings(resolvedValues({ [CANVAS_SHOW_GRID_KEY]: true })))).toBe(
      false
    );
    expect(canvasSettingsEqual(base, resolveCanvasSettings(resolvedValues({ [CANVAS_SHOW_BBOX_KEY]: false })))).toBe(
      false
    );
  });
});
