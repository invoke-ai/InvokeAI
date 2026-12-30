import { graphWidgetSources } from '@workbench/graphWidgets';
import { describe, expect, it } from 'vitest';

import { getInitialLayoutPresetIconId, getInitialLayoutPresetRoute } from './layoutPresetDialogModel';

describe('layout preset dialog model', () => {
  it('falls back to a focusable icon when a persisted icon id is unknown', () => {
    expect(getInitialLayoutPresetIconId('star')).toBe('star');
    expect(getInitialLayoutPresetIconId('retired-icon')).toBe('layout-grid');
    expect(getInitialLayoutPresetIconId(undefined)).toBe('layout-grid');
  });

  it('keeps an available saved route and repairs a stale source from the first available option', () => {
    const options = graphWidgetSources.filter(
      (source) => source.sourceId === 'generate' || source.sourceId === 'canvas'
    );

    expect(getInitialLayoutPresetRoute({ destination: 'canvas', sourceId: 'canvas' }, options, false)).toEqual({
      destination: 'canvas',
      sourceId: 'canvas',
    });
    expect(getInitialLayoutPresetRoute({ destination: 'gallery', sourceId: 'workflow' }, options, false)).toEqual({
      destination: 'gallery',
      sourceId: 'generate',
    });
    expect(getInitialLayoutPresetRoute({ destination: 'gallery', sourceId: 'workflow' }, [], false)).toBeUndefined();
  });

  it('starts a Video route at the Video editor only for an arrangement holding the Timeline', () => {
    const video = graphWidgetSources.filter((source) => source.sourceId === 'video');

    expect(getInitialLayoutPresetRoute(undefined, video, true)).toEqual({ destination: 'timeline', sourceId: 'video' });
    expect(getInitialLayoutPresetRoute(undefined, video, false)).toEqual({ destination: 'gallery', sourceId: 'video' });
  });
});
