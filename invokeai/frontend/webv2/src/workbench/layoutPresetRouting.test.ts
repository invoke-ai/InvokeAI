import { describe, expect, it } from 'vitest';

import { getInvocationAfterLayoutPreset, getLayoutPresetSourceOptions } from './layoutPresetRouting';
import { layoutPresets } from './layoutPresets';

describe('layout preset routing', () => {
  it('offers only graph sources contained in the saved arrangement', () => {
    const compose = layoutPresets[0];
    const generateOnly = {
      ...compose,
      snapshot: {
        ...compose.snapshot,
        widgetRegions: {
          ...compose.snapshot.widgetRegions,
          bottom: {
            ...compose.snapshot.widgetRegions.bottom,
            instanceIds: compose.snapshot.widgetRegions.bottom.instanceIds.filter(
              (instanceId) => instanceId !== 'workflow:bottom'
            ),
          },
          center: { ...compose.snapshot.widgetRegions.center, activeInstanceId: 'preview', instanceIds: ['preview'] },
          left: { ...compose.snapshot.widgetRegions.left, activeInstanceId: 'generate', instanceIds: ['generate'] },
          right: { ...compose.snapshot.widgetRegions.right, activeInstanceId: 'gallery', instanceIds: ['gallery'] },
        },
      },
    };

    expect(getLayoutPresetSourceOptions(generateOnly)).toEqual([
      { label: 'Generate', sourceId: 'generate', typeId: 'generate' },
    ]);
  });

  it('routes Video to the Video editor only into an arrangement that holds the Timeline', () => {
    const videoEdit = layoutPresets.find((preset) => preset.id === 'video-edit')!;
    const withoutTimeline = {
      ...videoEdit,
      snapshot: {
        ...videoEdit.snapshot,
        widgetRegions: {
          ...videoEdit.snapshot.widgetRegions,
          center: { ...videoEdit.snapshot.widgetRegions.center, activeInstanceId: 'preview', instanceIds: ['preview'] },
        },
      },
    };
    const route = {
      destination: 'canvas',
      destinationLocked: false,
      sourceId: 'generate',
      sourceLocked: false,
    } as const;

    expect(getInvocationAfterLayoutPreset(route, videoEdit)).toMatchObject({
      destination: 'timeline',
      sourceId: 'video',
    });
    expect(getInvocationAfterLayoutPreset(route, withoutTimeline)).toMatchObject({
      destination: 'gallery',
      sourceId: 'video',
    });
    expect(
      getInvocationAfterLayoutPreset({ ...route, destination: 'timeline', sourceId: 'video' }, withoutTimeline)
    ).toMatchObject({ destination: 'gallery', sourceId: 'video' });
  });
});
