import { act, useEffect } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it } from 'vitest';

import {
  getActiveInstanceIdsOutside,
  useMountedInstanceIds,
  withoutInstancesShownElsewhere,
  withPreparedInstances,
} from './useMountedInstanceIds';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement | null = null;
let root: Root | null = null;

const latest: { ids: string[] } = { ids: [] };

const Probe = ({ activeId, limit, resetKey }: { activeId: string | undefined; limit?: number; resetKey: string }) => {
  const ids = useMountedInstanceIds(activeId, resetKey, limit);

  useEffect(() => {
    latest.ids = ids;
  }, [ids]);

  return null;
};

const renderHook = async (activeId: string | undefined, limit?: number) => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);

  const rerender = async (nextActiveId: string | undefined, resetKey = 'project-a') => {
    await act(async () => {
      root?.render(<Probe activeId={nextActiveId} limit={limit} resetKey={resetKey} />);
      await Promise.resolve();
    });
  };

  await rerender(activeId);

  return { rerender };
};

afterEach(async () => {
  await act(async () => {
    root?.unmount();
    await Promise.resolve();
  });
  host?.remove();
  host = null;
  root = null;
  latest.ids = [];
});

describe('mounted instance ids', () => {
  it('remembers instances that have been shown', async () => {
    const { rerender } = await renderHook('canvas');

    expect(latest.ids).toEqual(['canvas']);

    await rerender('workflow:center');
    expect(latest.ids).toEqual(['canvas', 'workflow:center']);

    await rerender('canvas');
    expect(latest.ids).toEqual(['workflow:center', 'canvas']);
  });

  it('evicts least-recently-shown beyond the limit', async () => {
    const { rerender } = await renderHook('a', 2);

    await rerender('b');
    await rerender('c');

    expect(latest.ids).toEqual(['b', 'c']);
  });

  it('gives prepared instances only the slots recently shown ones leave free', () => {
    expect(withPreparedInstances(['a'], ['a', 'b', 'c', 'd'], 3)).toEqual(['a', 'b', 'c']);
    expect(withPreparedInstances(['a', 'b', 'c'], ['d'], 3)).toEqual(['a', 'b', 'c']);
    // A region showing nothing keeps the slot its widget will need.
    expect(withPreparedInstances([], ['a', 'b', 'c'], 3)).toEqual(['a', 'b']);
  });

  it('keeps the set stable when the active id does not change', async () => {
    const { rerender } = await renderHook('canvas');
    const first = latest.ids;

    await rerender('canvas');

    expect(latest.ids).toBe(first);
  });

  it('starts remembering once an instance finally arrives', async () => {
    const { rerender } = await renderHook(undefined);

    await rerender('canvas');

    expect(latest.ids).toEqual(['canvas']);
  });

  it('forgets everything the previous project had shown', async () => {
    const { rerender } = await renderHook('canvas');

    await rerender('workflow:center');
    expect(latest.ids).toEqual(['canvas', 'workflow:center']);

    await rerender('workflow:center', 'project-b');
    expect(latest.ids).toEqual(['workflow:center']);
  });
});

describe('instances shown elsewhere', () => {
  it('drops a kept instance another region is actively rendering', () => {
    expect(withoutInstancesShownElsewhere(['preview', 'canvas'], 'canvas', ['preview'])).toEqual(['canvas']);
  });

  it('never drops the active instance of the region asking', () => {
    expect(withoutInstancesShownElsewhere(['gallery', 'preview'], 'preview', ['preview'])).toEqual([
      'gallery',
      'preview',
    ]);
  });

  it('keeps the list identity when nothing is shown elsewhere', () => {
    const mountedIds = ['preview', 'canvas'];

    expect(withoutInstancesShownElsewhere(mountedIds, 'canvas', ['layers'])).toBe(mountedIds);
  });

  it('reads actives only, never region membership', () => {
    const widgetRegions = {
      bottom: { activeInstanceId: 'gallery:bottom', instanceIds: ['gallery:bottom'] },
      center: { activeInstanceId: 'canvas', instanceIds: ['canvas', 'preview'] },
      left: { activeInstanceId: 'generate', instanceIds: ['generate', 'upscale'] },
      right: { activeInstanceId: 'layers', instanceIds: ['layers', 'preview', 'gallery'] },
    };

    expect(getActiveInstanceIdsOutside(widgetRegions, 'center')).toEqual(['gallery:bottom', 'generate', 'layers']);
  });

  it('includes floating instance ids, since a float removes an instance from its region entirely', () => {
    const widgetRegions = {
      center: { activeInstanceId: 'canvas', instanceIds: ['canvas'] },
      right: { activeInstanceId: 'layers', instanceIds: ['layers'] },
    };

    expect(getActiveInstanceIdsOutside(widgetRegions, 'right', { 'image-map': {} })).toEqual(['canvas', 'image-map']);
  });
});
