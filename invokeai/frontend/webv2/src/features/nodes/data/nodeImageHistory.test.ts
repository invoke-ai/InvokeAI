import { accountLifecycle } from '@platform/state/accountLifecycle';
import { beforeEach, expect, it, vi } from 'vitest';

import { nodeExecutionStore, nodeImageHistory } from './nodeExecutionStore';

const origin = { projectId: 'project', workflowId: 'workflow' };
const nodeId = 'output';
const entries = () => nodeImageHistory.get(origin.projectId, origin.workflowId, nodeId);
let tick = 0;
const finish = (
  itemId: number,
  invocationId: string,
  imageName = 'image.png',
  intermediate = false,
  timestamp = ++tick
) =>
  nodeExecutionStore.completed({
    invocation: { id: invocationId, is_intermediate: intermediate },
    invocation_source_id: nodeId,
    item_id: itemId,
    timestamp,
    result: { type: 'image_output', image: { image_name: imageName } },
  });

beforeEach(() => {
  accountLifecycle.activate('artist');
  nodeExecutionStore.setOrigin(origin);
});

it('publishes buffered completions in order to early and late subscribers and fences account changes during load', async () => {
  const early = vi.fn();
  const leaveEarly = nodeImageHistory.subscribe(early);
  finish(5, 'previous-account');
  accountLifecycle.activate('another-artist');
  nodeExecutionStore.setOrigin(origin);
  finish(6, 'first', 'a.png', false, 10);
  finish(6, 'second', 'b.png', false, 10);
  await vi.dynamicImportSettled();
  expect(early).toHaveBeenCalled();
  expect(entries().map((entry) => entry.invocationId)).toEqual(['second', 'first']);
  leaveEarly();

  const late = vi.fn();
  const leaveLate = nodeImageHistory.subscribe(late);
  expect(entries()[0]?.sequence).toBe(2);
  finish(6, 'third', 'c.png', false, 10);
  expect(late).toHaveBeenCalledOnce();
  expect(entries()[0]).toMatchObject({ invocationId: 'third', sequence: 3 });
  leaveLate();
});

it('keeps recent saved outputs across runs, distinguishing loop executions while ignoring replay and intermediates', async () => {
  for (let i = 1; i <= 9; i++) {
    finish(42, `loop-${i}`);
  }
  nodeExecutionStore.clearAll();
  nodeExecutionStore.setOrigin(origin);
  finish(43, 'first');
  finish(43, 'first');
  finish(43, 'preview', 'intermediate.png', true);
  await vi.dynamicImportSettled();
  expect(entries().map(({ itemId, sequence }) => [itemId, sequence])).toEqual([
    [43, 1],
    [42, 9],
    [42, 8],
    [42, 7],
    [42, 6],
    [42, 5],
    [42, 4],
    [42, 3],
  ]);
});

it('deduplicates executions after their thumbnails leave the window and counts interleaved runs independently', async () => {
  finish(40, 'first', 'first.png', false, 0);
  for (let i = 1; i <= 9; i++) {
    finish(41, `loop-${i}`, 'image.png', false, i);
  }
  await vi.dynamicImportSettled();
  const beforeReplay = entries();
  expect(beforeReplay.every((entry) => entry.itemId === 41)).toBe(true);
  finish(41, 'loop-1', 'image.png', false, 1);
  expect(entries()).toBe(beforeReplay);
  finish(40, 'second', 'image.png', false, 99);
  expect(entries()[0]).toMatchObject({ itemId: 40, sequence: 2 });
});

it('shows same-second completions in arrival order even when the newest execution ID sorts last', async () => {
  for (const id of ['z', 'y', 'x', 'w', 'v', 'u', 't', 's', 'a']) {
    finish(7, id, 'image.png', false, 100);
  }
  await vi.dynamicImportSettled();
  expect(entries().map((entry) => entry.invocationId)).toEqual(['a', 's', 't', 'u', 'v', 'w', 'x', 'y']);
  const visible = entries();
  finish(7, 'z', 'image.png', false, 100);
  expect(entries()).toBe(visible);
});

it('ignores a replay beyond the identity window and uses the execution ID after a run counter is evicted', async () => {
  for (let i = 1; i <= 65; i++) {
    finish(10, `exec-${i}`, 'image.png', false, i);
  }
  await vi.dynamicImportSettled();
  const visible = entries();
  finish(10, 'exec-1', 'image.png', false, 1);
  expect(entries()).toBe(visible);

  for (let item = 11; item <= 27; item++) {
    finish(item, 'first', 'image.png', false, 100 + item);
  }
  finish(10, 'returning-execution', 'image.png', false, 200);
  expect(entries()[0]).toMatchObject({ invocationId: 'returning-execution', itemId: 10, sequence: null });
});

it('isolates equal node IDs across workflows and projects and clears retained history on an account change', async () => {
  finish(1, 'saved', 'first.png');
  await vi.dynamicImportSettled();
  for (const other of [
    { ...origin, projectId: 'another' },
    { ...origin, workflowId: 'another' },
  ]) {
    nodeExecutionStore.setOrigin(other);
    finish(2, 'saved', 'second.png');
    expect(nodeImageHistory.get(other.projectId, other.workflowId, nodeId).map((entry) => entry.imageName)).toEqual([
      'second.png',
    ]);
  }
  nodeExecutionStore.clearAll();
  finish(3, 'unknown-origin');
  expect(entries().map((entry) => entry.imageName)).toEqual(['first.png']);
  accountLifecycle.activate('another-artist');
  expect(entries()).toEqual([]);
});
