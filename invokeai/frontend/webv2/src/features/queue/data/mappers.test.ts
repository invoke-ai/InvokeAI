import { describe, expect, it } from 'vitest';

import {
  mapBatchListDTO,
  mapQueueItemDetailDTO,
  mapQueueItemDTO,
  mapQueueItemIdsDTO,
  mapQueueStatusDTO,
} from './mappers';

describe('queue transport mappers', () => {
  it('maps a backend queue item into the live read model', () => {
    expect(
      mapQueueItemDTO({
        batch_id: 'batch-1',
        completed_at: '2026-07-18T01:00:00Z',
        created_at: '2026-07-18T00:00:00Z',
        destination: 'gallery',
        device: 'cuda:1',
        error_message: null,
        error_traceback: null,
        error_type: null,
        field_values: [
          { field_name: 'seed', node_path: 'noise', value: 42 },
          { field_name: 'image', node_path: 'input', value: { image_name: 'input.png' } },
        ],
        item_id: 7,
        origin: 'webv2:item-1',
        retried_from_item_id: 3,
        session: {
          results: {
            collection: { collection: [{ image_name: 'first.png' }, { image_name: 'second.png' }] },
            image: { image: { image_name: 'single.png' } },
          },
        },
        session_id: 'session-1',
        started_at: '2026-07-18T00:30:00Z',
        status: 'completed',
        updated_at: '2026-07-18T01:00:00Z',
        user_display_name: 'Ada',
        user_email: 'ada@example.com',
        user_id: 'user-1',
        workflow: { name: 'Portrait upscale', nodes: [] },
      })
    ).toEqual({
      batchId: 'batch-1',
      completedAt: '2026-07-18T01:00:00Z',
      createdAt: '2026-07-18T00:00:00Z',
      destination: 'gallery',
      device: 'cuda:1',
      errorMessage: null,
      errorTraceback: null,
      errorType: null,
      fieldValues: [
        { fieldName: 'seed', nodePath: 'noise', value: 42 },
        { fieldName: 'image', nodePath: 'input', value: { imageName: 'input.png' } },
      ],
      id: 7,
      origin: 'webv2:item-1',
      resultImageNames: ['first.png', 'second.png', 'single.png'],
      retriedFromItemId: 3,
      sessionId: 'session-1',
      startedAt: '2026-07-18T00:30:00Z',
      status: 'completed',
      updatedAt: '2026-07-18T01:00:00Z',
      userDisplayName: 'Ada',
      userEmail: 'ada@example.com',
      userId: 'user-1',
      workflowName: 'Portrait upscale',
    });
  });

  it('preserves absent nullable fields without exposing the raw session', () => {
    const item = mapQueueItemDTO({
      batch_id: 'batch-2',
      created_at: '2026-07-18T00:00:00Z',
      item_id: 8,
      session_id: 'session-2',
      status: 'pending',
      updated_at: '2026-07-18T00:00:00Z',
    });

    expect(item.fieldValues).toBeUndefined();
    expect(item.resultImageNames).toEqual([]);
    expect(item).not.toHaveProperty('session');
  });

  it('reads naive server timestamps as UTC, keeping null and ISO values', () => {
    const item = mapQueueItemDTO({
      batch_id: 'batch-3',
      completed_at: '2026-10-19 08:05:30.5',
      created_at: '2026-10-19 08:00:00.123',
      item_id: 9,
      session_id: 'session-3',
      started_at: null,
      status: 'completed',
      updated_at: '2026-10-19T08:05:30.500Z',
    });

    expect(item.createdAt).toBe('2026-10-19T08:00:00.123Z');
    expect(item.completedAt).toBe('2026-10-19T08:05:30.500Z');
    expect(item.startedAt).toBeNull();
    expect(item.updatedAt).toBe('2026-10-19T08:05:30.500Z');
  });

  it('maps status and id-list response names at the adapter boundary', () => {
    expect(mapQueueItemIdsDTO({ item_ids: [9, 8] })).toEqual({ itemIds: [9, 8] });
    expect(mapQueueItemIdsDTO({ item_ids: [9, 8], executing_root_item_ids: null })).toEqual({
      itemIds: [9, 8],
      executingRootItemIds: null,
    });
    expect(mapQueueItemIdsDTO({ item_ids: [9, 8], executing_root_item_ids: [] })).toEqual({
      itemIds: [9, 8],
      executingRootItemIds: [],
    });
    expect(mapQueueItemIdsDTO({ item_ids: [9, 8], executing_root_item_ids: [7] })).toEqual({
      itemIds: [9, 8],
      executingRootItemIds: [7],
    });
    expect(
      mapQueueStatusDTO({
        processor: { is_processing: true, is_started: true },
        queue: {
          batch_id: 'batch-1',
          canceled: 1,
          completed: 2,
          failed: 3,
          in_progress: 4,
          item_id: 7,
          pending: 5,
          queue_id: 'default',
          session_id: 'session-1',
          total: 15,
          user_in_progress: 1,
          user_pending: 2,
          waiting: 0,
        },
      })
    ).toEqual({
      processor: { isProcessing: true, isStarted: true },
      queue: {
        batchId: 'batch-1',
        canceled: 1,
        completed: 2,
        failed: 3,
        inProgress: 4,
        itemId: 7,
        pending: 5,
        queueId: 'default',
        sessionId: 'session-1',
        total: 15,
        userInProgress: 1,
        userPending: 2,
        waiting: 0,
      },
    });
  });

  it('maps the saved execution data of an item separately from the live row', () => {
    const graph = { edges: [], id: 'graph-1', nodes: { noise: { id: 'noise', type: 'noise' } } };
    const results = { noise: { noise: { image_name: 'noise.png' } } };
    const workflow = { name: 'Portrait', nodes: [] };

    expect(
      mapQueueItemDetailDTO({
        batch_id: 'batch-1',
        created_at: '2026-07-18T00:00:00Z',
        error_message: 'boom',
        error_traceback: 'Traceback…',
        error_type: 'RuntimeError',
        field_values: [{ field_name: 'value', node_path: 'seed', value: 42 }],
        item_id: 7,
        priority: 1,
        session: { graph, results },
        session_id: 'session-1',
        status: 'failed',
        updated_at: '2026-07-18T01:00:00Z',
        workflow,
      })
    ).toEqual({
      errorMessage: 'boom',
      errorTraceback: 'Traceback…',
      errorType: 'RuntimeError',
      fieldValues: [{ fieldName: 'value', nodePath: 'seed', value: 42 }],
      graph,
      id: 7,
      priority: 1,
      results,
      sessionId: 'session-1',
      status: 'failed',
      workflow,
    });
  });

  it('reads an empty detail for a redacted or still-pending item', () => {
    expect(
      mapQueueItemDetailDTO({
        batch_id: 'redacted',
        created_at: '2026-07-18T00:00:00Z',
        item_id: 8,
        session_id: 'redacted',
        status: 'pending',
        updated_at: '2026-07-18T00:00:00Z',
      })
    ).toEqual({
      errorMessage: null,
      errorTraceback: null,
      errorType: null,
      fieldValues: null,
      graph: {},
      id: 8,
      priority: null,
      results: {},
      sessionId: 'redacted',
      status: 'pending',
      workflow: null,
    });
  });

  it('keeps the workflow-call parent on the live row so child items can hide retry', () => {
    expect(
      mapQueueItemDTO({
        batch_id: 'batch-1',
        created_at: '2026-07-18T00:00:00Z',
        item_id: 9,
        parent_item_id: 7,
        session_id: 'session-9',
        status: 'failed',
        updated_at: '2026-07-18T00:00:00Z',
      }).parentItemId
    ).toBe(7);
  });

  it('maps a batch page with every summary field, including naive server times', () => {
    expect(
      mapBatchListDTO({
        items: [
          {
            avg_duration_s: 14.2,
            batch_id: 'batch-1',
            completed_at: null,
            counts: { canceled: 0, completed: 4, failed: 1, in_progress: 1, pending: 14, total: 20, waiting: 0 },
            created_at: '2026-07-18 00:00:00',
            destination: 'canvas',
            first_error: { error_message: 'CUDA out of memory', error_type: 'OutOfMemoryError', item_id: 12 },
            origin: 'webv2:p:project-1:q:run-1',
            pause_after: true,
            priority: 2,
            project_id: 'project-1',
            queue_id: 'default',
            result_preview: { refs: [{ kind: 'video', name: 'clip.mp4' }], total: 5 },
            running: [{ device: 'cuda:0', item_id: 13, started_at: '2026-07-18 00:01:00' }],
            runs: 2,
            sample_field_values: [{ field_name: 'value', node_path: 'input', value: { image_name: 'in.png' } }],
            started_at: '2026-07-18T00:00:30Z',
            user_display_name: 'Dana',
            user_email: 'dana@example.test',
            user_id: 'user-dana',
            variations: [{ distinct: 5, field_name: 'value', node_path: 'positive_prompt' }],
            workflow_name: 'Upscale 4x',
          },
        ],
        next_cursor: 'cursor-2',
        totals: { all: 31, canceled: 2, failed: 3 },
      })
    ).toEqual({
      items: [
        {
          avgDurationSeconds: 14.2,
          batchId: 'batch-1',
          completedAt: null,
          counts: { canceled: 0, completed: 4, failed: 1, inProgress: 1, pending: 14, total: 20, waiting: 0 },
          createdAt: '2026-07-18T00:00:00.000Z',
          destination: 'canvas',
          firstError: { errorMessage: 'CUDA out of memory', errorType: 'OutOfMemoryError', itemId: 12 },
          origin: 'webv2:p:project-1:q:run-1',
          pauseAfter: true,
          priority: 2,
          projectId: 'project-1',
          queueId: 'default',
          resultPreview: { refs: [{ kind: 'video', name: 'clip.mp4' }], total: 5 },
          running: [{ device: 'cuda:0', itemId: 13, startedAt: '2026-07-18T00:01:00.000Z' }],
          runs: 2,
          sampleFieldValues: [{ fieldName: 'value', nodePath: 'input', value: { imageName: 'in.png' } }],
          startedAt: '2026-07-18T00:00:30Z',
          userDisplayName: 'Dana',
          userEmail: 'dana@example.test',
          userId: 'user-dana',
          variations: [{ distinct: 5, fieldName: 'value', nodePath: 'positive_prompt' }],
          workflowName: 'Upscale 4x',
        },
      ],
      nextCursor: 'cursor-2',
      totals: { all: 31, canceled: 2, failed: 3 },
    });
  });
});
