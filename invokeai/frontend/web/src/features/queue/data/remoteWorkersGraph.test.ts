import type { QueueBackendGraph } from '@features/queue/core/types';

import i18next from 'i18next';
import { beforeAll, beforeEach, describe, expect, it } from 'vitest';

import type { RemoteWorkersSettings } from './remoteWorkersStore';

import { applyRemoteWorkersToGraph, getRemoteWorkerSubmissionError } from './remoteWorkersGraph';
import { AUTOMATIC_REMOTE_WORKER_NODE_ID, AUTOMATIC_REMOTE_WORKER_NODE_TYPE } from './remoteWorkersGraphContract';

const worker1 = 'http://worker-1:9090';
const worker2 = 'http://worker-2:9090';

const makeGraph = (): QueueBackendGraph => ({
  id: 'graph-1',
  edges: [
    {
      source: { node_id: 'prompt', field: 'text' },
      destination: { node_id: 'denoise', field: 'positive_conditioning' },
    },
  ],
  nodes: {
    prompt: { id: 'prompt', type: 'string', text: 'hello' },
    denoise: { id: 'denoise', type: 'denoise' },
  },
});

const distributedSettings = (): RemoteWorkersSettings => ({
  enabled: true,
  workerUrls: `${worker1}\n${worker2}`,
  workerNames: { [worker1]: 'RTX5080', [worker2]: 'Server GPU' },
  disabledWorkerUrls: [],
  dispatchMode: 'distributed',
  autoTransferMissingModels: true,
  modelTransferHost: '  primary-host  ',
  keepRemoteCopies: false,
});

const remoteOnlySettings = (): RemoteWorkersSettings => ({
  ...distributedSettings(),
  dispatchMode: 'remote_only',
  autoTransferMissingModels: false,
  modelTransferHost: '',
});

beforeAll(async () => {
  const translation = {
    widgets: {
      remoteWorkers: {
        errors: {
          settingsLoadTitle: 'Remote Workers settings could not be loaded',
          settingsLoadMessage: 'Check the connection to the primary server and try invoking again.',
          reservedNodeId: 'Remote Only cannot dispatch because the reserved remote worker node ID is already in use.',
          noEnabledWorkers: 'Remote Only requires at least one enabled remote worker.',
        },
      },
    },
  };
  await i18next.init({
    lng: 'en',
    fallbackLng: 'en',
    resources: { en: { translation } },
    interpolation: { escapeValue: false },
  });
});

describe('applyRemoteWorkersToGraph', () => {
  let settings: RemoteWorkersSettings;
  beforeEach(() => {
    settings = distributedSettings();
  });

  it('leaves the graph untouched when Remote Workers are disabled', () => {
    const graph = makeGraph();
    settings = { ...settings, enabled: false };

    expect(applyRemoteWorkersToGraph(graph, null, 'gallery', settings)).toBe(graph);
  });

  it('does not overwrite a pre-existing node that uses the automatic helper id', () => {
    const graph = makeGraph();
    graph.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID] = {
      id: AUTOMATIC_REMOTE_WORKER_NODE_ID,
      type: 'some_other_node',
    };

    expect(applyRemoteWorkersToGraph(graph, null, 'gallery', settings)).toBe(graph);
  });

  it.each(['gallery', 'canvas'] as const)(
    'rejects a Remote Only helper ID collision for %s without changing the graph',
    (destination) => {
      settings = remoteOnlySettings();
      const graph = makeGraph();
      const existingNode = {
        id: AUTOMATIC_REMOTE_WORKER_NODE_ID,
        type: 'some_other_node',
      };
      graph.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID] = existingNode;

      const result = applyRemoteWorkersToGraph(graph, null, destination, settings);

      expect(result).toBe(graph);
      expect(result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID]).toBe(existingNode);
      expect(getRemoteWorkerSubmissionError(result, destination, settings)).toBe(
        'Remote Only cannot dispatch because the reserved remote worker node ID is already in use.'
      );
    }
  );

  it('does not reject a helper ID collision in Distributed mode', () => {
    const graph = makeGraph();
    graph.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID] = {
      id: AUTOMATIC_REMOTE_WORKER_NODE_ID,
      type: 'some_other_node',
    };

    const result = applyRemoteWorkersToGraph(graph, null, 'gallery', settings);

    expect(result).toBe(graph);
    expect(getRemoteWorkerSubmissionError(result, 'gallery', settings)).toBeNull();
  });

  it('does not reject a helper ID collision when Remote Workers are disabled', () => {
    settings = { ...remoteOnlySettings(), enabled: false };
    const graph = makeGraph();
    graph.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID] = {
      id: AUTOMATIC_REMOTE_WORKER_NODE_ID,
      type: 'some_other_node',
    };

    const result = applyRemoteWorkersToGraph(graph, null, 'gallery', settings);

    expect(result).toBe(graph);
    expect(getRemoteWorkerSubmissionError(result, 'gallery', settings)).toBeNull();
  });

  it('injects one Distributed helper while preserving the executable graph', () => {
    const graph = makeGraph();
    const result = applyRemoteWorkersToGraph(graph, 'board-1', 'gallery', settings);
    const helper = result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID];

    expect(result).not.toBe(graph);
    expect(result.edges).toEqual(graph.edges);
    expect(result.nodes.prompt).toEqual(graph.nodes.prompt);
    expect(helper).toMatchObject({
      id: AUTOMATIC_REMOTE_WORKER_NODE_ID,
      type: AUTOMATIC_REMOTE_WORKER_NODE_TYPE,
      remote_url: worker1,
      additional_remote_urls: worker2,
      remote_worker_names: JSON.stringify(['RTX5080', 'Server GPU']),
      dispatch_mode: 'Distributed',
      auto_transfer_missing_models: true,
      model_transfer_host: 'primary-host',
      keep_remote_copies: false,
      result_destination: 'gallery',
      local_gallery_board_id: 'board-1',
    });
    expect(helper).not.toHaveProperty('source_graph_json');
  });

  it('keeps the executable graph intact for Remote Only', () => {
    const graph = makeGraph();
    settings = { ...remoteOnlySettings(), keepRemoteCopies: true };

    const result = applyRemoteWorkersToGraph(graph, 'board-1', 'gallery', settings);
    const helper = result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID];

    expect(result.edges).toEqual(graph.edges);
    expect(result.nodes.prompt).toEqual(graph.nodes.prompt);
    expect(helper).toMatchObject({
      dispatch_mode: 'Remote Only',
      result_destination: 'gallery',
      local_gallery_board_id: 'board-1',
      keep_remote_copies: true,
    });
    expect(helper).not.toHaveProperty('source_graph_json');
  });

  it('never carries a Gallery board into a Canvas dispatch', () => {
    const graph = makeGraph();
    const result = applyRemoteWorkersToGraph(graph, 'board-1', 'canvas', settings);

    expect(result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID]?.local_gallery_board_id).toBe('');
    expect(result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID]?.result_destination).toBe('canvas');
  });

  it('excludes workers disabled with the power toggle without consulting browser health', () => {
    const graph = makeGraph();
    settings = { ...settings, disabledWorkerUrls: [worker1] };

    const result = applyRemoteWorkersToGraph(graph, null, 'gallery', settings);
    const helper = result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID];

    expect(helper).toMatchObject({
      remote_url: worker2,
      additional_remote_urls: '',
      remote_worker_names: JSON.stringify(['Server GPU']),
    });
  });

  it('keeps case-distinct workers independent after default-port normalization', () => {
    settings = {
      ...settings,
      workerUrls: 'https://Worker.test:443/A/\nhttps://worker.test/A\nhttps://worker.test/a',
      workerNames: { 'https://worker.test/A': 'Upper', 'https://worker.test/a': 'Lower' },
      disabledWorkerUrls: ['https://worker.test/a'],
    };
    const result = applyRemoteWorkersToGraph(makeGraph(), null, 'gallery', settings);
    expect(result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID]).toMatchObject({
      remote_url: 'https://worker.test/A',
      additional_remote_urls: '',
      remote_worker_names: JSON.stringify(['Upper']),
    });
  });

  it('preserves the configured slot in the default name of an enabled worker', () => {
    settings = { ...settings, workerNames: {}, disabledWorkerUrls: [worker1] };
    const result = applyRemoteWorkersToGraph(makeGraph(), null, 'gallery', settings);
    expect(result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID]).toMatchObject({
      remote_url: worker2,
      remote_worker_names: JSON.stringify(['Remote 2']),
    });
  });

  it('leaves Distributed local-only when every configured worker is disabled', () => {
    const graph = makeGraph();
    settings = { ...settings, disabledWorkerUrls: [worker1, worker2] };

    expect(applyRemoteWorkersToGraph(graph, null, 'gallery', settings)).toBe(graph);
  });

  it('rejects Remote Only submissions with no configured workers', () => {
    settings = { ...remoteOnlySettings(), workerUrls: '' };

    const graph = applyRemoteWorkersToGraph(makeGraph(), null, 'gallery', settings);

    expect(getRemoteWorkerSubmissionError(graph, 'gallery', settings)).toBe(
      'Remote Only requires at least one enabled remote worker.'
    );
  });

  it('accepts Remote Only submissions with configured workers', () => {
    settings = remoteOnlySettings();

    const graph = applyRemoteWorkersToGraph(makeGraph(), null, 'gallery', settings);

    expect(getRemoteWorkerSubmissionError(graph, 'gallery', settings)).toBeNull();
  });

  it('keeps a Remote Only helper when every configured worker is disabled', () => {
    const graph = makeGraph();
    settings = remoteOnlySettings();
    settings = { ...settings, disabledWorkerUrls: [worker1, worker2] };

    const result = applyRemoteWorkersToGraph(graph, null, 'gallery', settings);
    const helper = result.nodes[AUTOMATIC_REMOTE_WORKER_NODE_ID];

    expect(result).not.toBe(graph);
    expect(helper).toMatchObject({
      dispatch_mode: 'Remote Only',
      additional_remote_urls: '',
      remote_worker_names: '[]',
    });
    expect(helper?.remote_url).toBeUndefined();
    expect(getRemoteWorkerSubmissionError(result, 'gallery', settings)).toBe(
      'Remote Only requires at least one enabled remote worker.'
    );
  });
});
