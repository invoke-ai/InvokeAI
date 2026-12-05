import type { QueueBackendGraph, QueueCompiledSubmission, QueueResultDestination } from '@features/queue/core/types';

import i18next from 'i18next';

import type { RemoteWorkersSettings } from './remoteWorkersStore';

import {
  AUTOMATIC_REMOTE_WORKER_NODE_ID,
  AUTOMATIC_REMOTE_WORKER_NODE_TYPE,
  hasRemoteWorkerDispatchNode,
} from './remoteWorkersGraphContract';
import { getRemoteWorkerUrls, getRemoteWorkersSettings } from './remoteWorkersStore';

/** Capture account settings without retaining mutable arrays or maps. */
export const captureRemoteWorkersSettings = (): RemoteWorkersSettings => {
  const settings = getRemoteWorkersSettings();
  return {
    ...settings,
    workerNames: { ...settings.workerNames },
    disabledWorkerUrls: [...settings.disabledWorkerUrls],
  };
};

export const getRemoteWorkerSubmissionError = (
  graph: QueueBackendGraph,
  destination: QueueResultDestination,
  settings?: Readonly<RemoteWorkersSettings>
): string | null => {
  if (
    settings?.enabled &&
    settings.dispatchMode === 'remote_only' &&
    (destination === 'gallery' || destination === 'canvas') &&
    Object.hasOwn(graph.nodes, AUTOMATIC_REMOTE_WORKER_NODE_ID) &&
    !hasRemoteWorkerDispatchNode(graph)
  ) {
    return i18next.t('widgets.remoteWorkers.errors.reservedNodeId');
  }

  for (const node of Object.values(graph.nodes)) {
    if (node.type !== AUTOMATIC_REMOTE_WORKER_NODE_TYPE || node.dispatch_mode !== 'Remote Only') {
      continue;
    }
    const urls = [node.remote_url, node.additional_remote_urls]
      .filter((value): value is string => typeof value === 'string')
      .join('\n')
      .trim();
    if (!urls || getRemoteWorkerUrls(urls).length === 0) {
      return i18next.t('widgets.remoteWorkers.errors.noEnabledWorkers');
    }
  }
  return null;
};

/** Adds remote dispatch metadata without mutating the original graph. */
export const applyRemoteWorkersToGraph = (
  graph: QueueBackendGraph,
  galleryBoardId: string | null,
  destination: QueueResultDestination,
  settings?: Readonly<RemoteWorkersSettings>
): QueueBackendGraph => {
  if (!settings?.enabled || (destination !== 'gallery' && destination !== 'canvas')) {
    return graph;
  }

  const configuredUrls = getRemoteWorkerUrls(settings.workerUrls);
  // Availability is backend-owned; browser health is display-only.
  const urls = configuredUrls.filter((url) => !settings.disabledWorkerUrls.includes(url.toLowerCase()));
  if ((urls.length === 0 && settings.dispatchMode !== 'remote_only') || hasRemoteWorkerDispatchNode(graph)) {
    return graph;
  }
  if (Object.hasOwn(graph.nodes, AUTOMATIC_REMOTE_WORKER_NODE_ID)) {
    return graph;
  }

  const names = urls.map(
    (url) => settings.workerNames[url.toLowerCase()]?.trim() || `Remote ${configuredUrls.indexOf(url) + 1}`
  );
  const [remoteUrl, ...additionalUrls] = urls;

  const kickoff = {
    id: AUTOMATIC_REMOTE_WORKER_NODE_ID,
    type: AUTOMATIC_REMOTE_WORKER_NODE_TYPE,
    use_cache: false,
    is_intermediate: true,
    remote_url: remoteUrl,
    additional_remote_urls: additionalUrls.join('\n'),
    remote_worker_names: JSON.stringify(names),
    dispatch_mode: settings.dispatchMode === 'remote_only' ? 'Remote Only' : 'Distributed',
    auto_transfer_missing_models: settings.autoTransferMissingModels,
    model_transfer_host: settings.modelTransferHost.trim(),
    keep_remote_copies: settings.keepRemoteCopies,
    result_destination: destination,
    local_gallery_board_id:
      destination === 'gallery' && galleryBoardId && galleryBoardId !== 'none' ? galleryBoardId : '',
  };

  // Both modes preserve the executable graph. Distributed shares eligible
  // work between Local and remote workers. The backend parks Remote Only
  // items before Local can claim them, leaving execution to the remote pool.
  return {
    ...graph,
    nodes: { ...graph.nodes, [AUTOMATIC_REMOTE_WORKER_NODE_ID]: kickoff },
  };
};

/** Prepare only the execution snapshot, before it is persisted or submitted. */
export const prepareRemoteWorkerSubmission = (
  submission: QueueCompiledSubmission,
  galleryBoardId: string | null,
  destination: QueueResultDestination,
  settings?: Readonly<RemoteWorkersSettings>
): QueueCompiledSubmission => {
  if (submission.kind === 'invalid') {
    return submission;
  }
  const graph = applyRemoteWorkersToGraph(submission.graph, galleryBoardId, destination, settings);
  const error = getRemoteWorkerSubmissionError(graph, destination, settings);
  if (error) {
    return { error, kind: 'invalid' };
  }
  return graph === submission.graph ? submission : { ...submission, graph };
};
