import type { ExternalModelOption, ModelConfig } from '@features/models';
import type { InvocationTemplate, ProjectGraphState } from '@features/workflow/core/types';
import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';
import type { ProjectGraphAction } from '@features/workflow/utility';

import {
  buildInvocationNode,
  createProjectGraph,
  getExternalOptionFields,
  getWorkflowNodeProviderOptions,
  projectGraphReducer,
  syncExternalOptionFields,
} from '@features/workflow/utility';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const { getInvocationTemplatesSnapshotMock, getModelsSnapshotMock } = vi.hoisted(() => ({
  getInvocationTemplatesSnapshotMock: vi.fn(),
  getModelsSnapshotMock: vi.fn(),
}));

vi.mock('@features/models', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getModelsSnapshot: getModelsSnapshotMock,
  subscribeModels: () => () => undefined,
}));

vi.mock('@features/workflow/data/templates', async (importOriginal) => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getInvocationTemplatesSnapshot: getInvocationTemplatesSnapshotMock,
  subscribeInvocationTemplates: () => () => undefined,
}));

import { WorkflowUiProvider } from '@features/workflow/ui/WorkflowUiContext';

import { ExternalOptionSyncRuntime } from './ExternalOptionSyncRuntime';

const i18n = createInstance();
await i18n.use(initReactI18next).init({
  interpolation: { escapeValue: false },
  lng: 'en',
  resources: { en: { translation: await fetch('/locales/en.json').then((response) => response.json()) } },
});

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const template = (type: string, outputs: InvocationTemplate['outputs'] = {}): InvocationTemplate => ({
  category: 'test',
  classification: 'stable',
  description: '',
  inputs: {},
  nodePack: 'invokeai',
  outputType: `${type}_output`,
  outputs,
  tags: [],
  title: type,
  type,
  useCache: true,
  version: '1.0.0',
});

const templates = {
  external_image_generation: template('external_image_generation'),
  float: template('float', {
    value: {
      description: '',
      name: 'value',
      title: 'Value',
      type: { batch: false, cardinality: 'SINGLE', name: 'FloatField' },
    },
  }),
};

const TEMPERATURE: ExternalModelOption = { key: 'temperature', label: 'Temperature', nullable: true, type: 'number' };
const QUALITY: ExternalModelOption = { key: 'quality', label: 'Quality', type: 'enum', values: ['low', 'high'] };

const model = (key: string, options: ExternalModelOption[] | null): ModelConfig =>
  ({ key, options, type: 'external_image_generator' }) as unknown as ModelConfig;

const FIELDS = getExternalOptionFields([TEMPERATURE, QUALITY], {
  getTexts: (option) => ({ description: null, label: option.label, valueLabel: (value) => value }),
  providerDefaultLabel: 'Provider default',
});

/**
 * An external node synced to `first`, with set option values and a Float connected to the temperature option.
 * `selectedKey` is the model the node holds: another one stands for a document whose inputs no longer match.
 */
const connectedDocument = (selectedKey = 'first'): ProjectGraphState => {
  const node = buildInvocationNode(templates.external_image_generation, { x: 0, y: 0 });
  node.id = 'external';
  node.data.inputs.model = { label: '', name: 'model', value: { key: selectedKey } };
  const source = buildInvocationNode(templates.float, { x: 0, y: 0 });
  source.id = 'float';
  let synced = syncExternalOptionFields({ ...createProjectGraph('wf'), nodes: [node, source] }, 'external', FIELDS);

  for (const [fieldName, value] of [
    ['external_option::temperature', 0.4],
    ['external_option::quality', 'high'],
  ] as const) {
    synced = projectGraphReducer(synced, { fieldName, nodeId: 'external', type: 'setFieldValue', value });
  }

  return {
    ...synced,
    edges: [
      {
        id: 'temperature-edge',
        source: 'float',
        sourceHandle: 'value',
        target: 'external',
        targetHandle: 'external_option::temperature',
        type: 'default',
      },
    ],
  };
};

describe('ExternalOptionSyncRuntime', () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    host = document.createElement('div');
    document.body.append(host);
    getInvocationTemplatesSnapshotMock.mockReturnValue({ error: null, status: 'loaded', templates });
  });

  afterEach(async () => {
    await act(() => root.unmount());
    host.remove();
  });

  const settle = () =>
    act(
      () =>
        new Promise<void>((resolve) => {
          setTimeout(resolve, 20);
        })
    );

  const sync = async (initial: ProjectGraphState, models: ModelConfig[]) => {
    getModelsSnapshotMock.mockReturnValue({ modelsByKey: new Map(models.map((config) => [config.key, config])) });

    let graph = initial;
    let current = { projectGraph: graph };
    const notifications = { error: vi.fn(), info: vi.fn(), success: vi.fn() };
    const listeners = new Set<() => void>();
    const apply = (action: ProjectGraphAction) => {
      graph = projectGraphReducer(graph, action);
      current = { projectGraph: graph };

      for (const listener of listeners) {
        listener();
      }
    };
    const editGraph = vi.fn(apply);
    // eslint-disable-next-line react-perf/jsx-no-new-object-as-prop -- intentionally stable for this render lifetime
    const adapter = {
      commands: { editGraph },
      notifications,
      project: {
        getSnapshot: () => current,
        subscribe: (listener: () => void) => {
          listeners.add(listener);

          return () => listeners.delete(listener);
        },
      },
    } as unknown as WorkflowUiAdapter;

    root = createRoot(host);
    await act(() => {
      root.render(
        <I18nextProvider i18n={i18n}>
          <WorkflowUiProvider adapter={adapter}>
            <ExternalOptionSyncRuntime />
          </WorkflowUiProvider>
        </I18nextProvider>
      );
    });
    await settle();

    const readNode = () => {
      const node = graph.nodes.find((candidate) => candidate.id === 'external');

      if (node?.type !== 'invocation') {
        throw new Error('The external node is gone');
      }

      return node;
    };

    return {
      editGraph,
      notifications,
      readEdges: () => graph.edges,
      readInputs: () => readNode().data.inputs,
      readProviderOptions: () => getWorkflowNodeProviderOptions(readNode(), graph.edges),
      /** The user picks a model, through the same edit the model field makes. */
      selectModel: async (key: string) => {
        await act(() => apply({ fieldName: 'model', nodeId: 'external', type: 'setFieldValue', value: { key } }));
        await settle();
      },
    };
  };

  it('keeps the values and connections when the definition of the same model is missing', async () => {
    const node = await sync(connectedDocument(), [model('first', null)]);

    // Picking the model the node already holds is not a switch.
    await node.selectModel('first');

    expect(node.editGraph).not.toHaveBeenCalled();
    expect(node.readEdges().map((edge) => edge.id)).toEqual(['temperature-edge']);
    expect(node.readInputs()['external_option::temperature']?.value).toBe(0.4);
    expect(node.readInputs()['external_option::quality']?.value).toBe('high');
    expect(node.notifications.info).not.toHaveBeenCalled();
  });

  it('removes the options of the old model on a switch to a model without a definition, and restores them back', async () => {
    const node = await sync(connectedDocument(), [model('first', [TEMPERATURE, QUALITY]), model('custom', null)]);

    await node.selectModel('custom');

    expect(node.readEdges()).toEqual([]);
    expect(Object.keys(node.readInputs()).filter((name) => name.startsWith('external_option::'))).toEqual([]);
    expect(node.readProviderOptions()).toEqual({});
    expect(node.notifications.info).toHaveBeenCalledExactlyOnceWith(
      "Removed 1 connection the selected model doesn't accept."
    );

    await node.selectModel('first');

    expect(node.readInputs()['external_option::temperature']?.value).toBeUndefined();
    expect(node.readInputs()['external_option::quality']?.value).toBe('low');
    expect(node.readProviderOptions()).toEqual({ quality: 'low', temperature: null });
  });

  it('drops the old options and their connections on a model change, and says how many connections went', async () => {
    const node = await sync(connectedDocument('second'), [
      model('first', [TEMPERATURE, QUALITY]),
      model('second', [QUALITY]),
    ]);

    expect(node.readEdges()).toEqual([]);
    expect(node.readInputs()['external_option::temperature']).toBeUndefined();
    expect(node.readInputs()['external_option::quality']?.value).toBe('high');
    expect(node.notifications.info).toHaveBeenCalledExactlyOnceWith(
      "Removed 1 connection the selected model doesn't accept."
    );
  });
});
