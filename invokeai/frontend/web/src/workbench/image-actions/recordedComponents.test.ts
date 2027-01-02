/**
 * Every component model a compiled graph hands to a loader reaches the metadata record under the key recall reads. A
 * node field that holds a model needs a record key or a reason for omission.
 */

import type { BackendGraphContract, BackendInvocationContract } from '@features/generation/contracts';

import { RECORDED_COMPONENT_FIELDS } from '@features/generation/core/graphBuilder';
import {
  generateGraphCases,
  satisfiedSettingsFor,
  tunedSettingsFor,
} from '@features/generation/core/graphCoverage.testing';
import { compileGenerateGraph } from '@features/generation/graph';
import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { compileUpscaleGraph } from '@features/upscale/core/graph';
import { CASES as UPSCALE_CASES, valuesForCase } from '@features/upscale/core/upscaleGraphCoverage.testing';
import { describe, expect, it } from 'vitest';

import {
  canvasRecordCases,
  canvasSettingsOf,
  compileCanvasRecordCase,
  compileGenerateRecordCase,
  generateRecordCases,
  PROJECT_SETTINGS,
} from './imageRecordCases.testing';
import { recordOf } from './recallContract.testing';
import { videoRecordCases } from './videoRecordCases.testing';

seedArchitectureCapabilities();

const REFERENCE = 'A reference model, which `ref_images` records with its image.';
const PROVIDER = 'The external provider model is the main model, recorded as `model`.';

/** Model-valued fields that are not components: `node type.field` and where the record holds them instead. */
const EXCLUDED: Readonly<Record<string, string>> = {
  'anima_ip_adapter.ip_adapter_model': REFERENCE,
  'controlnet.control_model':
    'A Canvas control layer records its model with the layer; the Upscale tile ControlNet is recorded as `tile_controlnet`.',
  'detect_objects.model': 'Recorded with its rule in `auto_inpaint`, which recall reads.',
  'flux_ip_adapter.ip_adapter_model': REFERENCE,
  'flux_redux.redux_model': REFERENCE,
  'gemini_image_generation.model': PROVIDER,
  'ip_adapter.ip_adapter_model': REFERENCE,
  'lora_selector.lora': 'Recorded in `loras`, read from the same nodes.',
  'ltx2_duration.duration_head': 'Recall restores the resulting `num_frames` with Auto duration off.',
  'openai_image_generation.model': PROVIDER,
  'seedream_image_generation.model': PROVIDER,
  'spandrel_image_to_image_autoscale.image_to_image_model': 'An Upscale panel setting, recorded as `upscale_model`.',
  't2i_adapter.t2i_adapter_model': 'A Canvas control layer records its model with the layer.',
  'z_image_control.control_model': 'The Upscale tile control, recorded as `tile_controlnet`.',
};

interface GraphCase {
  graph: BackendGraphContract;
  label: string;
  /** The selected main, recorded separately as `model`. */
  mainKey: string;
  record: Record<string, unknown>;
}

const IDENTIFIER_FIELDS = new Set(['base', 'hash', 'key', 'name', 'submodel_type', 'type']);

const isModelIdentifier = (value: unknown): value is { key: string } =>
  typeof value === 'object' &&
  value !== null &&
  ['key', 'base', 'type'].every((field) => typeof (value as Record<string, unknown>)[field] === 'string');

const recordFieldsFor = (
  node: BackendInvocationContract,
  mainKey: string
): Readonly<Record<string, readonly string[]>> => {
  const fields = RECORDED_COMPONENT_FIELDS[node.type] ?? {};
  if (node.id === 'anima_inpaint_adapter') {
    return { control_model: ['anima_inpaint_adapter'] };
  }
  if (node.type !== 'minimax_h3_model_loader') {
    return fields;
  }

  const { model, transformer_model: transformer } = node;

  return {
    ...fields,
    ...(isModelIdentifier(model) && model.key !== mainKey ? { model: ['minimax_h3_component_source'] } : {}),
    ...(isModelIdentifier(transformer) && transformer.key !== mainKey
      ? { transformer_model: ['minimax_h3_hybrid_base_model'] }
      : {}),
  };
};

const isMainModelField = (node: BackendInvocationContract, field: string): boolean =>
  (field === 'model' && node.type.endsWith('_model_loader')) ||
  (field === 'transformer_model' && node.type === 'minimax_h3_model_loader') ||
  (field === 'overlay_model' && node.type === 'minimax_h3_hybrid_overlay');

const buildCases = (): GraphCase[] => {
  const cases: GraphCase[] = [];
  const add = (
    label: string,
    mainKey: string,
    compiled: Parameters<typeof recordOf>[0],
    batch: Parameters<typeof recordOf>[1]
  ) => cases.push({ graph: compiled.backendGraph, label, mainKey, record: recordOf(compiled, batch) });

  for (const testCase of generateRecordCases()) {
    add(`generate ${testCase.label}`, testCase.model.key, compileGenerateRecordCase(testCase), testCase.settings);
  }

  for (const { base, label, shape } of generateGraphCases) {
    const satisfied = satisfiedSettingsFor(base, shape);
    const tuned = tunedSettingsFor(base, shape);

    add(
      `generate satisfied ${label}`,
      satisfied.model.key,
      compileGenerateGraph(satisfied.settings, satisfied.model, 'gallery', PROJECT_SETTINGS),
      satisfied.settings
    );
    add(
      `generate tuned ${label}`,
      tuned.model.key,
      compileGenerateGraph(tuned.settings, tuned.model, 'gallery', tuned.projectSettings),
      tuned.settings
    );
  }

  for (const testCase of canvasRecordCases()) {
    add(`canvas ${testCase.label}`, testCase.model.key, compileCanvasRecordCase(testCase), canvasSettingsOf(testCase));
  }

  for (const testCase of UPSCALE_CASES) {
    const { values } = valuesForCase(testCase);

    add(
      `upscale ${testCase.label}`,
      values.model!.key,
      compileUpscaleGraph(values, 'gallery', { useCpuNoise: true }),
      values
    );
  }

  for (const { graph, label, model, record } of videoRecordCases()) {
    cases.push({ graph, label: `video ${label}`, mainKey: model.key, record });
  }

  return cases;
};

describe('recorded components', () => {
  let cases: GraphCase[] | undefined;
  const getCases = () => (cases ??= buildCases());
  const loaderNodes = ({ graph }: GraphCase) =>
    Object.values(graph.nodes).filter(({ type }) => type !== 'core_metadata');

  it('lists every model a node field holds, or names why not', () => {
    const unlisted = new Set<string>();
    const used = new Set<string>();

    for (const testCase of getCases()) {
      for (const node of loaderNodes(testCase)) {
        const recordFields = recordFieldsFor(node, testCase.mainKey);

        for (const [field, value] of Object.entries(node)) {
          const slot = `${node.type}.${field}`;

          if (!isModelIdentifier(value) || recordFields[field]) {
            continue;
          }

          if (slot in EXCLUDED) {
            used.add(slot);
          } else if (!(value.key === testCase.mainKey && isMainModelField(node, field))) {
            unlisted.add(slot);
          }
        }
      }
    }

    expect([...unlisted].sort(), 'model fields with no record key or exclusion').toEqual([]);
    expect(
      Object.keys(EXCLUDED).filter((slot) => !used.has(slot)),
      'stale EXCLUDED entries: no case holds the field'
    ).toEqual([]);
  });

  it('records every mapped component field as the identifier of its model, without its local path', () => {
    const recorded: unknown[] = [];
    const expected: unknown[] = [];
    let withPath = 0;

    for (const testCase of getCases()) {
      for (const node of loaderNodes(testCase)) {
        for (const [field, keys] of Object.entries(recordFieldsFor(node, testCase.mainKey))) {
          const value = node[field] as Record<string, unknown> | null | undefined;

          if (value === undefined || value === null) {
            continue;
          }

          withPath += 'path' in value ? 1 : 0;
          const identifier = Object.fromEntries(Object.entries(value).filter(([name]) => IDENTIFIER_FIELDS.has(name)));
          for (const key of keys) {
            recorded.push({ key, label: testCase.label, value: testCase.record[key] });
            expected.push({ key, label: testCase.label, value: identifier });
          }
        }
      }
    }

    expect(withPath, 'loader values with a local path').toBeGreaterThan(0);
    expect(recorded).toEqual(expected);
  });

  it('records the tile ControlNet an Upscale graph loads, so another pick changes the record', () => {
    // The nodes an architecture's tile control becomes, by the type its table names.
    const tileNodes = (graph: BackendGraphContract) =>
      Object.values(graph.nodes).filter(({ type }) => type === 'controlnet' || type === 'z_image_control');
    const record = (values: ReturnType<typeof valuesForCase>['values']) => {
      const compiled = compileUpscaleGraph(values, 'gallery', { useCpuNoise: true });

      return {
        loaded: tileNodes(compiled.backendGraph).map(({ control_model }) => control_model),
        recorded: recordOf(compiled, values).tile_controlnet,
      };
    };
    const tileCases = UPSCALE_CASES.filter((testCase) => record(valuesForCase(testCase).values).loaded.length > 0);

    // SDXL (two ControlNet nodes) and Z-Image (its own control node) cover both builders.
    expect(tileCases.map(({ label }) => label)).toEqual(expect.arrayContaining(['sdxl', 'z-image']));

    for (const testCase of tileCases) {
      const { values } = valuesForCase(testCase);
      const other = {
        ...values.tileControlnetModel!,
        key: `${values.tileControlnetModel!.key}-other`,
        name: `${values.tileControlnetModel!.name} other`,
      };
      const first = record(values);
      const second = record({ ...values, tileControlnetModel: other });

      // Every node of the control holds the one model the record names.
      expect(new Set(first.loaded.map((model) => JSON.stringify(model))), testCase.label).toEqual(
        new Set([JSON.stringify(first.recorded)])
      );
      expect(second.recorded, testCase.label).not.toEqual(first.recorded);
      expect(second.recorded, testCase.label).toMatchObject({ key: other.key });
    }
  });

  it('does not record a panel VAE the graph does not load', () => {
    const { model, settings } = satisfiedSettingsFor(
      'sdxl',
      generateGraphCases.find(({ base }) => base === 'sdxl')!.shape
    );
    const withVae = { ...settings, vae: { base: 'sd-1', key: 'sd-1-vae', name: 'SD 1.5 VAE', type: 'vae' as const } };
    const compiled = compileGenerateGraph(withVae, model, 'gallery', PROJECT_SETTINGS);

    expect(Object.values(compiled.backendGraph.nodes).some(({ type }) => type === 'vae_loader')).toBe(false);
    expect(recordOf(compiled, withVae)).not.toHaveProperty('vae');
  });
});
