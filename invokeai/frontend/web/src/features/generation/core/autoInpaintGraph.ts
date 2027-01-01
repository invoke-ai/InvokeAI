/**
 * Appends Auto inpaint to a finished Generate graph. Per rule: detect, cut each hit out at the model's own size, redraw
 * it with the family's image-to-image pass and paste it back, each hit onto the result of the one before.
 */

import { isSam3Detector } from '@features/models/objectDetectors';
import { areJsonValuesStructurallyEqual } from '@platform/core/json';
import { SEED_MAX } from '@platform/core/seed';

import type { BackendGraphContract, BackendInvocationContract, GenerationProjectSettings } from './contracts';
import type { FamilyPipeline, FamilyPipelineInput } from './familyGraph';
import type { AutoInpaintRule, GenerateModelConfig, GenerateSettings, MainModelConfig } from './types';

import { getAutoInpaintRulePrompt, MAX_AUTO_INPAINT_MAX_OBJECTS, supportsAutoInpaint } from './autoInpaint';
import { getGenerationDimensions } from './baseGenerationPolicies';
import { addDenoiseMask, canvasDenoisingStart, DEFAULT_CANVAS_COHERENCE } from './canvas/inpaintDenoise';
import { addEdge, addNode, getRecordedVaePrecision, renameNode, toModelIdentifier } from './graphBuilder';
import { clampDimension } from './settings';

/** The image from before the redraws. It is a result of the run only where the user keeps it. */
export const AUTO_INPAINT_ORIGINAL_NODE_ID = 'auto_inpaint_original';

/** How far each cut-out reaches over the object's own size. */
const REGION_CONTEXT = 2;
/** Width of the soft seam in pixels at render size. */
const REGION_EDGE = 32;
const SEGMENT_MODEL = 'segment-anything-2-large';
const SEED_RANGE = SEED_MAX + 1;
/** Keeps the seeds of different rules' hits apart. */
const RULE_SEED_OFFSET = MAX_AUTO_INPAINT_MAX_OBJECTS;

/** The main graph's nodes the redraw passes fill in through the queue batch, which no other node may stand for. */
const BATCH_NODE_IDS = ['positive_prompt', 'negative_prompt', 'seed'] as const;

interface Source {
  node: BackendInvocationContract;
  field: string;
}

const isSameValue = (left: unknown, right: unknown): boolean => areJsonValuesStructurallyEqual(left, right);

// A loader's Vision Tower reads reference images, which a redraw has none of: with or without it, it loads the same.
const getInputs = ({
  id: _id,
  is_intermediate: _isIntermediate,
  qwen3_vl_vision_tower_model: _visionTower,
  use_cache: _useCache,
  ...inputs
}: BackendInvocationContract) => inputs;

/**
 * The node of `graph` that already computes what `node` with these inputs would, else `node` added under `id`. Loaders,
 * encoders and conditioning the passes have in common with the main generation then run once.
 */
const addShared = (
  graph: BackendGraphContract,
  node: BackendInvocationContract,
  id: string,
  inputs: readonly { field: string; source: Source }[]
): BackendInvocationContract => {
  const signature = (edges: readonly { field: string; nodeId: string; sourceField: string }[]) =>
    [...edges].sort((left, right) => left.field.localeCompare(right.field));
  const wanted = signature(
    inputs.map(({ field, source }) => ({ field, nodeId: source.node.id, sourceField: source.field }))
  );
  const existing = Object.values(graph.nodes).find(
    (candidate) =>
      !(BATCH_NODE_IDS as readonly string[]).includes(candidate.id) &&
      isSameValue(getInputs(candidate), getInputs(node)) &&
      isSameValue(
        signature(
          graph.edges
            .filter((edge) => edge.destination.node_id === candidate.id)
            .map((edge) => ({
              field: edge.destination.field,
              nodeId: edge.source.node_id,
              sourceField: edge.source.field,
            }))
        ),
        wanted
      )
  );

  if (existing) {
    return existing;
  }

  const added = addNode(graph, { ...node, id });

  for (const { field, source } of inputs) {
    addEdge(graph, source.node, source.field, added, field);
  }

  return added;
};

/** Moves a pass into `graph`: `substitutes` replace its prompt and seed nodes, everything else is shared or added. */
const mergePass = (
  graph: BackendGraphContract,
  pass: BackendGraphContract,
  prefix: string,
  substitutes: ReadonlyMap<string, Source>
): ReadonlyMap<string, BackendInvocationContract> => {
  const merged = new Map<string, BackendInvocationContract>();
  const visit = (id: string): BackendInvocationContract => {
    const done = merged.get(id);

    if (done) {
      return done;
    }

    const inputs = pass.edges
      .filter((edge) => edge.destination.node_id === id)
      .map((edge) => ({
        field: edge.destination.field,
        source: substitutes.get(edge.source.node_id) ?? {
          field: edge.source.field,
          node: visit(edge.source.node_id),
        },
      }));
    const node = addShared(graph, pass.nodes[id]!, `${prefix}${id}`, inputs);
    merged.set(id, node);

    return node;
  };

  for (const id of Object.keys(pass.nodes)) {
    if (!substitutes.has(id)) {
      visit(id);
    }
  }

  return merged;
};

interface AutoInpaintContext {
  buildPipeline: (input: FamilyPipelineInput) => FamilyPipeline;
  graph: BackendGraphContract;
  model: MainModelConfig;
  outputIsIntermediate: boolean;
  projectSettings: GenerationProjectSettings;
  settings: GenerateSettings;
}

/** One rule's nodes, reading `image` and returning the image with every hit redrawn. */
const addRule = (
  { buildPipeline, graph, model, projectSettings, settings }: AutoInpaintContext,
  rule: AutoInpaintRule,
  ruleIndex: number,
  image: Source
): Source => {
  const prefix = `auto_inpaint_${ruleIndex + 1}_`;
  const add = (node: { type: string; [key: string]: unknown }, id: string) =>
    addNode(graph, { ...node, id: `${prefix}${id}` });
  const connect = (source: Source, destination: BackendInvocationContract, field: string) =>
    addEdge(graph, source.node, source.field, destination, field);
  const { grid, max, optimal } = getGenerationDimensions(model);
  const side = clampDimension(optimal, grid, max);
  const detector = rule.detector!;
  const prompt = getAutoInpaintRulePrompt(rule);

  const detect = add(
    {
      labels: detector.labels === null ? rule.text.trim() : rule.labels.join(', '),
      max_objects: rule.maxObjects,
      model: toModelIdentifier({ ...detector }),
      score_threshold: rule.scoreThreshold,
      separate_masks: true,
      type: 'detect_objects',
    },
    'detect'
  );
  connect(image, detect, 'image');
  let masks = detect;

  // SAM 3's masks are outlines already.
  if (rule.outline && !isSam3Detector(detector)) {
    masks = add(
      {
        apply_polygon_refinement: true,
        mask_filter: 'all',
        model: SEGMENT_MODEL,
        separate_masks: true,
        type: 'segment_anything',
      },
      'segment'
    );
    connect(image, masks, 'image');
    connect({ field: 'bounding_boxes', node: detect }, masks, 'bounding_boxes');
  }

  const regions = add({ context: REGION_CONTEXT, height: side, type: 'inpaint_regions', width: side }, 'regions');
  connect(image, regions, 'image');
  connect({ field: 'masks', node: masks }, regions, 'masks');
  connect({ field: 'bounding_boxes', node: detect }, regions, 'bounding_boxes');

  const initialState = add({ key: 'image', type: 'state_set' }, 'state_init');
  connect(image, initialState, 'value');
  const loop = add({ type: 'for' }, 'for');
  const loopReturn = add({ type: 'for_return' }, 'for_return');
  connect({ field: 'regions', node: regions }, loop, 'collection');
  connect({ field: 'state', node: initialState }, loop, 'state');
  addEdge(graph, loop, 'loop_linkage', loopReturn, 'loop_linkage').type = 'loop_linkage';

  const current = add({ key: 'image', type: 'state_get' }, 'state_get');
  connect({ field: 'state', node: loop }, current, 'state');
  const crop = add({ edge: REGION_EDGE, height: side, type: 'crop_inpaint_region', width: side }, 'crop');
  connect({ field: 'value', node: current }, crop, 'image');
  connect({ field: 'item', node: loop }, crop, 'region');

  // Seed per hit: the run's seed, moved on per rule and per hit.
  // Hits count from 1: the run's own seed would add the main image's noise again and redraw it nearly unchanged.
  const ruleSeed = add({ b: ruleIndex * RULE_SEED_OFFSET + 1, type: 'add' }, 'rule_seed');
  connect({ field: 'value', node: graph.nodes.seed! }, ruleSeed, 'a');
  const hitSeed = add({ type: 'add' }, 'hit_seed');
  connect({ field: 'value', node: ruleSeed }, hitSeed, 'a');
  connect({ field: 'index', node: loop }, hitSeed, 'b');
  const seed = add({ b: SEED_RANGE, operation: 'MOD', type: 'integer_math' }, 'seed');
  connect({ field: 'value', node: hitSeed }, seed, 'a');

  const pass = buildPipeline({
    denoiseSize: { height: side, width: side },
    denoisingStart: canvasDenoisingStart(model, rule.strength),
    model,
    multiDiffusion: null,
    output: { id: 'painted', isIntermediate: true },
    settings,
    useCpuNoise: projectSettings.useCpuNoise,
    vaeTileSize: null,
  });
  const positivePrompt: Source =
    prompt.source === 'main'
      ? // MOSS-Image encodes what its layout compiler makes of the prompt; reading that shares the main encoding.
        { field: 'value', node: graph.nodes.layout_prompt ?? graph.nodes.positive_prompt! }
      : prompt.source === 'hitClass'
        ? { field: 'label', node: crop }
        : {
            field: 'value',
            node: addShared(graph, { id: '', type: 'string', value: prompt.text }, `${prefix}prompt`, []),
          };
  const substitutes = new Map<string, Source>([
    ['positive_prompt', positivePrompt],
    ['seed', { field: 'value', node: seed }],
    ...(pass.graph.nodes.negative_prompt
      ? [['negative_prompt', { field: 'value', node: graph.nodes.negative_prompt! }] as const]
      : []),
  ]);
  const merged = mergePass(graph, pass.graph, prefix, substitutes);
  // Its seed depends on this rule's loop, so the denoise is never shared and the edges below reach no other node.
  const denoise = merged.get(pass.denoise.id)!;
  const { encodeType, fp32, unet, vae } = pass.latents!;
  const latents = {
    encodeType,
    fp32,
    unet: unet && { field: unet.field, node: merged.get(unet.node.id)! },
    vae: { field: vae.field, node: merged.get(vae.node.id)! },
  };
  const encode = add({ ...(fp32 === undefined ? {} : { fp32 }), type: encodeType }, 'encode');
  connect({ field: 'image', node: crop }, encode, 'image');
  connect(latents.vae, encode, 'vae');
  connect({ field: 'latents', node: encode }, denoise, 'latents');
  addDenoiseMask(graph, {
    coherence: DEFAULT_CANVAS_COHERENCE,
    denoise,
    id: `${prefix}gradient_mask`,
    image: { field: 'image', node: crop },
    latents,
    mask: { field: 'mask', node: crop },
  });

  const paste = add({ edge: REGION_EDGE, type: 'paste_inpaint_region' }, 'paste');
  connect({ field: 'value', node: current }, paste, 'image');
  connect({ field: 'image', node: merged.get(pass.output.id)! }, paste, 'painted');
  connect({ field: 'item', node: loop }, paste, 'region');
  const nextState = add({ key: 'image', type: 'state_set' }, 'state_next');
  connect({ field: 'state', node: loop }, nextState, 'state');
  connect({ field: 'image', node: paste }, nextState, 'value');
  connect({ field: 'state', node: nextState }, loopReturn, 'state');
  const result = add({ key: 'image', type: 'state_get' }, 'state_end');
  connect({ field: 'final_state', node: loop }, result, 'state');

  return { field: 'value', node: result };
};

/** A rule as the finished image records it. */
const toRecordedRule = (rule: AutoInpaintRule) => {
  const detector = rule.detector!;

  return {
    detector: toModelIdentifier({ ...detector }),
    ...(detector.labels === null ? { text: rule.text } : { labels: [...rule.labels] }),
    max_objects: rule.maxObjects,
    outline: rule.outline,
    prompt: rule.prompt.trim(),
    score_threshold: rule.scoreThreshold,
    strength: rule.strength,
    use_main_prompt: rule.useMainPrompt,
  };
};

/**
 * Leaves the graph as it is unless Auto inpaint is on and the model can run it. Otherwise the family's image becomes
 * `auto_inpaint_original`, and `canvas_output` is the redrawn image, recorded with the rules and a link to it.
 */
export const addAutoInpaint = (context: Omit<AutoInpaintContext, 'model'> & { model: GenerateModelConfig }): void => {
  const { graph, model, outputIsIntermediate, projectSettings, settings } = context;

  if (!settings.autoInpaintEnabled || !supportsAutoInpaint(model) || settings.autoInpaintRules.length === 0) {
    return;
  }

  const record = Object.values(graph.nodes).find((node) => node.type === 'core_metadata')!;
  const filters = [
    ...(projectSettings.useNsfwChecker ? ['img_nsfw'] : []),
    ...(projectSettings.useWatermark ? ['img_watermark'] : []),
  ];
  const decode = renameNode(
    graph,
    'canvas_output',
    filters.length ? 'auto_inpaint_unfiltered' : AUTO_INPAINT_ORIGINAL_NODE_ID
  );
  let original = decode;

  // The link must not reach an unfiltered image, while the redraws read the decode so no filter applies twice.
  filters.forEach((type, index) => {
    original.is_intermediate = true;
    const filtered = addNode(graph, {
      id: index === filters.length - 1 ? AUTO_INPAINT_ORIGINAL_NODE_ID : `auto_inpaint_original_${type}`,
      type,
      use_cache: false,
    });
    addEdge(graph, original, 'image', filtered, 'image');
    original = filtered;
  });
  original.is_intermediate = outputIsIntermediate || !settings.autoInpaintSaveOriginal;

  for (const edge of graph.edges) {
    if (edge.destination.node_id === decode.id && edge.destination.field === 'metadata') {
      edge.destination.node_id = original.id;
    }
  }

  const rules = settings.autoInpaintRules;
  const image = rules.reduce<Source>(
    (current, rule, index) => addRule({ ...context, model: model as MainModelConfig }, rule, index, current),
    { field: 'image', node: decode }
  );
  const result = addNode(graph, {
    id: 'canvas_output',
    is_intermediate: outputIsIntermediate,
    type: 'save_image',
    use_cache: false,
  });
  addEdge(graph, image.node, image.field, result, 'image');

  const finishedRecord = addNode(graph, {
    ...record,
    // The redraws encode and decode with the VAE, also where the original's decode used none.
    ...getRecordedVaePrecision(graph),
    auto_inpaint: rules.map(toRecordedRule),
    id: 'auto_inpaint_metadata',
  });

  for (const edge of graph.edges.filter((candidate) => candidate.destination.node_id === record.id)) {
    addEdge(graph, graph.nodes[edge.source.node_id]!, edge.source.field, finishedRecord, edge.destination.field);
  }
  // Also makes the finished image wait for the original.
  addEdge(graph, original, 'image', finishedRecord, 'auto_inpaint_original_image');
  addEdge(graph, finishedRecord, 'metadata', result, 'metadata');
};
