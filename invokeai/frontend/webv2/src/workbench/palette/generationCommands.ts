import type {
  GenerateSettingCommandContext,
  GenerateSettingCommandId,
  GenerateSettingCommandResolution,
  GenerateSettingCommandState,
} from '@features/generation/commands';
import type { GeneratePresetRecord, PromptTemplateSnapshot } from '@features/generation/settings';
import type { TFunction } from 'i18next';

import {
  describeGenerateSettingCommands,
  getAddableConcepts,
  resolveAddConceptCommand,
  resolveGenerateSettingCommand,
} from '@features/generation/commands';
import { describeGenerationIssue, resolveGenerateWidgetValues } from '@features/generation/settings';
import { getModelBaseLabel } from '@features/models';

import type { PaletteArgumentCommand, PaletteEntry, PaletteStage } from './entries';

export interface GenerationCommandContext extends GenerateSettingCommandContext {
  projectId: string;
}

type GeneratePatch = Extract<GenerateSettingCommandResolution, { status: 'ready' }>['patch'];

/** A load the commands depend on; `retry` runs it again after an error. */
export interface GenerationCommandSource {
  status: 'error' | 'loaded' | 'loading';
  retry: () => void;
}

export interface GenerationCommandDeps {
  /** The values the rows describe. */
  context: GenerateSettingCommandContext;
  /** The model catalog `context.models` comes from. */
  catalog: GenerationCommandSource;
  /** A fresh read for a run, so a command never writes a patch resolved against older values. */
  readContext: () => GenerationCommandContext;
  /** Writes a change with its Undo notice. */
  commit: (change: { patch: GeneratePatch; projectId: string; title: string }) => void;
  /** Says why a run wrote nothing. */
  notifyInfo: (message: string) => void;
  presets: readonly GeneratePresetRecord[];
  applyPreset: (preset: GeneratePresetRecord) => void;
  /** Read only once the template command is reached: `load` starts the read. */
  templates: GenerationCommandSource & { items: readonly PromptTemplateSnapshot[]; load: () => void };
  applyTemplate: (template: PromptTemplateSnapshot) => void;
  t: TFunction;
}

type ValueCommandId = Exclude<GenerateSettingCommandId, 'scheduler'>;
type Problem = Exclude<GenerateSettingCommandResolution, { status: 'ready' }>;
type Ready = Extract<GenerateSettingCommandResolution, { status: 'ready' }>;

const GROUP = 'Generation';
const KEY = 'commandPalette.generation';
const VALUE_ALIASES: Record<ValueCommandId, readonly string[]> = {
  guidance: ['guidance', 'cfg'],
  seed: ['seed'],
  size: ['size'],
  steps: ['steps'],
};
const noop = () => undefined;

const formatSize = ({ height, width }: { height: number; width: number }) => `${width}×${height}`;
/** A fixed-size model's hint names this many sizes and counts the rest. */
const LISTED_FIXED_SIZES = 3;

const getModelName = (context: GenerateSettingCommandContext): string | null =>
  resolveGenerateWidgetValues({ models: context.models, storedValues: context.currentValues })?.values.model.name ??
  null;

const findState = (states: readonly GenerateSettingCommandState[], id: GenerateSettingCommandId) =>
  states.find((state) => state.id === id) ?? { id, reason: 'notReady' as const, status: 'unavailable' as const };

/** The wording that depends on the model the context resolves to. */
const createText = (context: GenerateSettingCommandContext, t: TFunction) => {
  const states = describeGenerateSettingCommands(context);
  const guidance = findState(states, 'guidance');
  const labels: Record<GenerateSettingCommandId, string> = {
    guidance:
      guidance.status !== 'available' || guidance.id !== 'guidance'
        ? t(`${KEY}.labels.guidance`)
        : guidance.label === 'ideogram4GuidanceScale'
          ? t('widgets.generate.ideogram4GuidanceScale')
          : guidance.label,
    scheduler: t(`${KEY}.labels.scheduler`),
    seed: t(`${KEY}.labels.seed`),
    size: t(`${KEY}.labels.size`),
    steps: t(`${KEY}.labels.steps`),
  };

  const describeValue = (state: GenerateSettingCommandState): string | undefined => {
    if (state.status !== 'available') {
      return undefined;
    }

    switch (state.id) {
      case 'steps':
      case 'guidance':
        return String(state.value);
      case 'size':
        return formatSize(state.value);
      case 'seed':
        return state.value.seedMode === 'random' ? t(`${KEY}.random`) : String(state.value.seed);
      case 'scheduler':
        return state.options.find((option) => option.value === state.value)?.label ?? state.value;
    }
  };

  const describeUnavailable = (id: GenerateSettingCommandId, reason: 'notReady' | 'notUsedByModel'): string =>
    reason === 'notReady'
      ? t(`${KEY}.unavailable.notReady`, { label: labels[id] })
      : t(`${KEY}.unavailable.notUsedByModel`, { label: labels[id], model: getModelName(context) ?? '' });

  /** What the command takes, with the model's range or size grid. */
  const describeHint = (id: GenerateSettingCommandId): string => {
    const state = findState(states, id);
    const label = labels[id];

    if (state.status !== 'available') {
      return describeUnavailable(id, state.reason);
    }

    switch (state.id) {
      case 'steps':
      case 'guidance':
        // Steps reach the backend's integer ceiling, which no one types; such a range reads as open-ended.
        return state.range.max >= Number.MAX_SAFE_INTEGER
          ? t(`${KEY}.hints.${state.id}`, { label, min: state.range.min })
          : t(`${KEY}.hints.${state.id}Range`, { label, max: state.range.max, min: state.range.min });
      case 'seed':
        return t(`${KEY}.hints.seed`, { max: state.range.max, min: state.range.min });
      case 'size':
        return state.constraints.kind === 'grid'
          ? t(`${KEY}.hints.sizeGrid`, {
              grid: state.constraints.grid,
              max: state.constraints.max,
              min: state.constraints.min,
            })
          : state.constraints.sizes.length > LISTED_FIXED_SIZES
            ? t(`${KEY}.hints.sizeFixedMore`, {
                count: state.constraints.sizes.length - LISTED_FIXED_SIZES,
                sizes: state.constraints.sizes.slice(0, LISTED_FIXED_SIZES).map(formatSize).join(', '),
              })
            : t(`${KEY}.hints.sizeFixed`, { sizes: state.constraints.sizes.map(formatSize).join(', ') });
      case 'scheduler':
        return t(`${KEY}.hints.scheduler`);
    }
  };

  const describeProblem = (problem: Problem): string =>
    problem.status === 'unavailable'
      ? describeUnavailable(problem.id, problem.reason)
      : problem.reason === 'createsIssue' && problem.issues[0]
        ? describeGenerationIssue(t, problem.issues[0])
        : describeHint(problem.id);

  /** The row offering a typed value, or the notice once it is applied. */
  const describeResult = (ready: Ready, kind: 'applied' | 'rows'): string => {
    switch (ready.id) {
      case 'steps':
        return t(`${KEY}.${kind}.steps`, { value: ready.value });
      case 'guidance':
        return t(`${KEY}.${kind}.guidance`, { label: labels.guidance, value: ready.value });
      case 'size':
        return t(`${KEY}.${kind}.size`, { value: formatSize(ready.value) });
      case 'seed':
        return ready.value.seedMode === 'random'
          ? t(`${KEY}.${kind}.randomSeed`)
          : t(`${KEY}.${kind}.seed`, { value: ready.value.seed });
      case 'scheduler':
        // Picked from a list, never typed: only the notice exists.
        return t(`${KEY}.applied.scheduler`, { value: ready.value.label });
    }
  };

  return { describeProblem, describeResult, describeUnavailable, describeValue, labels, states };
};

/**
 * The typed Generate commands: `> steps 30`, `> size 16:9`, `> add concept …`. Rows describe `deps.context`; a run
 * resolves again against `deps.readContext()` and reports a command that no longer applies instead of writing it.
 */
export const buildGenerationCommands = (deps: GenerationCommandDeps): PaletteArgumentCommand[] => {
  const { catalog, context, t, templates } = deps;
  const text = createText(context, t);
  const groupLabel = t('commandPalette.groups.generation');
  const base = { group: GROUP, groupLabel };
  // Values resolve only once the catalog is in; a failed load offers its retry wherever they would have shown.
  const catalogFailed = catalog.status === 'error';
  const modelsFailed = { emptyMessage: t(`${KEY}.modelsFailed`), retryEmpty: catalog.retry };

  const runSetting = (id: GenerateSettingCommandId, argument: string) => {
    const fresh = deps.readContext();
    const resolution = resolveGenerateSettingCommand(id, argument, fresh);
    const freshText = createText(fresh, t);

    if (resolution.status === 'ready') {
      deps.commit({
        patch: resolution.patch,
        projectId: fresh.projectId,
        title: freshText.describeResult(resolution, 'applied'),
      });
    } else {
      deps.notifyInfo(freshText.describeProblem(resolution));
    }
  };

  const valueCommand = (id: ValueCommandId): PaletteArgumentCommand => {
    const current = text.describeValue(findState(text.states, id));

    return {
      ...base,
      aliases: VALUE_ALIASES[id],
      id: `generation.${id}`,
      keywords: t(`${KEY}.keywords.${id}`),
      resolve: (argument): PaletteEntry => {
        const resolution = resolveGenerateSettingCommand(id, argument, context);
        const row = { ...base, id: `generation.${id}:value`, isPersistentRecent: false };

        if (resolution.status === 'unavailable' && resolution.reason === 'notReady' && catalogFailed) {
          return { ...row, keepOpen: true, run: catalog.retry, title: t(`${KEY}.modelsFailed`) };
        }

        if (resolution.status !== 'ready') {
          return { ...row, disabled: true, run: noop, title: text.describeProblem(resolution) };
        }

        return {
          ...row,
          run: () => runSetting(id, argument),
          subtitle:
            current === undefined
              ? undefined
              : t(resolution.adjusted ? `${KEY}.currentAdjusted` : `${KEY}.current`, { value: current }),
          title: text.describeResult(resolution, 'rows'),
        };
      },
      subtitle: current,
      title: t(`${KEY}.commands.${id}`, { label: text.labels[id] }),
    };
  };

  const pickerCommand = (
    id: string,
    aliases: readonly string[],
    stage: Omit<PaletteStage, 'closesOnApply'>,
    subtitle?: string
  ): PaletteArgumentCommand => ({
    ...base,
    aliases,
    id: `generation.${id}`,
    keywords: t(`${KEY}.keywords.${id}`),
    stage: { ...stage, closesOnApply: true },
    subtitle,
    title: t(`${KEY}.commands.${id}`),
  });

  const scheduler = findState(text.states, 'scheduler');
  // The applied template is a snapshot in the values, named without reading the template list.
  const currentTemplate = (context.currentValues as { promptTemplate?: { id?: unknown; name?: unknown } | null } | null)
    ?.promptTemplate;
  const currentTemplateName = typeof currentTemplate?.name === 'string' ? currentTemplate.name : undefined;
  const modelName = getModelName(context);
  const waitForCatalog = catalogFailed
    ? modelsFailed
    : catalog.status === 'loading'
      ? { emptyMessage: t(`${KEY}.empty.loading`) }
      : null;

  return [
    valueCommand('steps'),
    valueCommand('guidance'),
    valueCommand('size'),
    valueCommand('seed'),
    pickerCommand(
      'scheduler',
      ['scheduler', 'sampler'],
      {
        ...(scheduler.status === 'unavailable' && scheduler.reason === 'notReady' && catalogFailed
          ? modelsFailed
          : {
              emptyMessage:
                scheduler.status === 'unavailable'
                  ? text.describeUnavailable('scheduler', scheduler.reason)
                  : undefined,
            }),
        options:
          scheduler.status === 'available' && scheduler.id === 'scheduler'
            ? scheduler.options.map((option) => ({
                apply: () => runSetting('scheduler', option.value),
                id: option.value,
                isCurrent: option.value === scheduler.value,
                label: option.label,
                subtitle: option.value.toLowerCase() === option.label.toLowerCase() ? undefined : option.value,
              }))
            : [],
        title: t(`${KEY}.stages.scheduler`),
      },
      text.describeValue(scheduler)
    ),
    pickerCommand('addLora', ['add concept', 'add lora', 'concept', 'lora'], {
      ...(modelName === null
        ? (waitForCatalog ?? { emptyMessage: t(`${KEY}.empty.loading`) })
        : { emptyMessage: t(`${KEY}.empty.loras`, { model: modelName }) }),
      options: getAddableConcepts(context).map((lora) => ({
        apply: () => {
          const fresh = deps.readContext();
          const resolution = resolveAddConceptCommand(lora.key, fresh);

          if (resolution.status === 'ready') {
            deps.commit({
              patch: resolution.patch,
              projectId: fresh.projectId,
              title: t(`${KEY}.applied.lora`, { name: resolution.value.name }),
            });
          } else {
            deps.notifyInfo(t(`${KEY}.loraUnavailable`, { name: lora.name }));
          }
        },
        id: lora.key,
        isCurrent: false,
        label: lora.name,
        subtitle: getModelBaseLabel(lora.base),
      })),
      title: t(`${KEY}.stages.addLora`),
    }),
    // A preset names its model, so applying one waits for the catalog.
    pickerCommand('applyPreset', ['apply preset', 'preset'], {
      ...(waitForCatalog ?? { emptyMessage: t(`${KEY}.empty.presets`) }),
      options: (waitForCatalog ? [] : deps.presets).map((preset) => ({
        apply: () => deps.applyPreset(preset),
        id: preset.id,
        isCurrent: false,
        label: preset.label,
      })),
      title: t(`${KEY}.stages.applyPreset`),
    }),
    {
      ...pickerCommand(
        'applyTemplate',
        ['apply template', 'template'],
        {
          ...(templates.status === 'error'
            ? { emptyMessage: t(`${KEY}.templatesFailed`), retryEmpty: templates.retry }
            : templates.status === 'loading'
              ? { emptyMessage: t(`${KEY}.empty.templatesLoading`) }
              : { emptyMessage: t(`${KEY}.empty.templates`) }),
          options: (templates.status === 'loaded' ? templates.items : []).map((template) => ({
            apply: () => deps.applyTemplate(template),
            id: template.id,
            isCurrent: template.id === currentTemplate?.id,
            label: template.name,
          })),
          title: t(`${KEY}.stages.applyTemplate`),
        },
        currentTemplateName
      ),
      onReach: templates.load,
    },
  ];
};
