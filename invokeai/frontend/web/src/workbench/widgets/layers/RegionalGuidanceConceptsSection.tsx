import type { GenerateLora } from '@features/generation/contracts';
import type { ModelConfig, ModelTaxonomyType } from '@features/models';
import type { CanvasRegionalGuidanceLayerContract, RegionalGuidanceLoraBorder } from '@workbench/canvas-engine/api';
import type { CanvasStructuralEngine } from '@workbench/widgets/layers/layerOps';

import { Stack, Text } from '@chakra-ui/react';
import {
  addConcept,
  ConceptList,
  type ConceptModelPort,
  ConceptRow,
  type ConceptUpdate,
  type DraftCommitResult,
  removeConcept,
  updateConcept,
} from '@features/generation/components';
import { DEFAULT_REGIONAL_LORA_BORDER, getRegionalLoraLoader, toModelIdentifier } from '@features/generation/graph';
import { isLoraCompatibleWithModel, isLoraModelConfig } from '@features/generation/settings';
import {
  getModelBaseColorPalette,
  getModelBaseLabel,
  getModelImageUrl,
  useModelsSelector,
  useOpenModelInManager,
} from '@features/models';
import { ModelSelect } from '@features/models/react';
import { Field, FieldLabel } from '@platform/ui/Field';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { getContributingRegionalLoras, resolveRegionalLoras } from '@workbench/canvasGenerationInputs';
import {
  baselineConfig,
  type CanvasPreparedEngine,
  type PreparedCommitOutcome,
  usePreparedCommit,
  useStructuralPreview,
} from '@workbench/widgets/canvas/useStructuralCommit';
import { useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { useSelectedMainModel } from './useSelectedMainModel';

const LORA_MODEL_TYPES: readonly ModelTaxonomyType[] = ['lora'];

type Engine = (CanvasStructuralEngine & CanvasPreparedEngine) | null;

/** A locked layer keeps refusing; a running gesture or a busy engine does not. */
const toDraftResult = ({ status }: PreparedCommitOutcome): DraftCommitResult => {
  switch (status) {
    case 'committed':
    case 'unchanged':
      return;
    case 'busy':
    case 'gesture-active':
    case 'not-ready':
    case 'over-budget':
    case 'stale':
      return 'retry';
    default:
      return 'revert';
  }
};

const formatPercent = (value: number): string => `${value}%`;

/** One side of the region's border pair, shown in percent and recorded once per gesture. */
const BorderField = ({
  engine,
  layer,
  side,
}: {
  engine: Engine;
  layer: CanvasRegionalGuidanceLayerContract;
  side: keyof RegionalGuidanceLoraBorder;
}) => {
  const { t } = useTranslation();
  const { commit: commitPrepared, preview: previewStructural } = useStructuralPreview(engine);
  const label = t(`widgets.layers.regionalGuidance.${side}`);

  const configWith = useCallback(
    (border: RegionalGuidanceLoraBorder | undefined, percent: number) =>
      ({
        layerType: 'regional_guidance',
        loraBorder: { ...(border ?? DEFAULT_REGIONAL_LORA_BORDER), [side]: percent / 100 },
      }) as const,
    [side]
  );
  const liveLayer = useCallback(() => {
    const live = engine?.document.model()?.getLayer(layer.id);
    return live?.type === 'regional_guidance' ? live : null;
  }, [engine, layer.id]);

  const handleChange = useCallback(
    (percent: number) => {
      const live = liveLayer();
      if (live) {
        previewStructural({
          config: configWith(live.loraBorder, percent),
          id: layer.id,
          type: 'updateCanvasLayerConfig',
        });
      }
    },
    [configWith, layer.id, liveLayer, previewStructural]
  );
  const handleChangeEnd = useCallback(
    (percent: number) => {
      commitPrepared(label, (model, baseline) => {
        const live = model.getLayer(layer.id);
        if (live?.type !== 'regional_guidance') {
          return { ids: [layer.id], status: 'missing' };
        }
        const config = configWith(live.loraBorder, percent);
        return model.prepare({ before: baselineConfig(baseline, config), config, id: layer.id, type: 'patch-config' });
      });
    },
    [commitPrepared, configWith, label, layer.id]
  );

  return (
    <ScrubberField
      defaultValue={Math.round(DEFAULT_REGIONAL_LORA_BORDER[side] * 100)}
      disabled={!engine}
      formatValue={formatPercent}
      helpText={t(`widgets.layers.regionalGuidance.${side}Help`)}
      label={label}
      max={100}
      min={0}
      step={1}
      value={Math.round((layer.loraBorder ?? DEFAULT_REGIONAL_LORA_BORDER)[side] * 100)}
      onChange={handleChange}
      onChangeEnd={handleChangeEnd}
    />
  );
};

/** The LoRAs that act only inside this region's mask. */
export const RegionalGuidanceConceptsSection = ({
  engine,
  layer,
}: {
  engine: Engine;
  layer: CanvasRegionalGuidanceLayerContract;
}) => {
  const { t } = useTranslation();
  const model = useSelectedMainModel();
  const projectId = useActiveProjectSelector((project) => project.id);
  const models = useModelsSelector((snapshot) => snapshot.models);
  const catalogStatus = useModelsSelector((snapshot) => snapshot.status);
  const openInModelManager = useOpenModelInManager();
  const commitPrepared = usePreparedCommit(engine);
  const loras = useMemo(() => resolveRegionalLoras(layer.loras ?? [], models), [layer.loras, models]);
  const supportsLoras = model !== null && getRegionalLoraLoader(model.base, model.variant) !== null;

  const conceptModels = useMemo<ConceptModelPort>(
    () => ({
      getBaseColorPalette: getModelBaseColorPalette,
      getBaseLabel: getModelBaseLabel,
      getImageUrl: getModelImageUrl,
      openInModelManager: openInModelManager ?? undefined,
    }),
    [openInModelManager]
  );

  // Edits the list the layer holds at commit time, so a debounced weight never reverts an edit made in between.
  const commitLoras = useCallback(
    (edit: (loras: GenerateLora[]) => GenerateLora[]): DraftCommitResult => {
      const outcome = commitPrepared(t('widgets.layers.regionalGuidance.concepts'), (documentModel) => {
        const live = documentModel.getLayer(layer.id);
        // A weight flushed as its deleted layer's rows unmount has nothing left to edit.
        if (live?.type !== 'regional_guidance') {
          return { status: 'unchanged' };
        }
        const stored = live.loras ?? [];
        const current = resolveRegionalLoras(stored, models);
        const edited = edit(current);
        if (edited === current) {
          return { status: 'unchanged' };
        }
        const next = edited.map(({ isEnabled, model: lora, weight }) => {
          const kept = stored[current.findIndex((entry) => entry.model.key === lora.key)];
          return { isEnabled, model: kept?.model ?? toModelIdentifier({ ...lora }), weight };
        });
        return documentModel.prepare({
          config: { layerType: 'regional_guidance', loras: next.length > 0 ? next : null },
          id: layer.id,
          type: 'patch-config',
        });
      });
      return toDraftResult(outcome);
    },
    [commitPrepared, layer.id, models, t]
  );

  // Keyed on the selected keys alone, so a weight change keeps the picker's catalog memos.
  const selectedKeyList = loras.map((lora) => lora.model.key).join('\n');
  const selectedKeys = useMemo(() => new Set(selectedKeyList ? selectedKeyList.split('\n') : []), [selectedKeyList]);
  const filter = useCallback(
    (candidate: ModelConfig) =>
      Boolean(model && isLoraModelConfig(candidate) && isLoraCompatibleWithModel(candidate, model)),
    [model]
  );
  const addLora = useCallback(
    (candidate: ModelConfig | null) => {
      if (isLoraModelConfig(candidate)) {
        commitLoras((current) => addConcept(current, candidate, model));
      }
    },
    [commitLoras, model]
  );
  const updateLora = useCallback(
    (key: string, update: ConceptUpdate) => commitLoras((current) => updateConcept(current, key, update)),
    [commitLoras]
  );
  const removeLora = useCallback((key: string) => commitLoras((current) => removeConcept(current, key)), [commitLoras]);

  const isIgnored = model !== null && !supportsLoras;
  if (isIgnored && loras.length === 0) {
    return null;
  }

  const rows =
    loras.length > 0 ? (
      <ConceptList label={t('widgets.layers.regionalGuidance.concepts')} projectId={projectId}>
        {loras.map((lora) => (
          <ConceptRow
            key={lora.model.key}
            isCompatible={supportsLoras && isLoraCompatibleWithModel(lora.model, model)}
            isInstalled={catalogStatus !== 'loaded' || models.some((entry) => entry.key === lora.model.key)}
            lora={lora}
            models={conceptModels}
            onRemove={removeLora}
            onUpdate={updateLora}
          />
        ))}
      </ConceptList>
    ) : null;

  if (isIgnored) {
    return (
      <Stack gap="2">
        <FieldLabel>{t('widgets.layers.regionalGuidance.concepts')}</FieldLabel>
        <Text color="fg.muted" fontSize="xs">
          {t('widgets.layers.regionalGuidance.conceptsUnsupported')}
        </Text>
        {rows}
      </Stack>
    );
  }

  const help = !model
    ? t('widgets.generate.selectMainModelBeforeConcepts')
    : [
        t('widgets.layers.regionalGuidance.conceptsHelp'),
        !layer.positivePrompt && getContributingRegionalLoras(loras, model).length > 0
          ? t('widgets.layers.regionalGuidance.conceptsMainPrompt')
          : null,
      ]
        .filter(Boolean)
        .join(' ');

  return (
    <Stack gap="2">
      <Field helpText={help} label={t('widgets.layers.regionalGuidance.concepts')}>
        <ModelSelect
          disabled={!engine}
          excludeKeys={selectedKeys}
          filter={filter}
          modelTypes={LORA_MODEL_TYPES}
          placeholder={model ? t('widgets.generate.searchCompatibleConcepts') : t('widgets.generate.selectModelFirst')}
          relatedTo={model?.key ?? null}
          scopeLabel={t('models.scopeConcepts')}
          value={null}
          onChange={addLora}
        />
      </Field>
      {rows}
      {model?.base === 'z-image' && rows ? (
        <>
          <BorderField engine={engine} layer={layer} side="transition" />
          <BorderField engine={engine} layer={layer} side="separation" />
        </>
      ) : null}
    </Stack>
  );
};
