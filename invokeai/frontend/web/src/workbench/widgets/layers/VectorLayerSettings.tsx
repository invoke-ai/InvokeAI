/* oxlint-disable react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop -- The point-in-time slider handlers capture each field's config key. */
import type { CanvasLayerContract } from '@workbench/canvas-engine/api';
import type { CanvasEngineHandle } from '@workbench/canvas-operations/react';

import { HStack, Stack, Text } from '@chakra-ui/react';
import { Button, IconButton, ToggleIconButton } from '@platform/ui/Button';
import { ColorPicker } from '@platform/ui/ColorPicker';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { Tooltip } from '@platform/ui/Tooltip';
import {
  DEFAULT_VECTOR_GUIDE_COLOR,
  DEFAULT_VECTOR_STROKE_WIDTH,
  resolveVectorTaperLength,
} from '@workbench/canvas-engine/api';
import { PropertyControlRow } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useColorSampler } from '@workbench/widgets/canvas/useColorSampler';
import {
  baselineConfig,
  useStructuralPreview,
  vectorTraceErrorKey,
} from '@workbench/widgets/canvas/useStructuralCommit';
import { EyeIcon, EyeOffIcon, PaintBucketIcon, SquareIcon } from 'lucide-react';
import { useCallback, useMemo, useState, useSyncExternalStore } from 'react';
import { useTranslation } from 'react-i18next';

type Engine = Pick<CanvasEngineHandle, 'document' | 'interaction' | 'layers' | 'tools'>;
const formatPixels = (value: number) => `${value}px`;
const formatPercent = (value: number) => `${value}%`;
const formatStrokeWidths = (value: number) => `${Number(value.toFixed(2))}×`;

/** Layer appearance lives here; point commands belong to the Spline tool form. */
export const VectorLayerSettings = ({
  engine,
  layer,
}: {
  engine: Engine | null;
  layer: Extract<CanvasLayerContract, { type: 'vector' }>;
}) => {
  const { t } = useTranslation();
  const { preview, commit } = useStructuralPreview(engine);
  const sampleColor = useColorSampler(engine);
  const color = layer.guideColor ?? DEFAULT_VECTOR_GUIDE_COLOR;
  const onChange = useCallback(
    (guideColor: string) => {
      preview({ type: 'updateCanvasLayerConfig', id: layer.id, config: { layerType: 'vector', guideColor } });
    },
    [preview, layer.id]
  );
  const onChangeEnd = useCallback(
    (guideColor: string) => {
      const config = { layerType: 'vector', guideColor } as const;
      commit(t('widgets.layers.vector.guideColor'), (model, baseline) => {
        if (model.document.selectedLayerId !== layer.id) {
          return { status: 'unchanged' };
        }
        return model.prepare({ id: layer.id, type: 'patch-config', config, before: baselineConfig(baseline, config) });
      });
    },
    [commit, layer.id, t]
  );
  const resetGuideColor = useCallback(() => onChangeEnd(DEFAULT_VECTOR_GUIDE_COLOR), [onChangeEnd]);
  return (
    <Stack gap="2">
      <Text color="fg.muted" fontSize="sm">
        {t('widgets.layers.summary.vectorPaths', { count: layer.paths.length })}
      </Text>
      <PropertyControlRow label={t('widgets.layers.vector.guideColor')}>
        <ColorPicker
          aria-label={t('widgets.layers.vector.guideColor')}
          disabled={!engine || layer.isLocked || !layer.isEnabled}
          value={color}
          onSampleColor={sampleColor}
          onValueChange={onChange}
          onValueChangeEnd={onChangeEnd}
        />
        <Button
          size="xs"
          variant="outline"
          disabled={!engine || layer.isLocked || !layer.isEnabled || color === DEFAULT_VECTOR_GUIDE_COLOR}
          onClick={resetGuideColor}
        >
          {t('widgets.layers.vector.reset')}
        </Button>
      </PropertyControlRow>
      {engine ? <VectorTraceSettings key={layer.id} engine={engine} layer={layer} /> : null}
    </Stack>
  );
};

const VectorTraceSettings = ({
  engine,
  layer,
}: {
  engine: Engine;
  layer: Extract<CanvasLayerContract, { type: 'vector' }>;
}) => {
  const { t } = useTranslation();
  const sampleColor = useColorSampler(engine);
  const [failure, setFailure] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const subscribeStrokePreview = useCallback(
    (listener: () => void) => engine.interaction.subscribe('vectorStrokePreviewLayerIds', listener),
    [engine]
  );
  const readStrokePreview = useCallback(
    () => engine.interaction.get('vectorStrokePreviewLayerIds').has(layer.id),
    [engine, layer.id]
  );
  const strokePreview = useSyncExternalStore(subscribeStrokePreview, readStrokePreview, readStrokePreview);
  const { preview, commit } = useStructuralPreview(engine);
  const toggleStrokePreview = useCallback(
    () => engine.layers.setVectorStrokePreview(layer.id, !readStrokePreview()),
    [engine, layer.id, readStrokePreview]
  );
  const taperMode = layer.traceTaperMode ?? (layer.traceTaperEnds ? 'all' : 'off');
  const taperEnabled = taperMode !== 'off';
  const {
    legacy: legacyLength,
    unit: taperLengthUnit,
    amount: taperLength,
  } = useMemo(() => resolveVectorTaperLength(layer), [layer]);
  const label = (key: string) => t(`widgets.layers.vector.${key}`);
  const commitSettings = useCallback(
    (patch: {
      traceTaperEnds?: boolean;
      traceTaperLengthUnit?: 'percent' | 'width';
      traceTaperMode?: 'off' | 'all' | 'marked';
      traceTaper?: number;
      traceTaperMinWidth?: number;
      fillColor?: string;
      strokeColor?: string;
      strokeWidth?: number;
      strokeOpacity?: number;
      fillEnabled?: boolean;
      strokeEnabled?: boolean;
    }) => {
      const config = { layerType: 'vector', ...patch } as const;
      commit(t('widgets.layers.vector.traceTitle'), (model, baseline) => {
        if (model.document.selectedLayerId !== layer.id) {
          return { status: 'unchanged' };
        }
        return model.prepare({ id: layer.id, type: 'patch-config', config, before: baselineConfig(baseline, config) });
      });
    },
    [commit, layer.id, t]
  );
  const previewFillColor = useCallback(
    (fillColor: string) =>
      preview({ type: 'updateCanvasLayerConfig', id: layer.id, config: { layerType: 'vector', fillColor } }),
    [preview, layer.id]
  );
  const commitFillColor = useCallback((fillColor: string) => commitSettings({ fillColor }), [commitSettings]);
  const commitFillEnabled = useCallback((fillEnabled: boolean) => commitSettings({ fillEnabled }), [commitSettings]);
  const commitStrokeEnabled = useCallback(
    (strokeEnabled: boolean) => commitSettings({ strokeEnabled }),
    [commitSettings]
  );
  const previewStrokeColor = useCallback(
    (strokeColor: string) =>
      preview({ type: 'updateCanvasLayerConfig', id: layer.id, config: { layerType: 'vector', strokeColor } }),
    [preview, layer.id]
  );
  const commitStrokeColor = useCallback((strokeColor: string) => commitSettings({ strokeColor }), [commitSettings]);
  const previewStrokeOpacity = useCallback(
    (strokeOpacity: number) =>
      preview({ type: 'updateCanvasLayerConfig', id: layer.id, config: { layerType: 'vector', strokeOpacity } }),
    [preview, layer.id]
  );
  const commitStrokeOpacity = useCallback(
    (strokeOpacity: number) => commitSettings({ strokeOpacity }),
    [commitSettings]
  );
  const clampStrokeWidth = useCallback(
    (value: number) => Math.round(Math.min(600, Math.max(1, Number.isFinite(value) ? value : layer.strokeWidth))),
    [layer.strokeWidth]
  );
  const previewStrokeWidth = useCallback(
    (value: number) =>
      preview({
        type: 'updateCanvasLayerConfig',
        id: layer.id,
        config: { layerType: 'vector', strokeWidth: clampStrokeWidth(value) },
      }),
    [preview, layer.id, clampStrokeWidth]
  );
  const commitStrokeWidth = useCallback(
    (value: number) => commitSettings({ strokeWidth: clampStrokeWidth(value) }),
    [commitSettings, clampStrokeWidth]
  );
  const commitTaperEnabled = useCallback(
    (traceTaperMode: string | null) => {
      if (traceTaperMode === 'off' || traceTaperMode === 'all' || traceTaperMode === 'marked') {
        commitSettings({
          traceTaperMode,
          ...(legacyLength && layer.traceTaperEnds === undefined && { traceTaperEnds: false }),
        });
      }
    },
    [commitSettings, layer.traceTaperEnds, legacyLength]
  );
  const trace = useCallback(async () => {
    if (running) {
      engine.layers.cancelVectorTrace();
      return;
    }
    setFailure(null);
    setRunning(true);
    try {
      setFailure(vectorTraceErrorKey(await engine.layers.traceFillVectorLayer(layer.id)));
    } finally {
      setRunning(false);
    }
  }, [running, engine, layer.id]);
  const onTrace = useCallback(() => {
    void trace();
  }, [trace]);
  const disabled = !layer.isEnabled || layer.isLocked;
  return (
    <Stack borderTopWidth="1px" borderColor="border.subtle" gap="2" mt="2" pt="3">
      <Text color="fg.muted" fontWeight="600">
        {t('widgets.properties.groups.appearance')}
      </Text>
      <PropertyControlRow label={t('widgets.canvas.toolOptions.shapeFill')}>
        <ColorPicker
          aria-label={label('fillColor')}
          disabled={disabled || !layer.fillEnabled}
          value={layer.fillColor ?? '#ffffff'}
          onSampleColor={sampleColor}
          onValueChange={previewFillColor}
          onValueChangeEnd={commitFillColor}
        />
        <ToggleIconButton
          checked={layer.fillEnabled ?? false}
          disabled={disabled}
          icon={PaintBucketIcon}
          label={t('widgets.canvas.toolOptions.shapeFill')}
          onCheckedChange={commitFillEnabled}
        />
      </PropertyControlRow>
      <PropertyControlRow label={t('widgets.canvas.toolOptions.shapeStroke')}>
        <HStack minW="0" gap="2">
          <ColorPicker
            aria-label={label('traceColor')}
            disabled={disabled || layer.strokeEnabled === false}
            value={layer.strokeColor}
            onSampleColor={sampleColor}
            onValueChange={previewStrokeColor}
            onValueChangeEnd={commitStrokeColor}
          />
          <ScrubberField
            label={label('strokeOpacity')}
            disabled={disabled || layer.strokeEnabled === false}
            value={layer.strokeOpacity ?? 100}
            min={0}
            max={100}
            step={1}
            defaultValue={100}
            formatValue={formatPercent}
            onChange={previewStrokeOpacity}
            onChangeEnd={commitStrokeOpacity}
          />
        </HStack>
        <HStack gap="0">
          <Tooltip content={label('strokePreview')}>
            <IconButton
              aria-label={label('strokePreview')}
              aria-pressed={strokePreview}
              color={strokePreview ? 'fg.muted' : 'fg.subtle'}
              disabled={disabled || layer.strokeEnabled === false}
              size="sm"
              variant="ghost"
              onClick={toggleStrokePreview}
            >
              {strokePreview ? <EyeIcon /> : <EyeOffIcon />}
            </IconButton>
          </Tooltip>
          <ToggleIconButton
            checked={layer.strokeEnabled ?? true}
            disabled={disabled}
            icon={SquareIcon}
            label={t('widgets.canvas.toolOptions.shapeStroke')}
            onCheckedChange={commitStrokeEnabled}
          />
        </HStack>
      </PropertyControlRow>
      <ScrubberField
        label={label('strokeWidth')}
        disabled={disabled || layer.strokeEnabled === false}
        value={layer.strokeWidth}
        min={1}
        max={600}
        step={1}
        defaultValue={DEFAULT_VECTOR_STROKE_WIDTH}
        formatValue={formatPixels}
        onChange={previewStrokeWidth}
        onChangeEnd={commitStrokeWidth}
      />
      <PropertyControlRow label={label('taper')}>
        <SegmentedControl
          ariaLabel={label('taper')}
          disabled={disabled || layer.strokeEnabled === false}
          value={taperMode}
          options={[
            { value: 'off', label: label('taperOff') },
            { value: 'all', label: label('taperEndsMode'), tooltip: label('taperEndsHint') },
            { value: 'marked', label: label('taperMarked'), tooltip: label('taperMarkedHint') },
          ]}
          onChange={commitTaperEnabled}
        />
      </PropertyControlRow>
      {(
        [
          { key: 'traceTaper', labelKey: 'taperLength', min: 0, defaultValue: 100 },
          { key: 'traceTaperMinWidth', labelKey: 'taperMinWidth', min: 0, defaultValue: 0 },
        ] as const
      ).map(({ key, labelKey, min, defaultValue }) => {
        const asMultiplier = key === 'traceTaper' && taperLengthUnit === 'width';
        const defaultAmount = asMultiplier ? 60 : defaultValue;
        const value = key === 'traceTaper' ? taperLength : (layer[key] ?? defaultAmount);
        const editMax = asMultiplier ? Math.max(100, value) : 100;
        const toDisplay = (amount: number) => (asMultiplier ? amount / 10 : amount);
        const toConfig = (next: number) => {
          const amount = asMultiplier ? next * 10 : next;
          return Math.round(Math.max(min, Math.min(editMax, Number.isFinite(amount) ? amount : value)));
        };
        return (
          <HStack key={key} w="full" gap="2">
            <ScrubberField
              flex="1"
              label={label(labelKey)}
              disabled={disabled || layer.strokeEnabled === false || !taperEnabled}
              value={toDisplay(value)}
              defaultValue={toDisplay(defaultAmount)}
              min={min}
              max={toDisplay(100)}
              inputMax={toDisplay(editMax)}
              step={asMultiplier ? 0.1 : 1}
              formatValue={asMultiplier ? formatStrokeWidths : formatPercent}
              onChange={(next) =>
                preview({
                  id: layer.id,
                  type: 'updateCanvasLayerConfig',
                  config: {
                    layerType: 'vector',
                    [key]: toConfig(next),
                    ...(key === 'traceTaper' && { traceTaperLengthUnit: taperLengthUnit }),
                  },
                })
              }
              onChangeEnd={(next) =>
                commitSettings({
                  [key]: toConfig(next),
                  ...(key === 'traceTaper' && { traceTaperLengthUnit: taperLengthUnit }),
                })
              }
            />
            {key === 'traceTaper' && (
              <HStack gap="0" flexShrink={0} role="group" aria-label={label('taperLengthUnit')}>
                {(['percent', 'width'] as const).map((unit) => {
                  const hint = label(unit === 'percent' ? 'taperLengthPercent' : 'taperLengthWidth');
                  const active = taperLengthUnit === unit;
                  return (
                    <Tooltip key={unit} content={hint}>
                      <Button
                        aria-label={hint}
                        aria-pressed={active}
                        disabled={disabled || layer.strokeEnabled === false || !taperEnabled}
                        size="xs"
                        variant={active ? 'subtle' : 'outline'}
                        onClick={() => {
                          if (!active) {
                            commitSettings({
                              traceTaperLengthUnit: unit,
                              ...(legacyLength && {
                                traceTaper: Math.round(Math.min(100, taperLength)),
                              }),
                            });
                          }
                        }}
                      >
                        {unit === 'percent' ? '%' : '×'}
                      </Button>
                    </Tooltip>
                  );
                })}
              </HStack>
            )}
          </HStack>
        );
      })}
      <Button
        size="sm"
        disabled={
          !running &&
          (disabled ||
            !layer.paths.some(
              (path) =>
                (layer.strokeEnabled !== false && path.points.length >= 2) ||
                (layer.fillEnabled && path.points.length >= 2)
            ))
        }
        onClick={onTrace}
      >
        {running ? t('common.cancel') : label('traceFill')}
      </Button>
      {failure ? (
        <Text color="fg.error" fontSize="sm">
          {label(failure)}
        </Text>
      ) : null}
    </Stack>
  );
};
