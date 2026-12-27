import type { SelectValueChangeDetails } from '@chakra-ui/react';
import type { CanvasCoherenceMode, CanvasInfillMethod } from '@workbench/widgets/canvas/invoke/canvasCompositing';

import { createListCollection, Stack } from '@chakra-ui/react';
import { GenerationSettingsSection } from '@features/generation/components';
import { ColorPicker, Field, formatHexColor, parseHexColor, Select } from '@platform/ui';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { getCanvasEngine } from '@workbench/canvas-operations/api';
import {
  CANVAS_COHERENCE_EDGE_SIZE_MAX,
  CANVAS_COMPOSITING_KEYS,
  CANVAS_MASK_BLUR_MAX,
  DEFAULT_CANVAS_COMPOSITING,
  readCanvasCompositingSettings,
} from '@workbench/widgets/canvas/invoke/canvasCompositing';
import { useActiveProjectId, useWidgetValuesSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

const INFILL_METHODS: readonly CanvasInfillMethod[] = ['patchmatch', 'lama', 'cv2', 'color', 'tile'];
const COHERENCE_MODES: readonly CanvasCoherenceMode[] = ['Gaussian Blur', 'Box Blur', 'Staged'];

/** The section's fields besides the infill color, for its changed dot and its reset. */
const SHOWN_VALUE_KEYS = [
  'infillMethod',
  'coherenceMode',
  'coherenceEdgeSize',
  'coherenceMinDenoise',
  'maskBlur',
] as const satisfies readonly (keyof typeof CANVAS_COMPOSITING_KEYS)[];
const INFILL_COLOR_CHANNELS = ['r', 'g', 'b', 'a'] as const;

// Match full-width menus to the trigger width and start edge.
const SELECT_POSITIONING = { placement: 'bottom-start', sameWidth: true } as const;
/** The track covers the useful edge and blur sizes; typing reaches their full limits. */
const PIXEL_TRACK_MAX = 128;

const formatPx = (value: number): string => `${value}px`;
const formatDenoise = (value: number): string => value.toFixed(2);

export const GenerateCanvasCompositingSection = () => {
  const { t } = useTranslation();
  const { widgets } = useWorkbenchCommands();
  const projectId = useActiveProjectId();
  const values = useWidgetValuesSelector('canvas', (canvasValues) => canvasValues);
  const settings = useMemo(() => readCanvasCompositingSettings(values), [values]);

  const patch = useCallback(
    (partial: Record<string, unknown>) => {
      widgets.patchValues('canvas', partial);
    },
    [widgets]
  );

  const infillCollection = useMemo(
    () =>
      createListCollection({
        items: INFILL_METHODS.map((method) => ({
          label: t(`widgets.generate.compositingOptions.infillMethods.${method}`),
          value: method,
        })),
      }),
    [t]
  );

  const coherenceCollection = useMemo(
    () =>
      createListCollection({
        items: COHERENCE_MODES.map((mode) => ({
          label: t(`widgets.generate.compositingOptions.coherenceModes.${mode}`),
          value: mode,
        })),
      }),
    [t]
  );

  const infillValue = useMemo(() => [settings.infillMethod], [settings.infillMethod]);
  const coherenceValue = useMemo(() => [settings.coherenceMode], [settings.coherenceMode]);

  const handleInfillChange = useCallback(
    ({ value }: SelectValueChangeDetails) => {
      const method = value[0] as CanvasInfillMethod | undefined;
      if (method) {
        patch({ [CANVAS_COMPOSITING_KEYS.infillMethod]: method });
      }
    },
    [patch]
  );

  const handleCoherenceModeChange = useCallback(
    ({ value }: SelectValueChangeDetails) => {
      const mode = value[0] as CanvasCoherenceMode | undefined;
      if (mode) {
        patch({ [CANVAS_COMPOSITING_KEYS.coherenceMode]: mode });
      }
    },
    [patch]
  );

  const handleEdgeSizeChange = useCallback(
    (value: number) => patch({ [CANVAS_COMPOSITING_KEYS.coherenceEdgeSize]: value }),
    [patch]
  );

  const handleMinDenoiseChange = useCallback(
    (value: number) => patch({ [CANVAS_COMPOSITING_KEYS.coherenceMinDenoise]: value }),
    [patch]
  );

  const handleMaskBlurChange = useCallback(
    (value: number) => patch({ [CANVAS_COMPOSITING_KEYS.maskBlur]: value }),
    [patch]
  );

  const infillColor = formatHexColor(settings.infillColorValue, { alpha: true });

  const handleInfillColorChange = useCallback(
    (color: string) => {
      patch({ [CANVAS_COMPOSITING_KEYS.infillColorValue]: parseHexColor(color) });
    },
    [patch]
  );

  // The generate form outlives the canvas widget's engine lease, so the sampler peeks non-owningly at click time
  // instead of holding an engine alive.
  const handleSampleInfillColor = useCallback(
    () => getCanvasEngine(projectId)?.tools.requestColorSample() ?? Promise.resolve(null),
    [projectId]
  );

  const opt = (key: string) => t(`widgets.generate.compositingOptions.${key}`);

  const summary = useMemo(
    () => [t(`widgets.generate.compositingOptions.infillMethods.${settings.infillMethod}`), `${settings.maskBlur}px`],
    [settings.infillMethod, settings.maskBlur, t]
  );
  const defaults = DEFAULT_CANVAS_COMPOSITING;
  // The infill color counts only while color infill uses it.
  const isChanged =
    (settings.infillMethod === 'color' &&
      INFILL_COLOR_CHANNELS.some(
        (channel) => settings.infillColorValue[channel] !== defaults.infillColorValue[channel]
      )) ||
    SHOWN_VALUE_KEYS.some((key) => settings[key] !== defaults[key]);
  const resetToDefaults = useCallback(
    () =>
      patch({
        ...Object.fromEntries(
          SHOWN_VALUE_KEYS.map((key) => [CANVAS_COMPOSITING_KEYS[key], DEFAULT_CANVAS_COMPOSITING[key]])
        ),
        [CANVAS_COMPOSITING_KEYS.infillColorValue]: { ...DEFAULT_CANVAS_COMPOSITING.infillColorValue },
      }),
    [patch]
  );

  return (
    <GenerationSettingsSection
      defaultOpen={false}
      isChanged={isChanged}
      label={t('widgets.generate.compositing')}
      sectionId="canvas-fill"
      summary={summary}
      onReset={resetToDefaults}
    >
      <Stack gap="2.5">
        <Field label={opt('infillMethod')} labelPlacement="inside">
          <Select
            aria-label={opt('infillMethod')}
            collection={infillCollection}
            positioning={SELECT_POSITIONING}
            value={infillValue}
            valueText={opt(`infillMethods.${settings.infillMethod}`)}
            onValueChange={handleInfillChange}
          />
        </Field>
        {settings.infillMethod === 'color' ? (
          <Field label={opt('infillColorValue')}>
            <ColorPicker
              aria-label={opt('infillColorValue')}
              value={infillColor}
              withAlpha
              onSampleColor={handleSampleInfillColor}
              onValueChange={handleInfillColorChange}
            />
          </Field>
        ) : null}
        <Field label={opt('coherenceMode')} labelPlacement="inside">
          <Select
            aria-label={opt('coherenceMode')}
            collection={coherenceCollection}
            positioning={SELECT_POSITIONING}
            value={coherenceValue}
            valueText={opt(`coherenceModes.${settings.coherenceMode}`)}
            onValueChange={handleCoherenceModeChange}
          />
        </Field>
        <ScrubberField
          defaultValue={defaults.coherenceEdgeSize}
          formatValue={formatPx}
          inputMax={CANVAS_COHERENCE_EDGE_SIZE_MAX}
          label={opt('coherenceEdgeSize')}
          max={PIXEL_TRACK_MAX}
          min={0}
          step={1}
          value={settings.coherenceEdgeSize}
          onChange={handleEdgeSizeChange}
        />
        <ScrubberField
          defaultValue={defaults.coherenceMinDenoise}
          formatValue={formatDenoise}
          label={opt('coherenceMinDenoise')}
          max={1}
          min={0}
          step={0.01}
          value={settings.coherenceMinDenoise}
          onChange={handleMinDenoiseChange}
        />
        <ScrubberField
          defaultValue={defaults.maskBlur}
          formatValue={formatPx}
          inputMax={CANVAS_MASK_BLUR_MAX}
          label={opt('maskBlur')}
          max={PIXEL_TRACK_MAX}
          min={0}
          step={1}
          value={settings.maskBlur}
          onChange={handleMaskBlurChange}
        />
      </Stack>
    </GenerationSettingsSection>
  );
};
