/** Canvas render size: frame, model-optimal or custom, with the result resized back to the frame. */

import type { SelectValueChangeDetails } from '@chakra-ui/react';
import type { CanvasScaleMethod, CanvasScalingSettings, PidMode } from '@features/generation/contracts';
import type { CanvasRenderSizeProps } from '@features/generation/react';
import type { Project } from '@workbench/projectContracts';

import { Box, createListCollection, Stack, Text } from '@chakra-ui/react';
import { resolveCanvasProcessingSize } from '@features/generation/canvasProcessingSize';
import {
  clampDimension,
  getDimensionSliderMax,
  getGenerationDimensions,
  isGenerateModelConfig,
} from '@features/generation/settings';
import {
  getArchitectureCapabilitiesSnapshot,
  subscribeArchitectureCapabilities,
} from '@features/models/architecturesStore';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { Field, Select, Tooltip } from '@platform/ui';
import { ScrubberField } from '@platform/ui/ScrubberField';
import {
  CANVAS_SCALE_METHODS,
  CANVAS_SCALING_KEYS,
  readCanvasScaling,
  readLockedAspectRatio,
} from '@workbench/widgets/canvas/invoke/canvasScaling';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { useCallback, useId, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

const SELECT_POSITIONING = { placement: 'bottom-start', sameWidth: true } as const;

const selectScaling = (project: Project): CanvasScalingSettings =>
  readCanvasScaling(getProjectWidgetValues(project, 'canvas'));

/** Other canvas values (denoising, compositing, colours) change often and must not re-render the Size section. */
const scalingEqual = (a: CanvasScalingSettings, b: CanvasScalingSettings): boolean =>
  a.method === b.method && a.width === b.width && a.height === b.height;

const readSize = (value: unknown): number | null =>
  typeof value === 'number' && Number.isFinite(value) ? value : null;

/** Use the stored model and PiD mode as compileCanvasGraph does, so the displayed size follows the same policy. */
const selectProcessingContext = (project: Project) => {
  const generate = getProjectWidgetValues(project, 'generate') as {
    height?: unknown;
    model?: unknown;
    pidMode?: PidMode;
    width?: unknown;
  };
  return {
    bbox: project.canvas.document.bbox,
    committedFrame: { height: readSize(generate.height), width: readSize(generate.width) },
    lockedRatio: readLockedAspectRatio(generate),
    model: isGenerateModelConfig(generate.model) ? generate.model : null,
    pidMode: generate.pidMode ?? 'off',
  };
};

type ProcessingContext = ReturnType<typeof selectProcessingContext>;

const processingContextEqual = (a: ProcessingContext, b: ProcessingContext): boolean =>
  a.bbox.width === b.bbox.width &&
  a.bbox.height === b.bbox.height &&
  a.committedFrame.width === b.committedFrame.width &&
  a.committedFrame.height === b.committedFrame.height &&
  a.lockedRatio === b.lockedRatio &&
  a.model === b.model &&
  a.pidMode === b.pidMode;

export const GenerateCanvasRenderSize = ({ children, frame }: CanvasRenderSizeProps) => {
  const { t } = useTranslation();
  const { widgets } = useWorkbenchCommands();
  const scaling = useActiveProjectSelector(selectScaling, scalingEqual);
  const context = useActiveProjectSelector(selectProcessingContext, processingContextEqual);
  // The committed frame resolves from the exact bbox, as the compiler does; a resize the Size section has not committed
  // yet resolves from the size it shows, so the preview follows a drag.
  const isFrameCommitted =
    (context.committedFrame.width === null || context.committedFrame.width === frame.width) &&
    (context.committedFrame.height === null || context.committedFrame.height === frame.height);
  const sourceWidth = isFrameCommitted ? context.bbox.width : frame.width;
  const sourceHeight = isFrameCommitted ? context.bbox.height : frame.height;
  // Read policy inside the capability selector so arrival replaces fallback grid/area despite compiler memoization.
  const { dimensions, processingSize } = useExternalStoreSelector(
    subscribeArchitectureCapabilities,
    getArchitectureCapabilitiesSnapshot,
    useCallback(() => {
      const { model } = context;
      return {
        dimensions: getGenerationDimensions(model ?? undefined, context.pidMode),
        processingSize: model
          ? resolveCanvasProcessingSize(model, context.pidMode, { height: sourceHeight, width: sourceWidth }, scaling)
          : null,
      };
    }, [context, scaling, sourceHeight, sourceWidth])
  );

  const methodLabel = useCallback(
    (method: CanvasScaleMethod) => t(`widgets.generate.renderSize.methods.${method}`),
    [t]
  );
  const patch = useCallback((partial: Record<string, unknown>) => widgets.patchValues('canvas', partial), [widgets]);

  const methodCollection = useMemo(
    () =>
      createListCollection({
        items: CANVAS_SCALE_METHODS.map((method) => ({ label: methodLabel(method), value: method })),
      }),
    [methodLabel]
  );
  const methodValue = useMemo(() => [scaling.method], [scaling.method]);
  const handleMethodChange = useCallback(
    ({ value }: SelectValueChangeDetails) => {
      const method = value[0] as CanvasScaleMethod | undefined;
      if (!method) {
        return;
      }
      // Custom starts from the size the frame renders at today, so both sides are pinned and a later frame resize
      // cannot move one of them.
      const seed =
        method === 'manual' && processingSize
          ? {
              [CANVAS_SCALING_KEYS.height]: scaling.height ?? processingSize.height,
              [CANVAS_SCALING_KEYS.width]: scaling.width ?? processingSize.width,
            }
          : {};
      patch({ ...seed, [CANVAS_SCALING_KEYS.method]: method });
    },
    [patch, processingSize, scaling.height, scaling.width]
  );
  const snap = useCallback(
    (value: number) => clampDimension(value, dimensions.grid, dimensions.max),
    [dimensions.grid, dimensions.max]
  );
  const { lockedRatio } = context;
  // A locked ratio derives the other side from the snapped one, as the frame's own width and height do.
  const handleWidthChange = useCallback(
    (value: number) => {
      const width = snap(value);
      patch({
        [CANVAS_SCALING_KEYS.width]: width,
        ...(lockedRatio === null ? {} : { [CANVAS_SCALING_KEYS.height]: snap(width / lockedRatio) }),
      });
    },
    [lockedRatio, patch, snap]
  );
  const handleHeightChange = useCallback(
    (value: number) => {
      const height = snap(value);
      patch({
        [CANVAS_SCALING_KEYS.height]: height,
        ...(lockedRatio === null ? {} : { [CANVAS_SCALING_KEYS.width]: snap(height * lockedRatio) }),
      });
    },
    [lockedRatio, patch, snap]
  );

  const sideField = (label: string, value: number, onChange: (value: number) => void) => (
    <ScrubberField
      inputMax={dimensions.max}
      label={label}
      max={getDimensionSliderMax(dimensions)}
      min={dimensions.min}
      step={dimensions.grid}
      value={value}
      onChange={onChange}
    />
  );

  const label = t('widgets.generate.renderSize.label');
  // The tooltip's trigger is the wrapper, so the select points at an always-present copy of the tip itself.
  const descriptionId = useId();
  const triggerProps = useMemo(() => ({ 'aria-describedby': descriptionId }), [descriptionId]);
  const description = t('widgets.generate.renderSize.description');
  const controls = (
    <Stack gap="2" minW="0">
      {/* The legacy name for this setting lives in the tooltip, so people who knew it can still find it. */}
      <Tooltip content={description} placement="top">
        <Box minW="0">
          <Text id={descriptionId} srOnly>
            {description}
          </Text>
          <Field label={label} labelPlacement="inside">
            <Select
              collection={methodCollection}
              positioning={SELECT_POSITIONING}
              triggerProps={triggerProps}
              value={methodValue}
              valueText={methodLabel(scaling.method)}
              onValueChange={handleMethodChange}
            />
          </Field>
        </Box>
      </Tooltip>
      {scaling.method === 'manual' ? (
        <>
          {sideField(t('widgets.generate.renderSize.width'), scaling.width ?? context.bbox.width, handleWidthChange)}
          {sideField(
            t('widgets.generate.renderSize.height'),
            scaling.height ?? context.bbox.height,
            handleHeightChange
          )}
        </>
      ) : null}
    </Stack>
  );

  return children({ controls, size: processingSize });
};
