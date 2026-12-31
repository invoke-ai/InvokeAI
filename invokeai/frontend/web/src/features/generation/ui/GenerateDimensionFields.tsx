/* eslint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-jsx-as-prop */
import type { AspectRatioId, GenerateModelConfig, GenerateSettings, PidMode } from '@features/generation/core/types';

import { Box, HStack, Icon, Menu, Portal, Stack, Text } from '@chakra-ui/react';
import {
  formatAspectRatio,
  getLockedAspectRatioSettings,
  matchAspectRatio,
} from '@features/generation/core/aspectRatioPresets';
import { getDefaultGenerateSettings, getGenerationDimensions } from '@features/generation/core/baseGenerationPolicies';
import { resolveCanvasProcessingSize } from '@features/generation/core/canvas/canvasProcessingSize';
import { DEFAULT_MAX_DIMENSION, MIN_DIMENSION } from '@features/generation/core/dimensionLimits';
import {
  ASPECT_RATIO_MAP,
  calculateNewSize,
  clampDimension,
  deriveAspectRatioId,
  getActiveAspectRatio,
  isAspectRatioLocked,
  isGenerateModelConfig,
} from '@features/generation/core/settings';
import {
  getArchitectureCapabilitiesSnapshot,
  subscribeArchitectureCapabilities,
} from '@features/models/architecturesStore';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { IconButton } from '@platform/ui/Button';
import { MenuContent } from '@platform/ui/Menu';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { ArrowLeftRightIcon, CheckIcon, Link2Icon, LockIcon, RotateCcwIcon } from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { type GenerateDraft, pickGenerateSettings } from './generateDebounce';
import {
  CanvasSourceOnly,
  type GenerationQueueInsights,
  useGenerationQueueInsights,
  useGenerationUi,
  useIsCanvasSource,
} from './GenerationUiContext';
import { AspectRatioLockButton, AspectRatioPicker } from './shared/AspectRatioPicker';
import { ExternalSizeSelect } from './shared/ExternalSizeSelect';
import { GenerateCollapsibleSection } from './shared/GenerateCollapsibleSection';
import { GenerateFieldContextMenu } from './shared/GenerateFieldContextMenu';
import { GenerateIssueNotes } from './shared/GenerateIssues';
import {
  doesModelSetDefault,
  getDefaultSizePatch,
  getDefaultSource,
  getFieldResetLabel,
} from './shared/modelDefaultSettings';

interface GenerateDimensionFieldsProps {
  draft: GenerateDraft;
  projectId: string;
  selectedModel: GenerateModelConfig | undefined;
  onCommit: (patch: Partial<GenerateSettings>) => void;
  /** Applies a Reset size choice at once; on the canvas it resizes the frame around its centre. */
  onResetSize: (patch: Partial<GenerateSettings>) => void;
}

type Dimensions = Pick<GenerateSettings, 'height' | 'width'>;

/** A quarter of the size row, from the two field rows' height (64px) up to 88px. */
const PREVIEW_STAGE_WIDTH = 'clamp(64px, 25cqi, 88px)';
/** An 8px grip drawn inside a 16px target, so the corner is easy to catch without looking heavier. */
const SIZE_HANDLE_CSS = {
  '&::after': {
    bg: 'fg.muted',
    content: '""',
    inset: '4px',
    position: 'absolute',
    rounded: '1px',
    transitionDuration: 'var(--wb-motion-duration-fast)',
    transitionProperty: 'background-color',
  },
  '&:hover::after': { bg: 'fg' },
  '&:focus-visible': { outline: '2px solid', outlineColor: 'accent.solid', outlineOffset: '-2px' },
} as const;
/** The scrub range covers everyday sizes; typing still reaches the architecture's maximum. */
const DIMENSION_SLIDER_MAX = 2048;

/** An architecture that renders past the default cap gets a track reaching twice its native side, so its range stays usable. */
const getSliderMax = ({ grid, max, optimal }: { grid: number; max: number; optimal: number }): number =>
  max > DEFAULT_MAX_DIMENSION
    ? Math.min(max, Math.max(DIMENSION_SLIDER_MAX, Math.floor((optimal * 2) / grid) * grid))
    : DIMENSION_SLIDER_MAX;
/** Vertical gap between the width and height rows; the lock bracket's geometry assumes it. */
const DIMENSION_ROW_GAP = '2';

/** Geometry assumes 28px rows, an 8px row gap, a 4px column gap, and a 24px lock button. */
const LOCK_BRACKET_PATH = 'M0 14H12a4 4 0 0 1 4 4v28a4 4 0 0 1-4 4H0';
const LOCK_BRACKET_CSS = {
  alignItems: 'center',
  alignSelf: 'stretch',
  display: 'flex',
  flexShrink: 0,
  justifyContent: 'center',
  position: 'relative',
  w: '6',
  '& [data-part="bracket"]': {
    fill: 'none',
    h: '64px',
    insetInlineStart: '-4px',
    pointerEvents: 'none',
    position: 'absolute',
    stroke: 'border',
    strokeWidth: '1px',
    top: 0,
    transitionDuration: 'var(--wb-motion-duration-fast)',
    transitionProperty: 'stroke',
    w: '28px',
  },
  '&[data-locked] [data-part="bracket"]': { stroke: 'accent.solid' },
};
/** Same width as the lock column so the swap lines up under the lock. */
const SWAP_COLUMN_CSS = { display: 'flex', flexShrink: 0, justifyContent: 'center', w: '6' };
const PREVIEW_PAD_PX = 10;

const clampToRange = (value: number, max: number): number => Math.min(max, Math.max(MIN_DIMENSION, value));

const RESET_SIZE_MENU_POSITIONING = { placement: 'bottom-end' } as const;

interface ResetSizeChoice {
  value: string;
  label: string;
  size: Dimensions;
  /** Already applied: shown checked, and choosing it again changes nothing. */
  isCurrent: boolean;
  onSelect: () => void;
}

/**
 * The ratio row's Reset size menu; each choice shows the size it sets. The choices are radio items, so the applied one
 * stays reachable and reads as checked, and an open menu always has an item to land on. Two choices can set the same
 * size; the first of them is the checked one.
 */
const ResetSizeMenu = ({ choices }: { choices: readonly ResetSizeChoice[] }) => {
  const { t } = useTranslation();
  const ids = useTooltipTriggerIds();
  const label = t('widgets.generate.resetSize');
  const current = choices.find((choice) => choice.isCurrent)?.value ?? '';
  const onValueChange = ({ value }: { value: string }) => {
    const choice = choices.find((candidate) => candidate.value === value);
    if (choice && !choice.isCurrent) {
      choice.onSelect();
    }
  };

  return (
    <Menu.Root ids={ids} positioning={RESET_SIZE_MENU_POSITIONING}>
      <Menu.Trigger asChild>
        <Tooltip content={label} ids={ids}>
          <IconButton aria-label={label} variant="outline">
            <RotateCcwIcon />
          </IconButton>
        </Tooltip>
      </Menu.Trigger>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="0">
            <Menu.RadioItemGroup value={current} onValueChange={onValueChange}>
              {choices.map((choice) => (
                // The row draws its own check, so it drops the indent a radio item keeps for an indicator.
                <Menu.RadioItem key={choice.value} ps="2" value={choice.value}>
                  <HStack gap="2" minW="0" w="full">
                    <Icon
                      as={CheckIcon}
                      aria-hidden
                      boxSize="3.5"
                      color="fg"
                      flexShrink={0}
                      opacity={choice.value === current ? 1 : 0}
                    />
                    <Text flex="1" fontSize="md" truncate>
                      {choice.label}
                    </Text>
                    <Text color="fg.subtle" flexShrink={0} fontSize="sm" fontVariantNumeric="tabular-nums">
                      {`${choice.size.width}×${choice.size.height}`}
                    </Text>
                  </HStack>
                </Menu.RadioItem>
              ))}
            </Menu.RadioItemGroup>
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

/** Respect ratio lock during drag and snap to the grid on release; arrow keys move by one grid step. */
const SizePreview = ({
  current,
  grid,
  handleLabel,
  hasCanvasSize,
  isRatioConstrained,
  max,
  onCancelDrag,
  onDraft,
  onCommitDims,
  ratio,
  recommended,
}: {
  current: Dimensions;
  grid: number;
  handleLabel: string;
  hasCanvasSize: boolean;
  isRatioConstrained: boolean;
  max: number;
  /** A drag the browser or the user called off (touch scroll, Escape, lost capture) leaves the size as it was. */
  onCancelDrag: () => void;
  onDraft: (dims: Dimensions) => void;
  onCommitDims: (dims: Dimensions) => void;
  ratio: number;
  recommended: Dimensions;
}) => {
  const renderSize = useRenderSize({ hasCanvasSize, shown: current });
  const ghost = renderSize.isCanvasSize ? renderSize.size : recommended;
  const dragRef = useRef<{
    scale: number;
    startHeight: number;
    startWidth: number;
    startX: number;
    startY: number;
  } | null>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const maxSide = Math.max(current.width, current.height, ghost.width, ghost.height, 1);
  // Sides as fractions of the stage's padded inner box, whose pixel size CSS picks.
  const toStageSize = ({ height, width }: Dimensions) => ({
    height: `calc((100% - ${PREVIEW_PAD_PX * 2}px) * ${height / maxSide})`,
    width: `calc((100% - ${PREVIEW_PAD_PX * 2}px) * ${width / maxSide})`,
  });

  const snap = (dims: Dimensions): Dimensions => {
    const width = clampDimension(dims.width, grid, max);

    return {
      height:
        isRatioConstrained && ratio > 0
          ? clampDimension(width / ratio, grid, max)
          : clampDimension(dims.height, grid, max),
      width,
    };
  };

  // Centered resize doubles pointer displacement; freeze the drag-start scale to avoid feedback.
  const dimsFromPointer = (event: { clientX: number; clientY: number }): Dimensions | null => {
    const drag = dragRef.current;

    if (!drag) {
      return null;
    }

    const width = clampToRange(drag.startWidth + ((event.clientX - drag.startX) * 2) / drag.scale, max);
    const height =
      isRatioConstrained && ratio > 0
        ? clampToRange(width / ratio, max)
        : clampToRange(drag.startHeight + ((event.clientY - drag.startY) * 2) / drag.scale, max);

    return { height: Math.round(height), width: Math.round(width) };
  };

  const cancelDrag = () => {
    if (dragRef.current) {
      dragRef.current = null;
      onCancelDrag();
    }
  };

  const nudge = (dw: number, dh: number) => {
    onCommitDims(
      snap({
        height: clampToRange(current.height + dh * grid, max),
        width: clampToRange(current.width + dw * grid, max),
      })
    );
  };

  return (
    <Box
      ref={stageRef}
      aspectRatio="1/1"
      alignSelf="flex-start"
      borderColor="bg.emphasized"
      borderWidth={1}
      flexShrink="0"
      position="relative"
      rounded="sm"
      w={PREVIEW_STAGE_WIDTH}
    >
      <Box
        borderColor="border.muted"
        borderStyle="dashed"
        borderWidth="1px"
        left="50%"
        pointerEvents="none"
        position="absolute"
        style={toStageSize(ghost)}
        top="50%"
        transform="translate(-50%, -50%)"
      />
      <Box
        bg="bg.emphasized/40"
        borderColor="border.emphasized"
        borderWidth="1.5px"
        left="50%"
        position="absolute"
        rounded="2px"
        style={toStageSize(current)}
        top="50%"
        transform="translate(-50%, -50%)"
      >
        <Box
          aria-label={handleLabel}
          as="button"
          bottom="-8px"
          css={SIZE_HANDLE_CSS}
          cursor="nwse-resize"
          h="16px"
          position="absolute"
          right="-8px"
          rounded="2px"
          touchAction="none"
          w="16px"
          onKeyDown={(event) => {
            const nudges: Record<string, [number, number]> = {
              ArrowDown: [0, 1],
              ArrowLeft: [-1, 0],
              ArrowRight: [1, 0],
              ArrowUp: [0, -1],
            };
            const step = nudges[event.key];

            if (step) {
              event.preventDefault();
              nudge(step[0], step[1]);
            }
          }}
          onPointerDown={(event) => {
            event.preventDefault();

            try {
              event.currentTarget.setPointerCapture(event.pointerId);
            } catch {
              // An inactive pointer (a synthetic event) cannot be captured; the handle still sees its own events.
            }

            const stage = stageRef.current;

            if (!stage) {
              return;
            }

            dragRef.current = {
              scale: (stage.getBoundingClientRect().width - stage.clientLeft * 2 - PREVIEW_PAD_PX * 2) / maxSide,
              startHeight: current.height,
              startWidth: current.width,
              startX: event.clientX,
              startY: event.clientY,
            };
          }}
          onPointerMove={(event) => {
            const dims = dimsFromPointer(event);

            if (dims) {
              onDraft(dims);
            }
          }}
          onPointerUp={(event) => {
            const dims = dimsFromPointer(event);

            dragRef.current = null;

            if (dims) {
              onCommitDims(snap(dims));
            }
          }}
          // A released drag has already cleared `dragRef`; these only end one that never reached pointerup.
          onLostPointerCapture={cancelDrag}
          onPointerCancel={cancelDrag}
        />
      </Box>
    </Box>
  );
};

const selectIdentity = <T,>(value: T): T => value;
const selectSecondsPerRun = (insights: GenerationQueueInsights) => insights.secondsPerRun;

interface RenderSizeProps {
  /** False for a hosted provider: it is asked for the frame itself and buckets that to its own size table. */
  hasCanvasSize: boolean;
  shown: Dimensions;
}

const selectRenderSizeValues = ({ height, model, pidMode, width }: Record<string, unknown>) => ({
  height,
  model: isGenerateModelConfig(model) ? model : null,
  pidMode: (pidMode ?? 'off') as PidMode,
  width,
});

const selectNothing = () => null;
const subscribeToNothing = () => () => undefined;

/** The size a canvas run generates at before it is resized to the frame; null until a model is stored, or off `when`. */
const useCanvasRenderSize = (shown: Dimensions, when = true): Dimensions | null => {
  const { canvasFrame, generateValues } = useGenerationUi();
  const frame = useExternalStoreSelector(
    when ? canvasFrame.subscribe : subscribeToNothing,
    canvasFrame.getSnapshot,
    when ? selectIdentity : selectNothing
  );
  const values = useExternalStoreSelector(
    when ? generateValues.subscribe : subscribeToNothing,
    generateValues.getSnapshot,
    when ? selectRenderSizeValues : selectNothing
  );
  const isCommitted =
    (typeof values?.width !== 'number' || values.width === shown.width) &&
    (typeof values?.height !== 'number' || values.height === shown.height);
  // The compiler reads the exact frame, which the settings hold rounded; a resize still being dragged is only here.
  const source = isCommitted ? frame : shown;

  // Read in the capabilities selector, so their arrival replaces the fallback grid.
  return useExternalStoreSelector(
    when ? subscribeArchitectureCapabilities : subscribeToNothing,
    getArchitectureCapabilitiesSnapshot,
    () =>
      frame && source && values?.model
        ? resolveCanvasProcessingSize(
            values.model,
            values.pidMode,
            { height: source.height, width: source.width },
            frame.scaling
          )
        : null
  );
};

const useRenderSize = ({ hasCanvasSize, shown }: RenderSizeProps): { isCanvasSize: boolean; size: Dimensions } => {
  const isCanvasSize = useIsCanvasSource(hasCanvasSize);
  const canvasSize = useCanvasRenderSize(shown, isCanvasSize);

  return { isCanvasSize, size: canvasSize ?? shown };
};

/** Apart from the section, so a route change re-renders these alone. */
const CanvasRenderSizeField = ({ shown }: { shown: Dimensions }) => {
  const { CanvasRenderSizeControls } = useGenerationUi();

  return <CanvasRenderSizeControls size={useCanvasRenderSize(shown)} />;
};

const SizeSummary = ({ hasCanvasSize, shown }: RenderSizeProps) => {
  const { size } = useRenderSize({ hasCanvasSize, shown });
  const shownLabel = `${shown.width}×${shown.height}`;

  return size.width !== shown.width || size.height !== shown.height
    ? `${shownLabel} → ${size.width}×${size.height}`
    : shownLabel;
};

const SizeFooter = ({
  hasCanvasSize,
  placement,
  recommended,
  shown,
}: RenderSizeProps & { placement: 'besidePreview' | 'underRenderSize'; recommended: Dimensions }) => {
  const { t } = useTranslation();
  const secondsPerRun = useGenerationQueueInsights(selectSecondsPerRun);
  const { isCanvasSize, size } = useRenderSize({ hasCanvasSize, shown });

  if (isCanvasSize !== (placement === 'underRenderSize')) {
    return null;
  }

  const isResized = size.width !== shown.width || size.height !== shown.height;
  const isRecommended = size.width === recommended.width && size.height === recommended.height;

  return (
    <HStack gap="2" minH="5" mt="auto">
      <Text color="fg.muted" fontSize="xs">
        {isResized ? `${size.width}×${size.height} · ` : ''}
        {t('widgets.generate.megapixelsValue', { value: ((size.width * size.height) / 1_000_000).toFixed(2) })}
        {isRecommended ? ` · ${t('widgets.generate.sizeRecommended')}` : ''}
        {/* Grounded in this project's recent completed runs, never a guess. */}
        {secondsPerRun !== null
          ? ` · ${t('widgets.generate.secondsPerRun', { value: Math.round(secondsPerRun) })}`
          : ''}
      </Text>
    </HStack>
  );
};

const selectDimensionSettings = pickGenerateSettings([
  'aspectRatioId',
  'aspectRatioIsLocked',
  'aspectRatioValue',
  'externalImageSize',
  'height',
  'width',
]);

export const GenerateDimensionFields = ({
  draft,
  onCommit,
  onResetSize,
  projectId,
  selectedModel,
}: GenerateDimensionFieldsProps) => {
  const { i18n, t } = useTranslation();
  const { aspectRatioPresets, models } = useGenerationUi();
  const settings = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, selectDimensionSettings);
  const [draftDimensions, setDraftDimensions] = useState<Dimensions | null>(null);
  const modelDefaults = selectedModel ? getDefaultGenerateSettings(selectedModel) : null;
  const dimensions = getGenerationDimensions(selectedModel);
  const dimensionGrid = dimensions.grid;
  const dimensionMax = dimensions.max;
  const isRatioConstrained = isAspectRatioLocked(settings);
  const displayDimensions = draftDimensions ?? { height: settings.height, width: settings.width };
  const onCommitRef = useRef(onCommit);
  const pendingDimensionsRef = useRef<Dimensions | null>(null);
  const projectIdRef = useRef(projectId);
  const previousSettingsDimensionsRef = useRef<Dimensions>({ height: settings.height, width: settings.width });
  const dimensionRatio = displayDimensions.height > 0 ? displayDimensions.width / displayDimensions.height : 1;

  useEffect(() => {
    onCommitRef.current = onCommit;
  }, [onCommit]);

  const commitDimensions = useCallback((dimensions: Dimensions) => {
    pendingDimensionsRef.current = dimensions;
    onCommitRef.current(dimensions);
  }, []);

  useLayoutEffect(() => {
    if (projectIdRef.current === projectId) {
      return;
    }

    projectIdRef.current = projectId;
    pendingDimensionsRef.current = null;
    previousSettingsDimensionsRef.current = { height: settings.height, width: settings.width };
    setDraftDimensions(null);
  }, [projectId, settings.height, settings.width]);

  useEffect(() => {
    const previousSettingsDimensions = previousSettingsDimensionsRef.current;
    previousSettingsDimensionsRef.current = { height: settings.height, width: settings.width };

    if (!draftDimensions) {
      return;
    }

    if (settings.width === draftDimensions.width && settings.height === draftDimensions.height) {
      pendingDimensionsRef.current = null;
      // eslint-disable-next-line react/set-state-in-effect
      setDraftDimensions(null);
      return;
    }

    if (settings.width === previousSettingsDimensions.width && settings.height === previousSettingsDimensions.height) {
      return;
    }

    pendingDimensionsRef.current = null;
    setDraftDimensions(null);
  }, [draftDimensions, settings.height, settings.width]);

  const getNextDimensions = (key: 'height' | 'width', value: number, shouldSnap: boolean): Dimensions => {
    const nextValue = shouldSnap ? clampDimension(value, dimensionGrid, dimensionMax) : value;

    if (!isRatioConstrained) {
      return { ...displayDimensions, [key]: nextValue };
    }

    const ratio = getActiveAspectRatio({ aspectRatioValue: settings.aspectRatioValue, ...displayDimensions });

    return key === 'width'
      ? {
          height: shouldSnap ? clampDimension(nextValue / ratio, dimensionGrid, dimensionMax) : nextValue / ratio,
          width: nextValue,
        }
      : {
          height: nextValue,
          width: shouldSnap ? clampDimension(nextValue * ratio, dimensionGrid, dimensionMax) : nextValue * ratio,
        };
  };

  const commitDimension = (key: 'height' | 'width') => (value: number) => {
    const dimensions = getNextDimensions(key, value, true);

    setDraftDimensions(dimensions);
    commitDimensions(dimensions);
  };

  const commitSettings = (patch: Partial<GenerateSettings>) => {
    pendingDimensionsRef.current = null;
    setDraftDimensions(null);
    onCommit(patch);
  };

  // Any ratio keeps the current pixel count, as a built-in always has; Reset size is where the model's optimum lives.
  const applyAspectRatio = (ratio: number | null) => {
    if (ratio === null) {
      commitSettings({
        aspectRatioId: 'Free',
        aspectRatioIsLocked: false,
        aspectRatioValue: displayDimensions.height > 0 ? displayDimensions.width / displayDimensions.height : 1,
        ...displayDimensions,
      });
      return;
    }

    commitSettings({
      ...getLockedAspectRatioSettings(ratio),
      ...calculateNewSize(ratio, displayDimensions.width * displayDimensions.height, dimensionGrid, dimensionMax),
    });
  };

  // Presets imply a lock; free ratios capture the current ratio. Unlocking selects Free.
  const toggleLock = () => {
    if (isRatioConstrained) {
      commitSettings({
        aspectRatioId: 'Free',
        aspectRatioIsLocked: false,
        aspectRatioValue: dimensionRatio,
        ...displayDimensions,
      });
      return;
    }

    const id = deriveAspectRatioId(displayDimensions.width, displayDimensions.height);

    commitSettings({
      aspectRatioId: id,
      aspectRatioIsLocked: true,
      aspectRatioValue: id === 'Free' ? dimensionRatio : ASPECT_RATIO_MAP[id].ratio,
      ...displayDimensions,
    });
  };

  const swapDimensions = () => {
    const inverseId: AspectRatioId =
      settings.aspectRatioId === 'Free' ? 'Free' : ASPECT_RATIO_MAP[settings.aspectRatioId].inverseId;

    commitSettings({
      aspectRatioId: inverseId,
      aspectRatioValue: settings.aspectRatioValue > 0 ? 1 / settings.aspectRatioValue : 1,
      height: displayDimensions.width,
      width: displayDimensions.height,
    });
  };

  const resetSize = (patch: Partial<GenerateSettings>) => {
    pendingDimensionsRef.current = null;
    setDraftDimensions(null);
    onResetSize(patch);
  };

  const nativeSide = clampDimension(dimensions.optimal, dimensionGrid, dimensionMax);
  // The ratio the lock holds; a built-in's own value, so a drifted stored value cannot unmatch it.
  const lockedRatio = isRatioConstrained
    ? settings.aspectRatioId !== 'Free'
      ? ASPECT_RATIO_MAP[settings.aspectRatioId].ratio
      : getActiveAspectRatio({ aspectRatioValue: settings.aspectRatioValue, ...displayDimensions })
    : null;
  // The model's pixel budget reshaped to the ratio the section holds.
  const optimalSize = calculateNewSize(
    lockedRatio ?? dimensionRatio,
    dimensions.optimal * dimensions.optimal,
    dimensionGrid,
    dimensionMax
  );
  const isAtSize = (size: Dimensions) =>
    displayDimensions.width === size.width && displayDimensions.height === size.height;
  // A locked ratio by its saved name, built-in id or terms; an unlocked ratio is just whatever the size is now.
  const lockedMatch = lockedRatio === null ? null : matchAspectRatio(lockedRatio, aspectRatioPresets.presets);
  const optimalLabel =
    lockedRatio === null
      ? t('widgets.generate.resetSizeOptimalForCurrentRatio')
      : t('widgets.generate.resetSizeOptimalForRatio', {
          ratio:
            lockedMatch?.kind === 'preset'
              ? lockedMatch.preset.label
              : lockedMatch?.kind === 'builtin'
                ? lockedMatch.id
                : formatAspectRatio(lockedRatio, i18n.resolvedLanguage),
        });

  const resetToModelDefaults = () => {
    if (modelDefaults) {
      resetSize(getDefaultSizePatch(settings, modelDefaults));
    }
  };
  const modelSetsSize = selectedModel !== undefined && doesModelSetDefault(selectedModel, 'size');
  // Only a size the model sets itself is worth offering; otherwise its defaults are the native square.
  const modelDefaultSize =
    modelDefaults && modelSetsSize ? { height: modelDefaults.height, width: modelDefaults.width } : null;
  const baseLabel = selectedModel?.type === 'main' ? models.getBaseLabel(selectedModel.base) : null;
  const sizeSource = selectedModel ? getDefaultSource(selectedModel, ['size']) : 'base';
  // An external model's fallback size belongs to no base, so it is a plain default. One side set by the model takes the
  // other from the base.
  const sizeSectionResetLabel =
    sizeSource === 'model'
      ? t('widgets.generate.sectionMenu.resetSize')
      : baseLabel === null
        ? t('widgets.generate.sectionMenu.reset')
        : sizeSource === 'mixed'
          ? t('widgets.generate.sectionMenu.resetSizeMixed', { base: baseLabel })
          : t('widgets.generate.sectionMenu.resetSizeBase', { base: baseLabel });

  const resetSizeChoices: readonly ResetSizeChoice[] = [
    // First, as the choice most reached for. A square ratio's optimal size is the native square, which the square
    // choice below sets, so it is left out there.
    ...(optimalSize.width === nativeSide && optimalSize.height === nativeSide
      ? []
      : [
          {
            isCurrent: isAtSize(optimalSize),
            label: optimalLabel,
            onSelect: () => resetSize(optimalSize),
            size: optimalSize,
            value: 'optimal-for-ratio',
          },
        ]),
    ...(modelDefaultSize
      ? [
          {
            isCurrent: isAtSize(modelDefaultSize),
            label: t('widgets.generate.resetSizeModelDefaults'),
            onSelect: resetToModelDefaults,
            size: modelDefaultSize,
            value: 'model-defaults',
          },
        ]
      : []),
    {
      isCurrent:
        isAtSize({ height: nativeSide, width: nativeSide }) &&
        settings.aspectRatioId === '1:1' &&
        settings.aspectRatioIsLocked,
      label: t('widgets.generate.resetSizeSquareNative'),
      // The field set choosing the 1:1 preset writes.
      onSelect: () =>
        resetSize({
          aspectRatioId: '1:1',
          aspectRatioIsLocked: true,
          aspectRatioValue: 1,
          height: nativeSide,
          width: nativeSide,
        }),
      size: { height: nativeSide, width: nativeSide },
      value: 'square-native',
    },
  ];

  // The recommendation reshapes the model's pixel budget to the live aspect ratio.
  const recommendedDimensions = calculateNewSize(
    dimensionRatio,
    dimensions.optimal * dimensions.optimal,
    dimensionGrid,
    dimensionMax
  );
  const isAtModelDefaultSize =
    modelDefaults === null ||
    (displayDimensions.width === modelDefaults.width && displayDimensions.height === modelDefaults.height);

  // The optimal-side stop is scalar; recommended dimensions preserve the live ratio.
  const dimensionField = (key: 'height' | 'width') => (
    <ScrubberField
      defaultValue={modelDefaults?.[key]}
      hint={key}
      inputMax={dimensionMax}
      label={key === 'width' ? t('widgets.generate.width') : t('widgets.generate.height')}
      marks={[dimensions.optimal, recommendedDimensions[key]]}
      max={getSliderMax(dimensions)}
      min={MIN_DIMENSION}
      step={dimensionGrid}
      value={displayDimensions[key]}
      onChange={commitDimension(key)}
    />
  );

  const externalModel = selectedModel?.type === 'external_image_generator' ? selectedModel : null;
  const hasCanvasSize = externalModel === null;
  const isExternalOnCanvas = useIsCanvasSource(externalModel !== null);

  return (
    <GenerateCollapsibleSection
      label={t('widgets.generate.size')}
      summary={[
        <SizeSummary key="size" hasCanvasSize={hasCanvasSize} shown={displayDimensions} />,
        isRatioConstrained ? (
          <>
            <Icon as={LockIcon} aria-hidden boxSize="3" verticalAlign="-0.125em" />
            <Text as="span" srOnly>
              {t('widgets.generate.aspectRatioLocked')}
            </Text>
          </>
        ) : null,
      ]}
      defaultOpen
      isChanged={!isAtModelDefaultSize}
      sectionId="dimensions"
      resetLabel={sizeSectionResetLabel}
      onReset={modelDefaults ? resetToModelDefaults : undefined}
    >
      <Stack gap="2.5">
        <HStack alignItems="stretch" containerType="inline-size" gap="2">
          <Stack flex="1" gap="2" minW="0">
            {/* The lock binds width to height, so it sits between the two values it couples. */}
            <GenerateFieldContextMenu
              fieldLabel={t('widgets.generate.size')}
              copyValue={() => `${displayDimensions.width}x${displayDimensions.height}`}
              isAtDefault={isAtModelDefaultSize}
              resetLabel={getFieldResetLabel('size', selectedModel, models.getBaseLabel, t)}
              onReset={modelDefaults ? resetToModelDefaults : undefined}
            >
              <HStack alignItems="center" gap="1">
                <Stack flex="1" gap={DIMENSION_ROW_GAP} minW="0">
                  {dimensionField('width')}
                  {dimensionField('height')}
                </Stack>
                <Box css={LOCK_BRACKET_CSS} data-locked={isRatioConstrained ? '' : undefined}>
                  <svg aria-hidden="true" data-part="bracket" viewBox="0 0 28 64">
                    <path d={LOCK_BRACKET_PATH} />
                  </svg>
                  <AspectRatioLockButton isLocked={isRatioConstrained} size="sm" onToggle={toggleLock} />
                </Box>
              </HStack>
            </GenerateFieldContextMenu>
            <GenerateIssueNotes section="dimensions" />
            <CanvasSourceOnly>
              <Tooltip content={t('widgets.generate.linkedToCanvasFrameHelp')}>
                {/* Focusable so the help tooltip opens from the keyboard too; screen readers get it inline. */}
                <HStack color="fg.muted" focusVisibleRing="outside" gap="1" rounded="l1" tabIndex={0} w="fit-content">
                  <Icon as={Link2Icon} aria-hidden boxSize="3" />
                  <Text fontSize="xs">{t('widgets.generate.linkedToCanvasFrame')}</Text>
                  <Text srOnly>{t('widgets.generate.linkedToCanvasFrameHelp')}</Text>
                </HStack>
              </Tooltip>
            </CanvasSourceOnly>
            {externalModel ? (
              <ExternalSizeSelect
                isCanvasFrame={isExternalOnCanvas}
                model={externalModel}
                settings={{
                  externalImageSize: settings.externalImageSize,
                  height: displayDimensions.height,
                  width: displayDimensions.width,
                }}
                onCommit={commitSettings}
              />
            ) : null}
            <HStack alignItems="center" gap="1">
              <AspectRatioPicker
                currentSize={displayDimensions}
                getSizeForRatio={(ratio) =>
                  calculateNewSize(
                    ratio,
                    displayDimensions.width * displayDimensions.height,
                    dimensionGrid,
                    dimensionMax
                  )
                }
                lockedRatio={lockedRatio}
                presets={aspectRatioPresets}
                onChange={applyAspectRatio}
              />
              <ResetSizeMenu choices={resetSizeChoices} />
              <Box css={SWAP_COLUMN_CSS}>
                <Tooltip content={t('widgets.generate.swapWidthAndHeight')}>
                  <IconButton
                    aria-label={t('widgets.generate.swapWidthAndHeight')}
                    variant="outline"
                    onClick={swapDimensions}
                  >
                    <ArrowLeftRightIcon />
                  </IconButton>
                </Tooltip>
              </Box>
            </HStack>
            <SizeFooter
              hasCanvasSize={hasCanvasSize}
              placement="besidePreview"
              recommended={recommendedDimensions}
              shown={displayDimensions}
            />
          </Stack>
          <SizePreview
            current={displayDimensions}
            hasCanvasSize={hasCanvasSize}
            grid={dimensionGrid}
            max={dimensionMax}
            recommended={recommendedDimensions}
            handleLabel={t('widgets.generate.sizePreviewHandle')}
            isRatioConstrained={isRatioConstrained}
            ratio={
              isRatioConstrained
                ? getActiveAspectRatio({ aspectRatioValue: settings.aspectRatioValue, ...displayDimensions })
                : dimensionRatio
            }
            onCancelDrag={() => setDraftDimensions(null)}
            onCommitDims={(dims) => {
              setDraftDimensions(dims);
              commitDimensions(dims);
            }}
            onDraft={setDraftDimensions}
          />
        </HStack>
        {hasCanvasSize ? (
          <>
            <CanvasSourceOnly>
              <CanvasRenderSizeField shown={displayDimensions} />
            </CanvasSourceOnly>
            <SizeFooter
              hasCanvasSize
              placement="underRenderSize"
              recommended={recommendedDimensions}
              shown={displayDimensions}
            />
          </>
        ) : null}
      </Stack>
    </GenerateCollapsibleSection>
  );
};
