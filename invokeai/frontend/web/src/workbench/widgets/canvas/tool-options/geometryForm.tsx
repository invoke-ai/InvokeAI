import type { CanvasLayerContract, TransformOptions } from '@workbench/canvas-engine/api';
import type {
  ToolFormProps,
  ToolPropertyForm,
  ToolPropertyGroup,
} from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';

import { createListCollection, Flex, Text } from '@chakra-ui/react';
import { AspectRatioLockButton, AspectRatioPicker } from '@features/generation/components';
import { getLockedAspectRatioSettings } from '@features/generation/settings';
import { Button } from '@platform/ui/Button';
import { Select } from '@platform/ui/Select';
import { Tooltip } from '@platform/ui/Tooltip';
import { sharesGenerateFrameLock } from '@workbench/autoRoutePolicy';
import { bboxMinSize, lookupDocumentLeaf } from '@workbench/canvas-engine/api';
import { useAspectRatioPresets } from '@workbench/settings/aspectRatioPresets';
import { useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { getBboxSizeForRatio, resizeBboxAroundCentre } from '@workbench/widgets/canvas/bboxGrid';
import {
  useBboxAspectOverride,
  useCanvasDocumentEditingLocked,
  useCanvasHasFloatingSelection,
  usePendingTransformLayerId,
  useTransformOptions,
  useTransformSession,
} from '@workbench/widgets/canvas/engineStoreHooks';
import {
  ApplyCancelBar,
  FormNumberField,
  useNumberCommit,
} from '@workbench/widgets/canvas/tool-presentation/FormControls';
import { PropertyControlRow, PropertySwitchRow } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { usePickedTool } from '@workbench/widgets/canvas/tool-presentation/usePickedTool';
import { fitLayerTransformToBbox } from '@workbench/widgets/layers/layerOps';
import { useActiveProjectId, useActiveProjectSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { LayerTransformRows, layerPositionText, PositionFields, useLayerTransformEditor } from './layerTransformFields';
import { useBboxEditor } from './useBboxEditor';

/** Share geometry rows across frame, selected layer, and transform session to preserve X/Y DOM identity. */
const GeometryPositionSettings = ({ engine }: ToolFormProps) => {
  const pickedTool = usePickedTool(engine);
  const isFrame = pickedTool === 'bbox';
  // The move tool keeps its own undo verbiage; everything else is a transform edit.
  const layerEditor = useLayerTransformEditor(
    engine,
    pickedTool === 'move' ? 'widgets.canvas.toolOptions.movePosition' : undefined
  );
  const bboxEditor = useBboxEditor(engine);
  const { setPosition } = layerEditor;
  const onX = useCallback(
    (value: number) => (isFrame ? bboxEditor.setX(value) : setPosition('x', value)),
    [bboxEditor, isFrame, setPosition]
  );
  const onY = useCallback(
    (value: number) => (isFrame ? bboxEditor.setY(value) : setPosition('y', value)),
    [bboxEditor, isFrame, setPosition]
  );
  return (
    <PositionFields
      disabled={!isFrame && (layerEditor.transform === null || !layerEditor.editable)}
      showLabel={pickedTool === 'transform'}
      referencePoint={isFrame ? undefined : layerEditor.referencePoint}
      x={isFrame ? String(bboxEditor.bbox.x) : layerPositionText(layerEditor, 'x')}
      y={isFrame ? String(bboxEditor.bbox.y) : layerPositionText(layerEditor, 'y')}
      onReferencePointChange={layerEditor.setReferencePoint}
      onX={onX}
      onY={onY}
    />
  );
};

const RESAMPLE_MODES = createListCollection({
  items: [
    { label: 'Bilinear', value: 'bilinear' },
    { label: 'Bicubic', value: 'bicubic' },
    { label: 'Hamming', value: 'hamming' },
    { label: 'Lanczos', value: 'lanczos' },
  ],
});

/** Transform-tool options act on its existing preview session, never on the layer-properties write path. */
const TransformResamplingSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const session = useTransformSession(engine);
  const options = useTransformOptions(engine);
  const locked = useCanvasDocumentEditingLocked(engine);
  const hasFloat = useCanvasHasFloatingSelection(engine);
  const [error, setError] = useState<{ layerId: string; message: string } | null>(null);
  const selected = useActiveProjectSelector(
    (project): { layer: CanvasLayerContract; locked: boolean } | null => {
      const document = project.canvas.document;
      const leaf = document.selectedLayerId ? lookupDocumentLeaf(document, document.selectedLayerId) : null;
      return leaf ? { layer: leaf.layer, locked: leaf.effectiveLocked } : null;
    },
    (a, b) => a?.layer === b?.layer && a?.locked === b?.locked
  );
  const editable =
    !!session &&
    !!selected &&
    session.layerId === selected.layer.id &&
    !session.processing &&
    !selected.locked &&
    !locked &&
    !hasFloat;
  const pixelSource =
    selected &&
    (selected.layer.type === 'raster' || selected.layer.type === 'control') &&
    (selected.layer.source.type === 'image' || selected.layer.source.type === 'paint');
  const smoothingAvailable = editable && !!pixelSource;
  const fitCollection = useMemo(
    () =>
      createListCollection({
        items: [
          { label: t('widgets.transform.contain'), value: 'contain' },
          { label: t('widgets.transform.cover'), value: 'cover' },
          { label: t('widgets.transform.fill'), value: 'fill' },
        ],
      }),
    [t]
  );
  const resampleValue = useMemo(() => [options.resampleMode], [options.resampleMode]);
  const fitValue = useMemo(() => [options.fitMode], [options.fitMode]);
  const setSmoothing = useCallback(
    (smoothing: boolean) => engine.interaction.set('transformOptions', { ...options, smoothing }),
    [engine, options]
  );
  const setResampleMode = useCallback(
    ({ value }: { value: string[] }) => {
      if (value[0]) {
        engine.interaction.set('transformOptions', {
          ...options,
          resampleMode: value[0] as TransformOptions['resampleMode'],
        });
      }
    },
    [engine, options]
  );
  const setFitMode = useCallback(
    ({ value }: { value: string[] }) => {
      if (value[0]) {
        engine.interaction.set('transformOptions', { ...options, fitMode: value[0] as TransformOptions['fitMode'] });
      }
    },
    [engine, options]
  );
  const onFit = useCallback(() => {
    const document = engine.document.getDocument();
    if (!editable || !selected || !document || !session) {
      return;
    }
    const transform = fitLayerTransformToBbox(
      selected.layer,
      document.bbox,
      { ...document.bbox, width: document.width, height: document.height },
      options.fitMode
    );
    if (!transform) {
      setError({ layerId: selected.layer.id, message: t('widgets.canvas.structural.notReady') });
      return;
    }
    setError(null);
    engine.layers.updateTransformSession(transform);
  }, [editable, engine, options.fitMode, selected, session, t]);
  return (
    <>
      {error?.layerId === session?.layerId && error ? (
        <Text role="alert" color="fg.error">
          {error.message}
        </Text>
      ) : null}
      <PropertySwitchRow
        checked={options.smoothing}
        disabled={!smoothingAvailable}
        label={t('widgets.transform.smoothing')}
        onCheckedChange={setSmoothing}
      />
      <PropertyControlRow label={t('widgets.transform.resampleMode')} labelWidth="6rem">
        <Select
          aria-label={t('widgets.transform.resampleMode')}
          collection={RESAMPLE_MODES}
          disabled={!smoothingAvailable || !options.smoothing}
          gridColumn="2 / -1"
          value={resampleValue}
          onValueChange={setResampleMode}
        />
      </PropertyControlRow>
      <PropertyControlRow label={t('widgets.transform.fitMode')} labelWidth="6rem">
        <Flex gap="2" gridColumn="2 / -1" minW="0">
          <Select
            aria-label={t('widgets.transform.fitMode')}
            collection={fitCollection}
            disabled={!editable}
            flex="1"
            minW="0"
            value={fitValue}
            onValueChange={setFitMode}
          />
          <Button disabled={!editable} onClick={onFit}>
            {t('widgets.transform.fitToBbox')}
          </Button>
        </Flex>
      </PropertyControlRow>
      {options.smoothing ? (
        <Text color="fg.muted" fontSize="xs">
          {t('widgets.transform.smoothingHint')}
        </Text>
      ) : null}
    </>
  );
};

/** Frame size, aspect preset and lock; the lock is Generate's own while the canvas drives Generate. */
const FrameSizeSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const { canvas, generation } = useWorkbenchCommands();
  const aspectRatioPresets = useAspectRatioPresets();
  const projectId = useActiveProjectId();
  const invocation = useActiveProjectSelector((project) => project.invocation);
  const autoSwitch = useWorkbenchPreferenceSelector((preferences) => preferences.autoSwitchInvocationRoute);
  const isLinked = sharesGenerateFrameLock(invocation, autoSwitch);
  const drivesGenerate = invocation.sourceId === 'canvas';
  const { bbox, commitBbox, grid, options, setHeight, setWidth } = useBboxEditor(engine);
  const isAspectOverridden = useBboxAspectOverride(engine);
  const onWidth = useNumberCommit(setWidth);
  const onHeight = useNumberCommit(setHeight);
  const bboxRatio = bbox.height > 0 ? bbox.width / bbox.height : 1;
  // The lock's own ratio, not the frame's: a grid-snapped frame is only close to the ratio it holds.
  const lockedRatio = options.aspectLocked ? (options.aspectRatio > 0 ? options.aspectRatio : bboxRatio) : null;
  const currentSize = useMemo(() => ({ height: bbox.height, width: bbox.width }), [bbox.height, bbox.width]);

  /** Locks the Frame tool (and Generate, while linked) to `aspectRatio`, or unlocks; returns the ratio stored. */
  const applyLock = useCallback(
    (aspectRatio: number | null): number | null => {
      const locked = aspectRatio === null ? null : getLockedAspectRatioSettings(aspectRatio);
      if (isLinked) {
        if (!drivesGenerate) {
          // The lock is a frame edit: it hands Generate to the canvas as a drag does, so size and lock reconcile first.
          canvas.commitEdit(projectId, { kind: 'mutation', mutation: { bbox, type: 'setCanvasBbox' } });
        }
        // Generate's fields; the feed brings the lock back to the Frame tool.
        generation.patchSettings(
          locked ?? { aspectRatioId: 'Free', aspectRatioIsLocked: false, aspectRatioValue: bboxRatio }
        );
      }
      engine.interaction.set('bboxOptions', {
        aspectLocked: locked !== null,
        aspectRatio: locked?.aspectRatioValue ?? bboxRatio,
      });
      return locked?.aspectRatioValue ?? null;
    },
    [bbox, bboxRatio, canvas, drivesGenerate, engine, generation, isLinked, projectId]
  );

  // The size a ratio sets keeps the frame's pixel count on its grid, as choosing it in Generate does, without
  // Generate's maximum: the frame may be larger than any one generation.
  const getSizeForRatio = useCallback(
    (ratio: number) => getBboxSizeForRatio(bbox.width * bbox.height, ratio, grid, bboxMinSize(grid)),
    [bbox.height, bbox.width, grid]
  );

  const onAspectRatioChange = useCallback(
    (ratio: number | null) => {
      const locked = applyLock(ratio);
      if (locked !== null) {
        commitBbox(resizeBboxAroundCentre(bbox, getSizeForRatio(locked)));
      }
    },
    [applyLock, bbox, commitBbox, getSizeForRatio]
  );

  // Locking captures the frame's current ratio (a built-in's exact value when it matches one).
  const onLockToggle = useCallback(
    () => applyLock(options.aspectLocked ? null : bboxRatio),
    [applyLock, bboxRatio, options.aspectLocked]
  );

  return (
    <>
      <PropertyControlRow label={t('widgets.properties.rows.size')}>
        <Flex gap="2" gridColumn="2 / -1">
          <FormNumberField
            aria-label={t('widgets.canvas.toolOptions.frameWidth')}
            label={t('widgets.canvas.toolOptions.frameWidth')}
            min={1}
            value={String(bbox.width)}
            onValueCommit={onWidth}
          />
          <FormNumberField
            aria-label={t('widgets.canvas.toolOptions.frameHeight')}
            label={t('widgets.canvas.toolOptions.frameHeight')}
            min={1}
            value={String(bbox.height)}
            onValueCommit={onHeight}
          />
        </Flex>
      </PropertyControlRow>
      <PropertyControlRow label={t('widgets.properties.rows.aspect')}>
        <Flex align="center" gap="2" gridColumn="2 / -1">
          <Flex flex="1" minW="7.5rem">
            <AspectRatioPicker
              currentSize={currentSize}
              getSizeForRatio={getSizeForRatio}
              lockedRatio={lockedRatio}
              presets={aspectRatioPresets}
              onChange={onAspectRatioChange}
            />
          </Flex>
          <AspectRatioLockButton
            isLocked={options.aspectLocked}
            isTemporarilyInverted={isAspectOverridden}
            onToggle={onLockToggle}
          />
        </Flex>
      </PropertyControlRow>
      {drivesGenerate ? (
        <Text color="fg.muted" fontSize="xs" gridColumn="1 / -1">
          {t('widgets.canvas.toolOptions.frameLinked')}
        </Text>
      ) : null}
    </>
  );
};

/** Apply / Cancel stay live for a floating selection; the numerics edit the settled selected layer. */
const TransformActions = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const session = useTransformSession(engine);
  const hasFloat = useCanvasHasFloatingSelection(engine);
  const isPending = usePendingTransformLayerId(engine) !== null;
  const disabled = !session && !hasFloat;
  const onApply = useCallback(() => engine.layers.applyTransform(), [engine]);
  const onCancel = useCallback(() => engine.layers.cancelTransform(), [engine]);
  const pendingText = session?.processing
    ? session.processingPhase === 'queued'
      ? t('widgets.transform.waitingProcessing')
      : session.processingPhase === 'resampling'
        ? t('widgets.transform.resamplingProgress')
        : t('widgets.transform.preparingProgress')
    : session?.applyFailed
      ? t('widgets.transform.applyFailed')
      : isPending
        ? t('widgets.canvas.transformPending')
        : '';
  return (
    <ApplyCancelBar
      applyDisabled={disabled || session?.processing === true}
      applyLoading={session?.processing}
      applyLabel={session?.applyFailed ? t('common.retry') : undefined}
      cancelDisabled={disabled}
      onApply={onApply}
      onCancel={onCancel}
    >
      {/* Always mounted, so screen readers hear the wait start and end as the live region's text changes. The
          tooltip shows the whole line where a narrow pane truncates it. */}
      <Text color={session?.applyFailed ? 'fg.error' : 'fg.muted'} role="status" truncate>
        {pendingText ? (
          <Tooltip content={pendingText}>
            <span>{pendingText}</span>
          </Tooltip>
        ) : null}
      </Text>
    </ApplyCancelBar>
  );
};

/** Shared literal: the same object in every geometry form, so the rows' DOM survives tool switches. */
const POSITION_GROUP: ToolPropertyGroup = {
  body: GeometryPositionSettings,
  id: 'geometry-position',
  labelKey: 'widgets.transform.position',
};

export const moveForm: ToolPropertyForm = {
  groups: [POSITION_GROUP],
  id: 'move',
};

export const bboxForm: ToolPropertyForm = {
  groups: [POSITION_GROUP, { body: FrameSizeSettings, id: 'frame-size', labelKey: 'widgets.properties.groups.frame' }],
  id: 'bbox',
};

export const transformForm: ToolPropertyForm = {
  actions: TransformActions,
  groups: [
    { body: TransformResamplingSettings, id: 'transform-resampling', labelKey: 'widgets.transform.resampling' },
    { ...POSITION_GROUP, hideLabel: true },
    { body: LayerTransformRows, id: 'transform-geometry', labelKey: 'widgets.transform.title', hideLabel: true },
  ],
  id: 'transform',
};
