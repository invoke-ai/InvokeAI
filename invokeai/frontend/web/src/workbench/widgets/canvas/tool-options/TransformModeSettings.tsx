import type {
  CanvasLayerContract,
  LayerWarp,
  TransformMode,
  WarpPreset,
  WarpSplitKind,
  WarpStyle,
} from '@workbench/canvas-engine/api';
import type { ToolFormProps } from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';
import type { ElementType } from 'react';

import { Box, chakra, createListCollection, Flex, Icon, Text } from '@chakra-ui/react';
import { IconButton, ToggleIconButton } from '@platform/ui/Button';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { Select } from '@platform/ui/Select';
import {
  DEFAULT_WARP_PRESET_VALUES,
  lookupDocumentLeaf,
  MAX_WARP_GRID,
  WARP_STYLES,
  warpGridOf,
  warpSelectionFacts,
} from '@workbench/canvas-engine/api';
import {
  useCanvasDocumentEditingLocked,
  useCanvasHasFloatingSelection,
  useTransformOptions,
  useTransformSession,
  useTransformWarp,
  useTransformWarpEdit,
  useTransformWarpState,
} from '@workbench/widgets/canvas/engineStoreHooks';
import { FormNumberField, useNumberCommit } from '@workbench/widgets/canvas/tool-presentation/FormControls';
import {
  PropertyControlRow,
  PropertyGroup,
  PropertySegmentedRow,
  PropertySwitchRow,
} from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useActiveProjectSelector } from '@workbench/WorkbenchContext';
import {
  ArrowLeftRightIcon,
  ArrowUpDownIcon,
  Columns2Icon,
  Grid2x2Icon,
  Link2Icon,
  RotateCcwIcon,
  Rows2Icon,
  TableCellsMergeIcon,
} from 'lucide-react';
import { useCallback, useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  DistortTransformIcon,
  FreeTransformIcon,
  PerspectiveTransformIcon,
  SkewTransformIcon,
  WarpTransformIcon,
} from './transformModeIcons';

type Engine = ToolFormProps['engine'];

/** The transform session on the selected layer, and whether its options may change now. */
export const useTransformTarget = (engine: Engine) => {
  const session = useTransformSession(engine);
  const locked = useCanvasDocumentEditingLocked(engine);
  const hasFloat = useCanvasHasFloatingSelection(engine);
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
  return { editable, hasFloat, selected, session };
};

const MODE_ORDER: readonly TransformMode[] = ['free', 'skew', 'distort', 'perspective', 'warp'];

const MODE_PRESENTATION: Record<TransformMode, { icon: ElementType; labelKey: string; hintKey: string }> = {
  distort: {
    hintKey: 'widgets.transform.modeHints.distort',
    icon: DistortTransformIcon,
    labelKey: 'widgets.transform.modes.distort',
  },
  free: {
    hintKey: 'widgets.transform.modeHints.free',
    icon: FreeTransformIcon,
    labelKey: 'widgets.transform.modes.free',
  },
  perspective: {
    hintKey: 'widgets.transform.modeHints.perspective',
    icon: PerspectiveTransformIcon,
    labelKey: 'widgets.transform.modes.perspective',
  },
  skew: {
    hintKey: 'widgets.transform.modeHints.skew',
    icon: SkewTransformIcon,
    labelKey: 'widgets.transform.modes.skew',
  },
  warp: {
    hintKey: 'widgets.transform.modeHints.warp',
    icon: WarpTransformIcon,
    labelKey: 'widgets.transform.modes.warp',
  },
};

/** The segment's tooltip shows both lines; its accessible name stays the mode name. */
const modeLabel = (name: string, detail: string) => (
  <>
    {name}
    <chakra.span aria-hidden color="fg.muted" display="block">
      {detail}
    </chakra.span>
  </>
);

export const TransformModeSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const { editable, hasFloat, session } = useTransformTarget(engine);
  const warpState = useTransformWarpState(engine);
  const options = useTransformOptions(engine);
  const unavailableId = useId();
  const warpUnavailable = hasFloat || (session !== null && warpState === 'none');
  const canWarp = editable && warpState !== 'none';
  const mode = session?.mode ?? 'free';
  const modeOptions = useMemo(
    () =>
      MODE_ORDER.map((value) => {
        const { hintKey, icon, labelKey } = MODE_PRESENTATION[value];
        const unavailable = value !== 'free' && warpUnavailable;
        return {
          disabled: value !== 'free' && !canWarp,
          icon,
          label: modeLabel(t(labelKey), t(unavailable ? 'widgets.transform.modeUnavailable' : hintKey)),
          value,
        };
      }),
    [canWarp, t, warpUnavailable]
  );
  const onModeChange = useCallback((next: TransformMode) => engine.layers.transformEdit.setMode(next), [engine]);
  const setGuides = useCallback(
    (warpGuides: boolean) => engine.interaction.set('transformOptions', { ...options, warpGuides }),
    [engine, options]
  );
  const onReset = useCallback(() => engine.layers.transformEdit.resetWarp(), [engine]);
  return (
    <>
      <PropertySegmentedRow
        describedBy={warpUnavailable ? unavailableId : undefined}
        disabled={!editable}
        label={t('widgets.transform.mode')}
        options={modeOptions}
        value={mode}
        onValueChange={onModeChange}
      />
      {warpUnavailable ? (
        <Text color="fg.muted" fontSize="xs" id={unavailableId}>
          {t('widgets.transform.modeUnavailable')}
        </Text>
      ) : null}
      {/* Always mounted, so switching modes or bending the layer in Free never moves the rows below. */}
      <Flex align="center" gap="2">
        <Box flex="1" minW="0">
          <PropertySwitchRow
            checked={options.warpGuides}
            disabled={!canWarp || mode === 'free'}
            label={t('widgets.transform.guides')}
            onCheckedChange={setGuides}
          />
        </Box>
        <IconButton
          aria-label={t('widgets.transform.resetWarp')}
          disabled={!canWarp || warpState !== 'warped'}
          size="sm"
          tooltip={t('widgets.transform.resetWarp')}
          variant="ghost"
          onClick={onReset}
        >
          <Icon as={RotateCcwIcon} boxSize="3.5" />
        </IconButton>
      </Flex>
      {mode === 'warp' && warpState !== 'none' && session ? (
        <Box pt="1">
          <PropertyGroup collapsible="open" id="transform-warp" label={t('widgets.transform.modes.warp')}>
            <WarpSettings editable={canWarp} engine={engine} layerId={session.layerId} />
          </PropertyGroup>
        </Box>
      ) : null}
    </>
  );
};

type GridChoice = 'default' | '3' | '4' | '5' | 'custom';

/** A mesh matches a preset grid only with that many evenly spaced lines each way. */
const gridChoiceOf = ({ cols, rows, uniform }: { cols: number; rows: number; uniform: boolean }): GridChoice => {
  if (cols !== rows || !uniform) {
    return 'custom';
  }
  return cols === 1 ? 'default' : cols === 3 ? '3' : cols === 4 ? '4' : cols === 5 ? '5' : 'custom';
};

const clampGrid = (value: number): number => Math.min(MAX_WARP_GRID, Math.max(1, Math.round(value)));

const SPLIT_PRESENTATION: Record<WarpSplitKind, { icon: ElementType; labelKey: string }> = {
  crosswise: { icon: Grid2x2Icon, labelKey: 'widgets.transform.splitCrosswise' },
  horizontal: { icon: Rows2Icon, labelKey: 'widgets.transform.splitHorizontal' },
  vertical: { icon: Columns2Icon, labelKey: 'widgets.transform.splitVertical' },
};

const SPLIT_ORDER: readonly WarpSplitKind[] = ['crosswise', 'vertical', 'horizontal'];

const WARP_STYLE_LABEL_KEYS: Record<WarpStyle, string> = {
  arc: 'widgets.transform.styles.arc',
  arcLower: 'widgets.transform.styles.arcLower',
  arcUpper: 'widgets.transform.styles.arcUpper',
  arch: 'widgets.transform.styles.arch',
  bulge: 'widgets.transform.styles.bulge',
  fish: 'widgets.transform.styles.fish',
  fisheye: 'widgets.transform.styles.fisheye',
  flag: 'widgets.transform.styles.flag',
  inflate: 'widgets.transform.styles.inflate',
  rise: 'widgets.transform.styles.rise',
  shellLower: 'widgets.transform.styles.shellLower',
  shellUpper: 'widgets.transform.styles.shellUpper',
  squeeze: 'widgets.transform.styles.squeeze',
  twist: 'widgets.transform.styles.twist',
  wave: 'widgets.transform.styles.wave',
};

const formatPercent = (value: number): string => `${value}%`;

const patchPreset = (engine: Engine, patch: Partial<WarpPreset>, coalesceKey?: string): void => {
  // Read at call time: a scrub keeps the handler it started with.
  const preset = engine.interaction.get('transformWarp')?.preset;
  if (preset) {
    engine.layers.transformEdit.setWarpPreset({ ...preset, ...patch }, { coalesceKey });
  }
};

/** Each scrub, release included, is one undo step: its changes share a key no other scrub uses. */
const usePresetScrub = (engine: Engine, field: 'bend' | 'horizontal' | 'vertical') => {
  const id = useId();
  const scrubs = useRef(0);
  const scrubKey = useRef<string | null>(null);
  const keyOf = useCallback(() => {
    if (scrubKey.current === null) {
      scrubs.current += 1;
      scrubKey.current = `${id}:${field}:${scrubs.current}`;
    }
    return scrubKey.current;
  }, [field, id]);
  const onChange = useCallback(
    (value: number) => patchPreset(engine, { [field]: Math.round(value) }, keyOf()),
    [engine, field, keyOf]
  );
  const onChangeEnd = useCallback(
    (value: number) => {
      patchPreset(engine, { [field]: Math.round(value) }, keyOf());
      scrubKey.current = null;
    },
    [engine, field, keyOf]
  );
  return { onChange, onChangeEnd };
};

const SplitToggle = ({
  armed,
  disabled,
  engine,
  kind,
}: {
  armed: boolean;
  disabled: boolean;
  engine: Engine;
  kind: WarpSplitKind;
}) => {
  const { t } = useTranslation();
  const onCheckedChange = useCallback(
    (checked: boolean) => engine.layers.transformEdit.armWarpSplit(checked ? kind : null),
    [engine, kind]
  );
  return (
    <ToggleIconButton
      checked={armed}
      disabled={disabled}
      icon={SPLIT_PRESENTATION[kind].icon}
      label={t(SPLIT_PRESENTATION[kind].labelKey)}
      onCheckedChange={onCheckedChange}
    />
  );
};

type WarpSettingsProps = { editable: boolean; engine: Engine; layerId: string };

/** The only part of the mode form that re-renders on every warp drag step: the grid and selection read the mesh. */
const WarpSettings = (props: WarpSettingsProps) => {
  const warp = useTransformWarp(props.engine);
  return warp ? <WarpMeshSettings {...props} warp={warp} /> : null;
};

const WarpMeshSettings = ({ editable, engine, layerId, warp }: WarpSettingsProps & { warp: LayerWarp }) => {
  const { t } = useTranslation();
  const edit = useTransformWarpEdit(engine);
  const { preset } = warp;
  const meshGrid = warpGridOf(warp);
  const { cols, rows } = meshGrid;
  // Custom with no lines of its own yet: the fields show until another grid is picked or the layer changes.
  const [customFor, setCustomFor] = useState<string | null>(null);
  const derivedGrid = gridChoiceOf(meshGrid);
  const grid: GridChoice = customFor === layerId ? 'custom' : derivedGrid;
  const gridCollection = useMemo(
    () =>
      createListCollection({
        items: [
          { label: t('widgets.transform.gridDefault'), value: 'default' },
          ...[3, 4, 5].map((n) => ({ label: t('widgets.transform.gridSize', { cols: n, rows: n }), value: String(n) })),
          { label: t('widgets.transform.gridCustom'), value: 'custom' },
        ],
      }),
    [t]
  );
  const gridValue = useMemo(() => [grid], [grid]);
  const onGrid = useCallback(
    ({ value }: { value: string[] }) => {
      const next = value[0];
      if (next === 'custom') {
        setCustomFor(layerId);
        return;
      }
      if (next) {
        setCustomFor(null);
        const size = next === 'default' ? 1 : Number(next);
        engine.layers.transformEdit.setWarpGrid(size, size);
      }
    },
    [engine, layerId, setCustomFor]
  );
  const onColumns = useNumberCommit(
    useCallback((value: number) => engine.layers.transformEdit.setWarpGrid(clampGrid(value), rows), [engine, rows])
  );
  const onRows = useNumberCommit(
    useCallback((value: number) => engine.layers.transformEdit.setWarpGrid(cols, clampGrid(value)), [cols, engine])
  );

  const facts = warpSelectionFacts(warp, edit.selection);
  const onRemoveSplit = useCallback(() => engine.layers.transformEdit.removeSelectedWarpSplits(), [engine]);
  const onToggleLink = useCallback(() => engine.layers.transformEdit.toggleSelectedWarpAnchors(), [engine]);

  const styleCollection = useMemo(
    () =>
      createListCollection({
        items: [
          { label: t('widgets.transform.styleCustom'), value: 'custom' },
          ...WARP_STYLES.map((style) => ({ label: t(WARP_STYLE_LABEL_KEYS[style]), value: style })),
        ],
      }),
    [t]
  );
  const styleValue = useMemo(() => [preset?.style ?? 'custom'], [preset?.style]);
  const onStyle = useCallback(
    ({ value }: { value: string[] }) => {
      const next = value[0];
      if (!next) {
        return;
      }
      const current = engine.interaction.get('transformWarp')?.preset;
      engine.layers.transformEdit.setWarpPreset(
        next === 'custom' ? null : { ...(current ?? DEFAULT_WARP_PRESET_VALUES), style: next as WarpStyle }
      );
    },
    [engine]
  );
  const orientationOptions = useMemo(
    () => [
      { icon: ArrowLeftRightIcon, label: t('widgets.transform.orientationHorizontal'), value: 'horizontal' },
      { icon: ArrowUpDownIcon, label: t('widgets.transform.orientationVertical'), value: 'vertical' },
    ],
    [t]
  );
  const onOrientation = useCallback(
    (orientation: string) => patchPreset(engine, { orientation: orientation as WarpPreset['orientation'] }),
    [engine]
  );
  const values = preset ?? DEFAULT_WARP_PRESET_VALUES;
  const bend = usePresetScrub(engine, 'bend');
  const horizontal = usePresetScrub(engine, 'horizontal');
  const vertical = usePresetScrub(engine, 'vertical');
  const presetDisabled = !editable || !preset;

  return (
    <>
      <PropertyControlRow label={t('widgets.transform.grid')}>
        <Select
          aria-label={t('widgets.transform.grid')}
          collection={gridCollection}
          disabled={!editable}
          gridColumn="2 / -1"
          value={gridValue}
          onValueChange={onGrid}
        />
      </PropertyControlRow>
      {grid === 'custom' ? (
        <>
          <PropertyControlRow label={t('widgets.transform.columns')}>
            <FormNumberField
              aria-label={t('widgets.transform.columns')}
              disabled={!editable}
              max={MAX_WARP_GRID}
              min={1}
              step={1}
              value={String(cols)}
              onValueCommit={onColumns}
            />
          </PropertyControlRow>
          <PropertyControlRow label={t('widgets.transform.rows')}>
            <FormNumberField
              aria-label={t('widgets.transform.rows')}
              disabled={!editable}
              max={MAX_WARP_GRID}
              min={1}
              step={1}
              value={String(rows)}
              onValueCommit={onRows}
            />
          </PropertyControlRow>
        </>
      ) : null}
      <PropertyControlRow label={t('widgets.transform.split')}>
        <Flex align="center" gap="1" gridColumn="2 / -1" minW="0">
          {SPLIT_ORDER.map((kind) => (
            <SplitToggle key={kind} armed={edit.armedSplit === kind} disabled={!editable} engine={engine} kind={kind} />
          ))}
          <Box flex="1" />
          <IconButton
            aria-label={t('widgets.transform.removeSplit')}
            disabled={!editable || !facts.canRemoveSplit}
            size="sm"
            tooltip={t('widgets.transform.removeSplit')}
            variant="ghost"
            onClick={onRemoveSplit}
          >
            <Icon as={TableCellsMergeIcon} boxSize="3.5" />
          </IconButton>
          <ToggleIconButton
            checked={facts.linked === true}
            disabled={!editable || !facts.canLink}
            icon={Link2Icon}
            label={t('widgets.transform.linkHandles')}
            tooltip={t('widgets.transform.linkHandlesHint')}
            onCheckedChange={onToggleLink}
          />
        </Flex>
      </PropertyControlRow>
      <PropertyControlRow label={t('widgets.transform.style')}>
        <Select
          aria-label={t('widgets.transform.style')}
          collection={styleCollection}
          disabled={!editable}
          minW="0"
          value={styleValue}
          onValueChange={onStyle}
        />
        <SegmentedControl
          ariaLabel={t('widgets.transform.orientation')}
          disabled={presetDisabled}
          isFullWidth={false}
          options={orientationOptions}
          value={values.orientation}
          onChange={onOrientation}
        />
      </PropertyControlRow>
      <ScrubberField
        defaultValue={DEFAULT_WARP_PRESET_VALUES.bend}
        disabled={presetDisabled}
        formatValue={formatPercent}
        label={t('widgets.transform.bend')}
        max={100}
        min={-100}
        step={1}
        value={values.bend}
        onChange={bend.onChange}
        onChangeEnd={bend.onChangeEnd}
      />
      <ScrubberField
        defaultValue={DEFAULT_WARP_PRESET_VALUES.horizontal}
        disabled={presetDisabled}
        formatValue={formatPercent}
        label={t('widgets.transform.horizontalDistortion')}
        max={100}
        min={-100}
        step={1}
        value={values.horizontal}
        onChange={horizontal.onChange}
        onChangeEnd={horizontal.onChangeEnd}
      />
      <ScrubberField
        defaultValue={DEFAULT_WARP_PRESET_VALUES.vertical}
        disabled={presetDisabled}
        formatValue={formatPercent}
        label={t('widgets.transform.verticalDistortion')}
        max={100}
        min={-100}
        step={1}
        value={values.vertical}
        onChange={vertical.onChange}
        onChangeEnd={vertical.onChangeEnd}
      />
    </>
  );
};
