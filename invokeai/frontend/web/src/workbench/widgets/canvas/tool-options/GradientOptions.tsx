import type {
  CanvasLayerSourceContract,
  GradientStop,
  GradientToolOptions,
  LayerTransform,
} from '@workbench/canvas-engine/api';
import type { ToolFormProps, ToolPropertyForm } from '@workbench/widgets/canvas/tool-presentation/toolFormContracts';
import type { KeyboardEvent, PointerEvent as ReactPointerEvent } from 'react';

import { Box, chakra, Flex, IconButton as ChakraIconButton, Icon } from '@chakra-ui/react';
import { AngleDial } from '@platform/ui/AngleDial';
import { ColorPicker } from '@platform/ui/ColorPicker';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { DEFAULT_GRADIENT_OPTIONS, getDocumentLayer } from '@workbench/canvas-engine/api';
import { useActiveColorPair } from '@workbench/widgets/canvas/color-system/useActiveColors';
import { useGradientOptions } from '@workbench/widgets/canvas/engineStoreHooks';
import {
  FormNumberField,
  useNumberCommit,
  useSliderGesture,
} from '@workbench/widgets/canvas/tool-presentation/FormControls';
import {
  EditTargetChip,
  PropertyControlRow,
  PropertySegmentedRow,
  PropertySwitchRow,
} from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useColorSampler } from '@workbench/widgets/canvas/useColorSampler';
import { usePreparedCommit } from '@workbench/widgets/canvas/useStructuralCommit';
import { useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { PlusIcon, Trash2Icon } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { gradientDialFrame } from './gradientAngle';
import { insertStopAt, moveStop, recolorStop, removeStop, stopsToCssGradient } from './gradientStops';

type GradientSource = Extract<CanvasLayerSourceContract, { type: 'gradient' }>;
type GradientKind = GradientToolOptions['kind'];
type GradientPatch = Partial<Pick<GradientSource, 'angle' | 'kind' | 'stops'>>;
/** Derives the next stops from the owner's stops as they are when the edit is written; null changes nothing. */
type StopsUpdate = (stops: readonly GradientStop[]) => GradientStop[] | null;

const pairStopsOf = (pair: { background: string; foreground: string }): GradientStop[] => [
  { color: `${pair.foreground}ff`, offset: 0 },
  { color: `${pair.background}ff`, offset: 1 },
];

const UNTRANSFORMED = { rotation: 0, scaleX: 1, scaleY: 1 };
/** Whole turns removed and shown to two decimals; the stored angle stays as it is until edited. */
const toShownAngle = (angle: number): number => (Math.round((((angle % 360) + 360) % 360) * 100) / 100) % 360;
const formatPercent = (value: number): string => `${value}%`;

interface SelectedGradient {
  id: string;
  name: string;
  source: GradientSource;
  transform: LayerTransform;
}

/** Edits selected gradients or creation defaults; FG-to-BG follows the live pair until a stop is edited. */
const useGradientEditor = (engine: ToolFormProps['engine']) => {
  const { t } = useTranslation();
  const commitPrepared = usePreparedCommit(engine);
  const options = useGradientOptions(engine);
  const pair = useActiveColorPair();
  const selected = useActiveProjectSelector(
    (project): SelectedGradient | null => {
      const { document } = project.canvas;
      const layer = document.selectedLayerId ? getDocumentLayer(document, document.selectedLayerId) : undefined;
      return layer && layer.type === 'raster' && layer.source.type === 'gradient'
        ? { id: layer.id, name: layer.name, source: layer.source, transform: layer.transform }
        : null;
    },
    (a, b) => a?.id === b?.id && a?.name === b?.name && a?.source === b?.source && a?.transform === b?.transform
  );
  const kind: GradientKind = selected ? selected.source.kind : options.kind;
  const angle = selected ? selected.source.angle : options.angle;
  const pairStops = useMemo<GradientStop[]>(
    () => pairStopsOf({ background: pair.background, foreground: pair.foreground }),
    [pair.background, pair.foreground]
  );
  const stops = selected ? selected.source.stops : options.preset === 'pair' ? pairStops : options.stops;

  const selectedId = selected?.id ?? null;
  // Scrubbers keep the handler a gesture started with, so writes patch the live options and source: an undo or edit
  // landing mid-drag survives the release.
  const apply = useCallback(
    (patch: GradientPatch, commit: boolean) => {
      const layer = selectedId ? engine.document.model()?.getLayer(selectedId) : null;
      const owner = layer?.type === 'raster' && layer.source.type === 'gradient' ? layer.source : null;
      const live = engine.interaction.get('gradientOptions');
      // The defaults follow the angle and kind the form shows: the selected gradient's, else their own.
      engine.interaction.set('gradientOptions', {
        ...live,
        angle: patch.angle ?? owner?.angle ?? live.angle,
        kind: patch.kind ?? owner?.kind ?? live.kind,
      });
      if (selectedId && commit) {
        commitPrepared(t('widgets.canvas.toolOptions.gradientEdit'), (model) => {
          const current = model.getLayer(selectedId);
          if (current?.type !== 'raster' || current.source.type !== 'gradient') {
            return { ids: [selectedId], status: 'missing' };
          }
          return model.prepare({ id: selectedId, source: { ...current.source, ...patch }, type: 'patch-source' });
        });
      }
    },
    [commitPrepared, engine, selectedId, t]
  );
  const setPreset = useCallback(
    (preset: 'pair' | 'custom') => {
      // Leaving the preset keeps what the strip currently shows as the custom set.
      engine.interaction.set('gradientOptions', {
        ...options,
        preset,
        stops:
          preset === 'custom' && options.preset === 'pair' ? pairStops.map((stop) => ({ ...stop })) : options.stops,
      });
    },
    [engine, options, pairStops]
  );
  /** Routes a settled stop edit to its owner, applied to the owner's stops at write time. */
  const updateStops = useCallback(
    (update: StopsUpdate) => {
      if (selectedId) {
        commitPrepared(t('widgets.canvas.toolOptions.gradientEdit'), (model) => {
          const current = model.getLayer(selectedId);
          if (current?.type !== 'raster' || current.source.type !== 'gradient') {
            return { ids: [selectedId], status: 'missing' };
          }
          const next = update(current.source.stops);
          return next
            ? model.prepare({ id: selectedId, source: { ...current.source, stops: next }, type: 'patch-source' })
            : { status: 'unchanged' };
        });
        return;
      }
      const live = engine.interaction.get('gradientOptions');
      const next = update(live.preset === 'pair' ? pairStopsOf(engine.interaction.get('colorPair')) : live.stops);
      if (next) {
        engine.interaction.set('gradientOptions', { ...live, preset: 'custom', stops: next });
      }
    },
    [commitPrepared, engine, selectedId, t]
  );
  const commitStops = useCallback((nextStops: GradientStop[]) => updateStops(() => nextStops), [updateStops]);
  return {
    angle,
    apply,
    commitStops,
    kind,
    preset: selected ? null : options.preset,
    selectedName: selected?.name ?? null,
    setPreset,
    stops,
    transform: selected?.transform ?? UNTRANSFORMED,
    updateStops,
  };
};

const STRIP_CHECKER = 'repeating-conic-gradient(#00000022 0% 25%, transparent 0% 50%) 0 0 / 10px 10px';

/** Add stops from ramp colors and move by drag/keyboard; preview locally and commit one history entry on release. */
const GradientStopStrip = ({
  onCommit,
  onSelect,
  selectedIndex,
  stops,
}: {
  onCommit: (stops: GradientStop[]) => void;
  onSelect: (index: number) => void;
  selectedIndex: number;
  stops: readonly GradientStop[];
}) => {
  const { t } = useTranslation();
  const rampRef = useRef<HTMLDivElement | null>(null);
  const [draft, setDraft] = useState<GradientStop[] | null>(null);
  const dragIndex = useRef<number>(-1);
  const shown = draft ?? stops;

  const offsetFromClientX = useCallback((clientX: number): number => {
    const rect = rampRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0) {
      return 0;
    }
    return Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
  }, []);

  const onRampPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (event.target !== rampRef.current) {
        return;
      }
      const { index, stops: next } = insertStopAt(stops, offsetFromClientX(event.clientX));
      onCommit(next);
      onSelect(index);
    },
    [offsetFromClientX, onCommit, onSelect, stops]
  );

  const onDragStart = useCallback((index: number) => {
    dragIndex.current = index;
  }, []);
  const onDragMove = useCallback(
    (clientX: number) => {
      if (dragIndex.current < 0) {
        return;
      }
      // The base index stays fixed while the gesture runs; only the draft shows the reorder.
      setDraft(moveStop(stops, dragIndex.current, offsetFromClientX(clientX)).stops);
    },
    [offsetFromClientX, stops]
  );
  const onDragEnd = useCallback(
    (clientX: number) => {
      if (dragIndex.current < 0) {
        return;
      }
      const settled = moveStop(stops, dragIndex.current, offsetFromClientX(clientX));
      dragIndex.current = -1;
      setDraft(null);
      onCommit(settled.stops);
      onSelect(settled.index);
    },
    [offsetFromClientX, onCommit, onSelect, stops]
  );
  const rampStyle = useMemo(() => ({ background: `${stopsToCssGradient(shown)}, ${STRIP_CHECKER}` }), [shown]);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const pendingFocus = useRef<number>(-1);
  // A key-move can reorder past a neighbour, so the handle at the OLD index now renders a different stop; refocus the
  // moved stop at its new index.
  useEffect(() => {
    if (pendingFocus.current < 0) {
      return;
    }
    const handle = rootRef.current?.querySelector<HTMLButtonElement>(`[data-stop-index="${pendingFocus.current}"]`);
    pendingFocus.current = -1;
    handle?.focus();
  });
  const onKeyMove = useCallback(
    (index: number, direction: -1 | 1, big: boolean) => {
      const target = stops[index];
      if (!target) {
        return;
      }
      const moved = moveStop(stops, index, target.offset + direction * (big ? 0.1 : 0.01));
      pendingFocus.current = moved.index;
      onCommit(moved.stops);
      onSelect(moved.index);
    },
    [onCommit, onSelect, stops]
  );
  const onDragCancel = useCallback(() => {
    dragIndex.current = -1;
    setDraft(null);
  }, []);

  return (
    <Box ref={rootRef} position="relative" py="1" w="full">
      <Box
        ref={rampRef}
        aria-label={t('widgets.canvas.toolOptions.gradientStops')}
        cursor="copy"
        h="6"
        role="img"
        rounded="sm"
        style={rampStyle}
        w="full"
        onPointerDown={onRampPointerDown}
      />
      {shown.map((stop, index) => (
        <StopHandle
          // Offsets can collide mid-drag, so position in the list is the identity.
          // oxlint-disable-next-line react/no-array-index-key
          key={index}
          index={index}
          selected={index === selectedIndex}
          stop={stop}
          onDragCancel={onDragCancel}
          onDragEnd={onDragEnd}
          onDragMove={onDragMove}
          onDragStart={onDragStart}
          onKeyMove={onKeyMove}
          onSelect={onSelect}
        />
      ))}
    </Box>
  );
};

const StopHandle = ({
  index,
  onDragCancel,
  onDragEnd,
  onDragMove,
  onDragStart,
  onKeyMove,
  onSelect,
  selected,
  stop,
}: {
  index: number;
  onDragCancel: () => void;
  onDragEnd: (clientX: number) => void;
  onDragMove: (clientX: number) => void;
  onDragStart: (index: number) => void;
  onKeyMove: (index: number, direction: -1 | 1, big: boolean) => void;
  onSelect: (index: number) => void;
  selected: boolean;
  stop: GradientStop;
}) => {
  const { t } = useTranslation();
  const onPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLButtonElement>) => {
      event.preventDefault();
      event.currentTarget.setPointerCapture(event.pointerId);
      onDragStart(index);
      onSelect(index);
    },
    [index, onDragStart, onSelect]
  );
  const onPointerMove = useCallback(
    (event: ReactPointerEvent<HTMLButtonElement>) => onDragMove(event.clientX),
    [onDragMove]
  );
  const onPointerUp = useCallback(
    (event: ReactPointerEvent<HTMLButtonElement>) => onDragEnd(event.clientX),
    [onDragEnd]
  );
  const onKeyDown = useCallback(
    (event: KeyboardEvent<HTMLButtonElement>) => {
      const direction = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
      if (direction === 0) {
        return;
      }
      event.preventDefault();
      onKeyMove(index, direction, event.shiftKey);
    },
    [index, onKeyMove]
  );
  return (
    <chakra.button
      aria-label={t('widgets.canvas.toolOptions.gradientStopAt', { percent: Math.round(stop.offset * 100) })}
      aria-pressed={selected}
      bg={stop.color}
      borderColor={selected ? 'fg' : 'border.emphasized'}
      borderWidth="2px"
      boxSize="3.5"
      cursor="ew-resize"
      left={`calc(${(stop.offset * 100).toFixed(2)}% - 7px)`}
      position="absolute"
      rounded="full"
      top="50%"
      transform="translateY(-50%)"
      type="button"
      data-stop-index={index}
      onKeyDown={onKeyDown}
      onPointerCancel={onDragCancel}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
    />
  );
};

const GradientSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const editor = useGradientEditor(engine);
  const kindOptions = useMemo(
    () => [
      { label: t('widgets.canvas.toolOptions.gradientLinear'), value: 'linear' as const },
      { label: t('widgets.canvas.toolOptions.gradientRadial'), value: 'radial' as const },
    ],
    [t]
  );
  const setKind = useCallback((next: GradientKind) => editor.apply({ kind: next }, true), [editor]);
  // Ticks preview through the options store; ONE document commit lands on release.
  const previewAngle = useCallback((angle: number) => editor.apply({ angle }, false), [editor]);
  const setAngle = useCallback((angle: number) => editor.apply({ angle }, true), [editor]);
  const angleGesture = useSliderGesture(editor.angle, setAngle, previewAngle);
  const typeAngle = useCallback(
    (value: number) => {
      const angle = toShownAngle(value);
      if (angle !== toShownAngle(editor.angle)) {
        setAngle(angle);
      }
    },
    [editor.angle, setAngle]
  );
  const onAngleCommit = useNumberCommit(typeAngle);
  const dialFrame = useMemo(() => gradientDialFrame(editor.transform), [editor.transform]);
  return (
    <>
      <EditTargetChip onHeading layerName={editor.selectedName} />
      <PropertySegmentedRow
        label={t('widgets.properties.rows.kind')}
        options={kindOptions}
        value={editor.kind}
        onValueChange={setKind}
      />
      <PropertyControlRow label={t('widgets.canvas.toolOptions.gradientAngle')}>
        <Flex align="center" gap="2" gridColumn="2 / -1">
          <FormNumberField
            aria-label={t('widgets.canvas.toolOptions.gradientAngle')}
            disabled={editor.kind === 'radial'}
            suffix="°"
            value={String(toShownAngle(angleGesture.value))}
            onValueCommit={onAngleCommit}
          />
          <AngleDial
            defaultValue={DEFAULT_GRADIENT_OPTIONS.angle}
            disabled={editor.kind === 'radial'}
            frame={dialFrame}
            label={t('widgets.canvas.toolOptions.gradientAngle')}
            value={angleGesture.value}
            onChange={angleGesture.onChange}
            onChangeEnd={angleGesture.onChangeEnd}
          />
        </Flex>
      </PropertyControlRow>
    </>
  );
};

const GradientStopsSettings = ({ engine }: ToolFormProps) => {
  const { t } = useTranslation();
  const editor = useGradientEditor(engine);
  const sampleColor = useColorSampler(engine);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const stopCount = editor.stops.length;
  const stop = editor.stops[Math.min(selectedIndex, stopCount - 1)] ?? null;
  const stopIndex = Math.min(selectedIndex, stopCount - 1);

  const onPresetToggle = useCallback((checked: boolean) => editor.setPreset(checked ? 'pair' : 'custom'), [editor]);
  const onColorChange = useCallback(
    (hex: string) => {
      // Live color edits settle on release; the defaults' custom set is its own owner.
      if (editor.preset !== null) {
        editor.commitStops(recolorStop(editor.stops, stopIndex, hex));
      }
    },
    [editor, stopIndex]
  );
  const onColorChangeEnd = useCallback(
    (hex: string) => editor.commitStops(recolorStop(editor.stops, stopIndex, hex)),
    [editor, stopIndex]
  );
  // Moves the stop the gesture started on — found by identity, else by position — within the stops as they are on
  // release, so another stop's edit landing mid-drag is kept.
  const setOffset = useCallback(
    (value: number) => {
      editor.updateStops((current) => {
        const found = stop ? current.indexOf(stop) : -1;
        const index = found >= 0 ? found : stopIndex;
        if (index >= current.length) {
          return null;
        }
        const moved = moveStop(current, index, value / 100);
        setSelectedIndex(moved.index);
        return moved.stops;
      });
    },
    [editor, stop, stopIndex]
  );
  // The offset settles once per gesture: a stop that crosses a neighbour reorders, so ticks only move the draft.
  const offsetGesture = useSliderGesture(stop ? Math.round(stop.offset * 100) : 0, setOffset);
  const onRemove = useCallback(() => {
    editor.commitStops(removeStop(editor.stops, stopIndex));
    setSelectedIndex(Math.max(0, stopIndex - 1));
  }, [editor, stopIndex]);
  // The keyboard path to what a ramp click does: a new stop halfway to the next one (or back toward the previous from
  // the last stop).
  const onAdd = useCallback(() => {
    const current = editor.stops[stopIndex];
    if (!current) {
      return;
    }
    const neighbour = editor.stops[stopIndex + 1] ?? editor.stops[stopIndex - 1];
    const at = neighbour ? (current.offset + neighbour.offset) / 2 : 0.5;
    const inserted = insertStopAt(editor.stops, at);
    editor.commitStops(inserted.stops);
    setSelectedIndex(inserted.index);
  }, [editor, stopIndex]);

  return (
    <>
      {editor.preset !== null ? (
        <PropertySwitchRow
          checked={editor.preset === 'pair'}
          label={t('widgets.canvas.toolOptions.gradientPairPreset')}
          onCheckedChange={onPresetToggle}
        />
      ) : null}
      <GradientStopStrip
        selectedIndex={stopIndex}
        stops={editor.stops}
        onCommit={editor.commitStops}
        onSelect={setSelectedIndex}
      />
      {stop ? (
        <PropertyControlRow label={t('widgets.properties.rows.stop')}>
          <ColorPicker
            aria-label={t('widgets.canvas.toolOptions.gradientStopColor')}
            value={stop.color}
            withAlpha
            onSampleColor={sampleColor}
            onValueChange={onColorChange}
            onValueChangeEnd={onColorChangeEnd}
          />
          <Flex gap="0.5">
            <ChakraIconButton
              aria-label={t('widgets.canvas.toolOptions.gradientAddStop')}
              size="sm"
              variant="ghost"
              onClick={onAdd}
            >
              <Icon as={PlusIcon} boxSize="3.5" />
            </ChakraIconButton>
            <ChakraIconButton
              aria-label={t('widgets.canvas.toolOptions.gradientRemoveStop')}
              disabled={stopCount <= 2}
              size="sm"
              variant="ghost"
              onClick={onRemove}
            >
              <Icon as={Trash2Icon} boxSize="3.5" />
            </ChakraIconButton>
          </Flex>
        </PropertyControlRow>
      ) : null}
      {stop ? (
        <ScrubberField
          formatValue={formatPercent}
          label={t('widgets.properties.rows.offset')}
          max={100}
          min={0}
          step={1}
          value={offsetGesture.value}
          onChange={offsetGesture.onChange}
          onChangeEnd={offsetGesture.onChangeEnd}
        />
      ) : null}
    </>
  );
};

export const gradientForm: ToolPropertyForm = {
  groups: [
    { body: GradientSettings, id: 'gradient', labelKey: 'widgets.properties.groups.gradient' },
    { body: GradientStopsSettings, id: 'gradient-stops', labelKey: 'widgets.properties.groups.stops' },
  ],
  id: 'gradient',
  paintsLeaf: true,
};
