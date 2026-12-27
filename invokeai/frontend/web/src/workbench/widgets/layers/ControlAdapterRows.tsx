import type { CanvasControlAdapterContract } from '@workbench/canvas-engine/api';

import { Box } from '@chakra-ui/react';
import { getControlAdapterMinWeight } from '@features/generation/graph';
import { RangeScrubberField, type ScrubberRange } from '@platform/ui/RangeScrubberField';
import { ScrubberField } from '@platform/ui/ScrubberField';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { Tooltip } from '@platform/ui/Tooltip';
import { PropertyControlRow } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { useCallback, useId, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type { ControlPanelModel, ControlPriority } from './controlPanelModel';

import { CONTROL_WEIGHT_BOUNDS } from './layerOps';

const STEP_RANGE_STEP = 0.05;
const PRIORITIES: readonly ControlPriority[] = ['more_prompt', 'balanced', 'more_control'];
// A layer that stored the retired `unbalanced` mode sees it as a fourth segment, so the value is visible and can be
// left.
const PRIORITIES_WITH_UNBALANCED: readonly (ControlPriority | 'unbalanced')[] = [...PRIORITIES, 'unbalanced'];

const formatWeight = (value: number): string => value.toFixed(2);
const formatPercent = (value: number): string => `${Math.round(value * 100)}%`;

type AdapterPatch = Partial<Pick<CanvasControlAdapterContract, 'weight' | 'beginEndStepPct' | 'controlMode'>>;

export interface ControlAdapterEditing {
  /** Shows a gesture's value live; the commit that ends it records one undo step. */
  preview(patch: AdapterPatch): void;
  /** Records the patch from the value its gesture's preview replaced; one that changes nothing drops the preview. */
  commit(patch: AdapterPatch, label: string): void;
}

/** Weight, Steps and Priority: the adapter's own values, edited the same way whatever drives the layer. */
export const ControlAdapterRows = ({
  adapter,
  disabled,
  editing,
  model,
}: {
  adapter: CanvasControlAdapterContract;
  disabled: boolean;
  editing: ControlAdapterEditing;
  model: ControlPanelModel['adapter'];
}) => {
  const { t } = useTranslation();
  const weightLabel = t('widgets.layers.control.weight');
  const stepsLabel = t('widgets.layers.control.rows.steps');
  const priorityLabel = t('widgets.layers.control.rows.priority');
  const priorityReasonId = useId();

  // Previews reach the document, so `adapter` already carries a dragged value: every gesture end commits, and the
  // commit compares with the value the preview replaced, dropping a gesture that changed nothing. Drafts keep the
  // thumbs on the pointer between previews, which land at most once per frame. The held gesture's last preview,
  // committed as its release would if the rows unmount mid-gesture.
  const pendingRef = useRef<{ label: string; patch: AdapterPatch } | null>(null);
  const previewGesture = useCallback(
    (patch: AdapterPatch, label: string) => {
      pendingRef.current = { label, patch };
      editing.preview(patch);
    },
    [editing]
  );
  const commitGesture = useCallback(
    (patch: AdapterPatch, label: string) => {
      pendingRef.current = null;
      editing.commit(patch, label);
    },
    [editing]
  );
  const flushGestureOnUnmount = useCallback(
    (node: HTMLDivElement | null) =>
      node
        ? () => {
            const pending = pendingRef.current;
            if (pending) {
              commitGesture(pending.patch, pending.label);
            }
          }
        : undefined,
    [commitGesture]
  );

  // Weight: the track covers 0–2; typed values reach the kind's lower bound.
  const [weightDraft, setWeightDraft] = useState<number | null>(null);
  const handleWeightChange = useCallback(
    (weight: number) => {
      setWeightDraft(weight);
      previewGesture({ weight }, weightLabel);
    },
    [previewGesture, weightLabel]
  );
  const handleWeightChangeEnd = useCallback(
    (weight: number) => {
      setWeightDraft(null);
      // The scrubber also ends its gesture as it unmounts, after the flush above has committed it.
      if (pendingRef.current) {
        commitGesture({ weight }, weightLabel);
      }
    },
    [commitGesture, weightLabel]
  );

  const [stepsDraft, setStepsDraft] = useState<ScrubberRange | null>(null);
  const handleStepsChange = useCallback(
    (steps: ScrubberRange) => {
      setStepsDraft(steps);
      previewGesture({ beginEndStepPct: steps }, stepsLabel);
    },
    [previewGesture, stepsLabel]
  );
  // Also ends a cancelled drag: committing the value it started from only drops the preview.
  const handleStepsChangeEnd = useCallback(
    (steps: ScrubberRange) => {
      setStepsDraft(null);
      if (pendingRef.current) {
        commitGesture({ beginEndStepPct: steps }, stepsLabel);
      }
    },
    [commitGesture, stepsLabel]
  );

  const isLegacyUnbalanced = model.priority.value === 'unbalanced';
  const priorityOptions = useMemo(
    () =>
      (isLegacyUnbalanced ? PRIORITIES_WITH_UNBALANCED : PRIORITIES).map((value) => ({
        label: t(`widgets.layers.control.priorityModes.${value}`),
        value,
      })),
    [isLegacyUnbalanced, t]
  );
  const handlePriority = useCallback(
    (value: string) => {
      if (value !== model.priority.value) {
        editing.commit(
          { controlMode: value as NonNullable<CanvasControlAdapterContract['controlMode']> },
          priorityLabel
        );
      }
    },
    [editing, model.priority.value, priorityLabel]
  );
  const priorityUnavailable = model.priority.unavailable
    ? t(
        model.priority.unavailable === 'flux'
          ? 'widgets.layers.control.priorityUnavailableFlux'
          : 'widgets.layers.control.priorityUnavailable'
      )
    : null;

  return (
    // `contents` keeps the rows in the panel's own layout; the box only marks when they unmount.
    <Box ref={flushGestureOnUnmount} display="contents">
      <PropertyControlRow label={weightLabel}>
        <ScrubberField
          defaultValue={model.defaultWeight}
          disabled={disabled}
          formatValue={formatWeight}
          gridColumn="2 / -1"
          inputMax={CONTROL_WEIGHT_BOUNDS.inputMax}
          inputMin={getControlAdapterMinWeight(model.kind)}
          label={weightLabel}
          labelHidden
          max={CONTROL_WEIGHT_BOUNDS.sliderMax}
          min={CONTROL_WEIGHT_BOUNDS.sliderMin}
          step={CONTROL_WEIGHT_BOUNDS.step}
          value={weightDraft ?? adapter.weight}
          onChange={handleWeightChange}
          onChangeEnd={handleWeightChangeEnd}
        />
      </PropertyControlRow>
      <PropertyControlRow label={stepsLabel}>
        <RangeScrubberField
          defaultValue={model.defaultSteps}
          disabled={disabled}
          endLabel={t('widgets.layers.control.endStep')}
          formatValue={formatPercent}
          gridColumn="2 / -1"
          inputScale={100}
          label={stepsLabel}
          labelHidden
          max={1}
          min={0}
          startLabel={t('widgets.layers.control.beginStep')}
          step={STEP_RANGE_STEP}
          value={stepsDraft ?? adapter.beginEndStepPct}
          onChange={handleStepsChange}
          onChangeCancel={handleStepsChangeEnd}
          onChangeEnd={handleStepsChangeEnd}
        />
      </PropertyControlRow>
      <PropertyControlRow label={priorityLabel}>
        <Box gridColumn="2 / -1" minW="0" opacity={priorityUnavailable ? 0.45 : undefined}>
          {/* Disabled radios take no focus, so the radiogroup itself does while unavailable, showing its reason. */}
          <Tooltip content={priorityUnavailable} disabled={priorityUnavailable === null}>
            <SegmentedControl
              aria-describedby={priorityUnavailable ? priorityReasonId : undefined}
              ariaLabel={priorityLabel}
              disabled={disabled || priorityUnavailable !== null}
              focusVisibleRing="outside"
              options={priorityOptions}
              tabIndex={priorityUnavailable ? 0 : undefined}
              value={model.priority.value}
              onChange={handlePriority}
            />
          </Tooltip>
          {priorityUnavailable ? (
            <span hidden id={priorityReasonId}>
              {priorityUnavailable}
            </span>
          ) : null}
        </Box>
      </PropertyControlRow>
    </Box>
  );
};
