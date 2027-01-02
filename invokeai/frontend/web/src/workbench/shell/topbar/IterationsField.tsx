import { NumberInput, VisuallyHidden } from '@chakra-ui/react';
import { MAX_BATCH_COUNT, MIN_BATCH_COUNT, sanitizeBatchCount } from '@features/generation/settings';
import { Tooltip } from '@platform/ui/Tooltip';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { useCallback, useId, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { getBatchCount, isBatchCountFixed } from './useInvocationState';

/** Invoke's corners overlap this field; a zero-width edge, not a transparent one, so state colors cannot repaint it. */
const RUN_UNDER_INVOKE_CSS = {
  '& input': { borderInlineEndWidth: '0', width: 'calc(100% + {radii.sm})' },
} as const;

export const IterationsField = () => {
  const { t } = useTranslation();
  const { batchCount, isFixed, sourceId } = useActiveProjectSelector(
    (project) => {
      const sourceId = project.invocation.sourceId;
      const typeId = sourceId === 'upscale' || sourceId === 'video' || sourceId === 'workflow' ? sourceId : 'generate';
      // The same resolution the patch command writes through, so reader and writer agree on the instance.
      const values = getProjectWidgetValues(project, typeId);

      return {
        batchCount: getBatchCount(sourceId, values),
        isFixed: isBatchCountFixed(sourceId, values),
        sourceId,
      };
    },
    (left, right) =>
      left.batchCount === right.batchCount && left.isFixed === right.isFixed && left.sourceId === right.sourceId
  );
  const { generation, widgets } = useWorkbenchCommands();
  const fixedReasonId = useId();
  // Text typed out of range, shown until it commits: the input re-syncs only when its value prop changes, so a prop
  // already at the limit would leave the draft on screen.
  const [draft, setDraft] = useState<{ count: number; text: string } | null>(null);
  const clearDraft = useCallback(() => setDraft(null), []);
  const handleValueChange = useCallback(
    ({ value, valueAsNumber }: { value: string; valueAsNumber: number }) => {
      if (!Number.isFinite(valueAsNumber)) {
        return;
      }

      const next = sanitizeBatchCount(valueAsNumber);

      setDraft(next === valueAsNumber ? null : { count: next, text: value });

      if (sourceId === 'upscale' || sourceId === 'video' || sourceId === 'workflow') {
        widgets.patchValues(sourceId, { batchCount: next });
      } else {
        generation.setBatchCount(next);
      }
    },
    [generation, sourceId, widgets]
  );

  return (
    <Tooltip
      content={isFixed ? t('topbar.iterations.fixedModelOnly') : t('topbar.iterations.tooltip', { count: batchCount })}
      showArrow
    >
      {/* Read-only rather than disabled while the count is fixed: the field keeps its focus and its tooltip, which
          say why it cannot change. */}
      <NumberInput.Root
        allowMouseWheel
        css={RUN_UNDER_INVOKE_CSS}
        cursor={isFixed ? 'not-allowed' : undefined}
        flexShrink={0}
        opacity={isFixed ? 0.55 : undefined}
        readOnly={isFixed}
        max={MAX_BATCH_COUNT}
        min={MIN_BATCH_COUNT}
        rounded="sm"
        size="lg"
        value={draft?.count === batchCount ? draft.text : String(batchCount)}
        w="14"
        onValueChange={handleValueChange}
        onValueCommit={clearDraft}
      >
        <NumberInput.Control />
        {/* The visible surface is the inner control, so it inherits the root's
            radius — that is the corner an attached `Group` adjusts. */}
        <NumberInput.Input
          aria-describedby={isFixed ? fixedReasonId : undefined}
          aria-disabled={isFixed || undefined}
          aria-label={t('topbar.iterations.label')}
          paddingStart="2"
          rounded="inherit"
        />
        {isFixed ? <VisuallyHidden id={fixedReasonId}>{t('topbar.iterations.fixedModelOnly')}</VisuallyHidden> : null}
      </NumberInput.Root>
    </Tooltip>
  );
};
