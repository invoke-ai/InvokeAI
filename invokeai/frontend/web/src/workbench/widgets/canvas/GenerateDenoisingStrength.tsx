import { HStack } from '@chakra-ui/react';
import { useDebouncedDraftValue, useRegisterGenerateDraftFlusher } from '@features/generation/react';
import { createExternalStore } from '@platform/state/externalStore';
import { ScrubberField } from '@platform/ui/ScrubberField';
import {
  CANVAS_DENOISING_STRENGTH_KEY,
  clampCanvasDenoisingStrength,
  DEFAULT_CANVAS_DENOISING_STRENGTH,
  MAX_CANVAS_DENOISING_STRENGTH,
  MIN_CANVAS_DENOISING_STRENGTH,
  readCanvasDenoisingStrength,
} from '@workbench/widgets/canvas/invoke/canvasStrength';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { useCallback, useLayoutEffect } from 'react';
import { useTranslation } from 'react-i18next';

import { DenoisingStrengthWave } from './DenoisingStrengthWave';

const STRENGTH_DEBOUNCE_MS = 250;

const formatStrengthPercent = (value: number): string => `${Math.round(value * 100)}%`;

const selectCanvasStrength = (project: Parameters<typeof getProjectWidgetValues>[0]): number =>
  readCanvasDenoisingStrength(getProjectWidgetValues(project, 'canvas'));

/** What the mounted field shows, for the summary outside it; null while there is no field. */
const shownStrength = createExternalStore<{ value: number | null }>({ value: null });

export const GenerateDenoisingStrengthSummary = () => {
  const committed = useActiveProjectSelector(selectCanvasStrength);
  const strength = shownStrength.useSelector(({ value }) => value) ?? committed;
  return (
    <HStack as="span" display="inline-flex" gap="1.5" verticalAlign="middle">
      {formatStrengthPercent(strength)}
      <DenoisingStrengthWave value={strength} />
    </HStack>
  );
};

export const GenerateDenoisingStrengthField = () => {
  const { t } = useTranslation();
  const { widgets } = useWorkbenchCommands();
  const projectId = useActiveProjectSelector((project) => project.id);
  const strength = useActiveProjectSelector(selectCanvasStrength);

  const commitStrength = useCallback(
    (value: number) => {
      widgets.patchValues('canvas', { [CANVAS_DENOISING_STRENGTH_KEY]: clampCanvasDenoisingStrength(value) });
    },
    [widgets]
  );

  const { draftValue, flushDraftValue, setDraftValue } = useDebouncedDraftValue({
    delayMs: STRENGTH_DEBOUNCE_MS,
    onCommit: commitStrength,
    resetKey: projectId,
    value: strength,
  });

  useRegisterGenerateDraftFlusher(flushDraftValue);

  // Before paint, and after the draft hook's own resets, so the summary never shows a value the field does not.
  useLayoutEffect(() => {
    shownStrength.setSnapshot({ value: draftValue });
  }, [draftValue]);
  useLayoutEffect(() => () => shownStrength.setSnapshot({ value: null }), []);

  return (
    <ScrubberField
      defaultValue={DEFAULT_CANVAS_DENOISING_STRENGTH}
      formatValue={formatStrengthPercent}
      hint="denoisingStrength"
      label={t('widgets.generate.denoisingStrength')}
      max={MAX_CANVAS_DENOISING_STRENGTH}
      min={MIN_CANVAS_DENOISING_STRENGTH}
      step={0.01}
      value={draftValue}
      onChange={setDraftValue}
    />
  );
};
