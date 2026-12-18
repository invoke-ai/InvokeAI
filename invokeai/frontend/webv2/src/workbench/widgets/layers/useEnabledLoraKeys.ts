import { normalizeGenerateLora } from '@features/generation/settings';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { useMemo } from 'react';

/** The keys of the LoRAs the generate widget enables, read as Invoke reads them. */
export const useEnabledLoraKeys = (): ReadonlySet<string> => {
  // Joined so the selector's result compares by value: only a changed set of enabled LoRAs re-renders.
  const joined = useActiveProjectSelector((project) => {
    const loras = getProjectWidgetValues(project, 'generate')?.loras;
    return Array.isArray(loras)
      ? loras
          .flatMap((entry) => normalizeGenerateLora(entry) ?? [])
          .filter((lora) => lora.isEnabled)
          .map((lora) => lora.model.key)
          .join('\n')
      : '';
  });
  return useMemo(() => new Set(joined ? joined.split('\n') : []), [joined]);
};
