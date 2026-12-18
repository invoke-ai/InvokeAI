import { normalizeGenerateLora } from '@features/generation/settings';
import { useModelsSelector } from '@features/models';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { useMemo } from 'react';

/** The main model's config, read from the generate widget values (drives adapter support). */
export const useSelectedMainModel = () => {
  const modelKey = useActiveProjectSelector((project) => {
    const values = getProjectWidgetValues(project, 'generate');
    const model = values?.model;
    return model && typeof model === 'object' && 'key' in model ? String((model as { key: unknown }).key) : null;
  });
  const models = useModelsSelector((snapshot) => snapshot.models);
  return useMemo(() => models.find((model) => model.key === modelKey) ?? null, [models, modelKey]);
};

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
