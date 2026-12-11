import type { GenerateLora, WanLoraTarget } from './types';

/**
 * Concept (LoRA) list edits shared by every widget that stores a `GenerateLora[]`. Adds prevent new duplicate keys and
 * only add concepts the main model can load; they live with the LoRA rules in `baseGenerationPolicies`, where the
 * command palette reaches them without loading this widget-side module. An edit that changes nothing returns the same
 * array, so callers can skip the write: a row removed mid-edit still flushes its draft, and that must stay a no-op.
 */
export { addConcept, isAddableConcept } from './baseGenerationPolicies';

export interface ConceptUpdate {
  isEnabled?: boolean;
  /** `null` collapses a split low-noise weight back onto the uniform `weight`. */
  lowNoiseWeight?: number | null;
  /** `null` clears any recalled Wan expert routing (along with `lowNoiseWeight`). */
  target?: WanLoraTarget | null;
  weight?: number;
}

export const updateConcept = (loras: GenerateLora[], key: string, update: ConceptUpdate): GenerateLora[] => {
  let didUpdate = false;
  const next = loras.map((lora) => {
    if (lora.model.key !== key) {
      return lora;
    }

    const nextIsEnabled = update.isEnabled ?? lora.isEnabled;
    const nextWeight = update.weight ?? lora.weight;
    const nextTarget = update.target === undefined ? lora.target : (update.target ?? undefined);
    // Low-noise split weight is only valid when targeted across both Wan experts.
    const nextLowNoiseWeight =
      nextTarget !== 'both'
        ? undefined
        : update.lowNoiseWeight === undefined
          ? lora.lowNoiseWeight
          : (update.lowNoiseWeight ?? undefined);

    if (
      nextIsEnabled === lora.isEnabled &&
      nextWeight === lora.weight &&
      nextTarget === lora.target &&
      nextLowNoiseWeight === lora.lowNoiseWeight
    ) {
      return lora;
    }

    didUpdate = true;
    const { lowNoiseWeight: _clearedLow, target: _clearedTarget, ...base } = lora;
    return {
      ...base,
      isEnabled: nextIsEnabled,
      weight: nextWeight,
      ...(nextTarget !== undefined ? { target: nextTarget } : {}),
      ...(nextLowNoiseWeight !== undefined ? { lowNoiseWeight: nextLowNoiseWeight } : {}),
    };
  });

  return didUpdate ? next : loras;
};

export const removeConcept = (loras: GenerateLora[], key: string): GenerateLora[] => {
  const next = loras.filter((lora) => lora.model.key !== key);

  return next.length === loras.length ? loras : next;
};
