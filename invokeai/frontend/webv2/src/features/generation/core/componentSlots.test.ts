import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { describe, expect, it } from 'vitest';

import { getComponentSectionPolicy } from './baseGenerationPolicies';
import { COMPONENT_SLOTS, getComponentSlot } from './componentSlots';
import { fullyFilledSettingsFor, generateGraphCases } from './graphCoverage.testing';

seedArchitectureCapabilities();

const indexOf = (setting: string) => COMPONENT_SLOTS.findIndex((slot) => slot.setting === setting);

describe('COMPONENT_SLOTS', () => {
  it('names each setting, stored default and recalled metadata key once, in the backend key format', () => {
    const persistenceKeys = COMPONENT_SLOTS.flatMap((slot) => (slot.persistenceKey ? [slot.persistenceKey] : []));
    const recalledKeys = COMPONENT_SLOTS.flatMap(
      (slot) => slot.recallKeys ?? (slot.persistenceKey ? [slot.persistenceKey] : [])
    );

    for (const keys of [COMPONENT_SLOTS.map((slot) => slot.setting), persistenceKeys, recalledKeys]) {
      expect(new Set(keys).size).toBe(keys.length);
    }
    for (const key of persistenceKeys) {
      expect(key).toMatch(/^[a-z0-9_]+$/);
    }
  });

  it('lists each slot after the slots recall judges it beside', () => {
    for (const { dependsOn, setting } of COMPONENT_SLOTS) {
      if (dependsOn) {
        expect(indexOf(dependsOn), setting).toBeLessThan(indexOf(setting));
      }
    }
    expect(indexOf('componentSourceModel')).toBe(COMPONENT_SLOTS.length - 1);
  });

  it('declares the kind of model each policy slot picks', () => {
    for (const { base, label, shape } of generateGraphCases) {
      const { model, settings } = fullyFilledSettingsFor(base, shape);

      for (const slot of getComponentSectionPolicy(model, settings).slots) {
        expect(getComponentSlot(slot.key).holds, `${label}: ${slot.key}`).toBe(slot.valueKind);
      }
    }
  });
});
