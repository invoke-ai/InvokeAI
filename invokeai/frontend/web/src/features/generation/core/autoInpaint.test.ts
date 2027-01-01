import { seedArchitectureCapabilities } from '@features/models/core/architectureCapabilities.testing';
import { describe, expect, it } from 'vitest';

import type { AutoInpaintRule, MainModelConfig } from './types';

import {
  createAutoInpaintRule,
  getAutoInpaintIssues,
  getAutoInpaintRulePrompt,
  MAX_AUTO_INPAINT_RULES,
  normalizeAutoInpaintRules,
} from './autoInpaint';
import { getDefaultGenerateSettings } from './baseGenerationPolicies';
import { AUTO_INPAINT_DETECTORS, autoInpaintRules } from './graphCoverage.testing';
import { normalizeGenerateSettings } from './settings';

seedArchitectureCapabilities();

const model: MainModelConfig = { base: 'sdxl', key: 'sdxl', name: 'SDXL', type: 'main' };
const [classRule, textRule] = autoInpaintRules() as [AutoInpaintRule, AutoInpaintRule];

describe('auto inpaint settings', () => {
  it('reads as off and empty from settings that predate it', () => {
    const {
      autoInpaintEnabled: _enabled,
      autoInpaintRules: _rules,
      autoInpaintSaveOriginal: _saveOriginal,
      ...stored
    } = getDefaultGenerateSettings(model);

    expect(normalizeGenerateSettings(stored)).toMatchObject({
      autoInpaintEnabled: false,
      autoInpaintRules: [],
      autoInpaintSaveOriginal: false,
    });
  });

  it('repairs stored rules field by field and cuts them at the limit', () => {
    const rules = normalizeAutoInpaintRules([
      'not a rule',
      { detector: { key: 'incomplete' }, id: 'same', maxObjects: 99, scoreThreshold: 'high', strength: -1 },
      { id: 'same' },
      {},
      {},
      {},
    ]);

    expect(rules).toHaveLength(MAX_AUTO_INPAINT_RULES);
    expect(rules[0]).toEqual({
      detector: null,
      id: 'same',
      labels: [],
      maxObjects: 32,
      outline: false,
      prompt: '',
      scoreThreshold: 0.4,
      strength: 0.05,
      text: '',
      useMainPrompt: false,
    });
    expect(new Set(rules.map((rule) => rule.id)).size).toBe(rules.length);
  });

  it('starts a new rule on faces where the detector knows them', () => {
    const detector = { ...AUTO_INPAINT_DETECTORS[0]!, labels: ['hand', 'Face'] };

    expect(createAutoInpaintRule([detector])).toMatchObject({ labels: ['Face'], strength: 0.4 });
    expect(createAutoInpaintRule([])).toMatchObject({ detector: null, labels: [] });
  });
});

describe('auto inpaint rule prompt', () => {
  it.each([
    ['its own text', { ...classRule, prompt: ' sharp eyes ' }, { source: 'own', text: 'sharp eyes' }],
    ['the main prompt where asked', textRule, { source: 'main' }],
    ['the only class', { ...classRule, labels: ['hand'], prompt: '' }, { source: 'class', text: 'hand' }],
    ['the only phrase', { ...textRule, useMainPrompt: false }, { source: 'class', text: 'button' }],
    ['each hit among several classes', { ...classRule, prompt: '' }, { source: 'hitClass' }],
    ['each hit among several phrases', { ...textRule, text: 'a, b', useMainPrompt: false }, { source: 'hitClass' }],
  ])('is %s', (_name, rule, expected) => {
    expect(getAutoInpaintRulePrompt(rule)).toEqual(expected);
  });
});

describe('auto inpaint issues', () => {
  const keys = (rules: AutoInpaintRule[], overrides = {}) =>
    getAutoInpaintIssues(
      model,
      { ...getDefaultGenerateSettings(model), autoInpaintEnabled: true, autoInpaintRules: rules, ...overrides },
      AUTO_INPAINT_DETECTORS
    ).map((issue) => [issue.messageKey?.replace('widgets.generate.issues.', ''), issue.target?.autoInpaintRuleId]);

  it('names the rule that cannot run and why', () => {
    expect(keys([])).toEqual([['autoInpaintNoRule', undefined]]);
    expect(
      keys([
        { ...classRule, detector: null, id: 'a' },
        { ...classRule, detector: { ...classRule.detector!, key: 'gone' }, id: 'b' },
        { ...classRule, id: 'c', labels: [] },
        { ...textRule, id: 'd', text: ' ' },
      ])
    ).toEqual([
      ['autoInpaintNoDetector', 'a'],
      ['autoInpaintDetectorNotInstalled', 'b'],
      ['autoInpaintNoClass', 'c'],
      ['autoInpaintNoText', 'd'],
    ]);
    expect(keys([{ ...classRule, id: 'e', labels: ['tail'] }])).toEqual([['autoInpaintUnknownClass', 'e']]);
  });

  it('reports nothing while it is off or the model cannot run it', () => {
    expect(keys([], { autoInpaintEnabled: false })).toEqual([]);
    expect(
      getAutoInpaintIssues(
        { ...model, base: 'sd-3' },
        { ...getDefaultGenerateSettings(model), autoInpaintEnabled: true }
      )
    ).toEqual([]);
  });
});
