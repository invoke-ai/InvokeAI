import openapi from '@api/openapi.json';
import { parseOpenApiToTemplates } from '@features/workflow/data/templates';
import { describe, expect, it } from 'vitest';

import type { WorkflowInvocationNode } from './types';

import { getNodeInputTemplate, getNodeInputTemplates } from './inputTemplates';
import { getNodeSettingChecked, getShownNodeSettingNames, nodeOffersSetting } from './nodeSettings';

const templates = parseOpenApiToTemplates(openapi);

const makeNode = (type: string, overrides: Partial<WorkflowInvocationNode['data']> = {}): WorkflowInvocationNode => ({
  data: {
    inputs: {},
    isIntermediate: false,
    isOpen: true,
    label: '',
    nodePack: 'invokeai',
    notes: '',
    type,
    useCache: true,
    version: '1.0.0',
    ...overrides,
  },
  id: type,
  position: { x: 0, y: 0 },
  type: 'invocation',
});

describe('node settings', () => {
  it('are offered by executable nodes with an image output only', () => {
    expect(nodeOffersSetting(templates.blank_image, 'use_cache')).toBe(true);
    expect(nodeOffersSetting(templates.blank_image, 'is_intermediate')).toBe(true);
    // No image output, a batch node (never compiled), the placeholder `image` node, and a name that is no setting.
    expect(nodeOffersSetting(templates.boolean, 'use_cache')).toBe(false);
    expect(nodeOffersSetting(templates.image_batch, 'is_intermediate')).toBe(false);
    expect(nodeOffersSetting(templates.image, 'is_intermediate')).toBe(false);
    expect(nodeOffersSetting(templates.blank_image, 'width')).toBe(false);
    expect(nodeOffersSetting(undefined, 'use_cache')).toBe(false);
  });

  it('resolve as boolean inputs by name, without becoming template inputs', () => {
    const node = makeNode('blank_image');
    const template = templates.blank_image;

    expect(getNodeInputTemplate(node, template, 'use_cache')?.type.name).toBe('BooleanField');
    expect(getNodeInputTemplate(node, template, 'is_intermediate')?.type.name).toBe('BooleanField');
    expect(getNodeInputTemplate(makeNode('boolean'), templates.boolean, 'use_cache')).toBeUndefined();
    expect(getNodeInputTemplates(node, template).map((input) => input.name)).not.toContain('use_cache');
    expect(getNodeInputTemplates(node, template).map((input) => input.name)).not.toContain('is_intermediate');
  });

  it('show Save to Gallery inverted, and Use cache to administrators or while an edge feeds it', () => {
    expect(getNodeSettingChecked(makeNode('blank_image', { isIntermediate: true }), 'is_intermediate')).toBe(false);
    expect(getNodeSettingChecked(makeNode('blank_image', { isIntermediate: false }), 'is_intermediate')).toBe(true);
    expect(getShownNodeSettingNames(templates.blank_image, true, [])).toEqual(['use_cache', 'is_intermediate']);
    expect(getShownNodeSettingNames(templates.blank_image, false, [])).toEqual(['is_intermediate']);
    expect(getShownNodeSettingNames(templates.blank_image, false, ['use_cache'])).toEqual([
      'use_cache',
      'is_intermediate',
    ]);
  });
});
