import { describe, expect, it } from 'vitest';

import {
  LAYER_EDITOR_PANE_DEFAULTS,
  layoutAfterToolPick,
  readLayerEditorPaneLayout,
  shownLayerEditorPane,
} from './editorPaneLayout';

describe('layer editor pane layout', () => {
  it('reads the retired Properties pane as the Tool pane and anything unknown as the default', () => {
    const read = (activePane: unknown) => readLayerEditorPaneLayout({ editorPanes: { activePane } }).activePane;
    expect(read('properties')).toBe('tool');
    expect(read('colour')).toBe('layer');
    expect(read('transform')).toBe('transform');
  });

  it('brings the Tool pane forward only for a tool with settings, leaving Transform on its own pane', () => {
    const on = (activePane: 'layer' | 'transform' | 'overview', isCollapsed = false) => ({
      ...LAYER_EDITOR_PANE_DEFAULTS,
      activePane,
      isCollapsed,
    });
    const overview = on('overview');
    expect(layoutAfterToolPick(overview, 'view', false)).toBe(overview);
    const transform = on('transform');
    expect(layoutAfterToolPick(transform, 'transform', true)).toBe(transform);
    expect(layoutAfterToolPick(transform, 'brush', true)).toEqual({ ...transform, activePane: 'tool' });
    expect(layoutAfterToolPick(on('layer', true), 'brush', true)).toEqual({ ...on('layer', true), activePane: 'tool' });
  });

  it('shows the chosen pane while it has content, else the other of Layer and Tool, else Overview', () => {
    const shown = (activePane: 'layer' | 'tool' | 'transform', layer: boolean, tool: boolean) =>
      shownLayerEditorPane({ ...LAYER_EDITOR_PANE_DEFAULTS, activePane }, { layer, tool, transform: layer });
    expect(shown('layer', true, false)).toBe('layer');
    expect(shown('layer', false, true)).toBe('tool');
    expect(shown('tool', true, false)).toBe('layer');
    expect(shown('tool', false, false)).toBe('overview');
    expect(shown('transform', false, true)).toBe('tool');
  });
});
