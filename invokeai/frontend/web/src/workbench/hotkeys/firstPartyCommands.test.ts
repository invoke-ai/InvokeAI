import type { WorkbenchFocusTarget } from '@workbench/focusRegions';
import type { Project, WorkbenchState } from '@workbench/projectContracts';

import { WIDGET_REGIONS, type WidgetRegion } from '@workbench/layoutContracts';
import { getLayoutPresetCommandTitleOverrides } from '@workbench/layoutPresetSnapshots';
import { getWidgetsForRegion } from '@workbench/widgetRegistry';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
import { workbenchReducer } from '@workbench/workbenchState.testing';
import { createWorkbenchStore } from '@workbench/workbenchStore';
import { describe, expect, it } from 'vitest';

import { firstPartyHotkeyCatalog } from './catalog';
import {
  FIRST_PARTY_APP_COMMAND_IDS,
  FIRST_PARTY_COMMAND_IDS,
  FIRST_PARTY_IMAGE_RECALL_COMMAND_IDS,
  toggleItemDetails,
} from './firstPartyCommands';

const centrallyOwnedCommandIds = new Set(FIRST_PARTY_COMMAND_IDS);

describe('first-party hotkey commands', () => {
  it('uses the account names for built-in layout commands', () => {
    const initial = createInitialWorkbenchState();
    const account = {
      ...initial.account,
      layoutPresetMetadataOverrides: { compose: { label: 'Writing' } },
    };

    expect(getLayoutPresetCommandTitleOverrides(account, (name) => `${name} layout`)).toEqual({
      'app.selectComposePreset': 'Writing layout',
    });
  });

  it('registers handlers for every app and shared selected-image command', () => {
    const sharedSelectedImageCommands = new Set([
      'gallery.remix',
      'viewer.loadWorkflow',
      'viewer.recallAll',
      'viewer.recallPrompts',
      'viewer.recallSeed',
      'viewer.remix',
      'viewer.toggleMetadata',
      'viewer.useSize',
    ]);
    const expectedCentralCommands = new Set(
      firstPartyHotkeyCatalog
        .filter((hotkey) => hotkey.category === 'app' || sharedSelectedImageCommands.has(hotkey.commandId))
        .map((hotkey) => hotkey.commandId)
    );

    expect(centrallyOwnedCommandIds).toEqual(expectedCentralCommands);
    expect(new Set(FIRST_PARTY_COMMAND_IDS).size).toBe(FIRST_PARTY_COMMAND_IDS.length);
    expect(new Set(FIRST_PARTY_APP_COMMAND_IDS).size).toBe(FIRST_PARTY_APP_COMMAND_IDS.length);
    expect(new Set(FIRST_PARTY_IMAGE_RECALL_COMMAND_IDS).size).toBe(FIRST_PARTY_IMAGE_RECALL_COMMAND_IDS.length);
  });

  const pressDetailsKey = (state?: WorkbenchState) => {
    const store = createWorkbenchStore(state);
    const { widgets } = store.commands;
    const project = () => store.getSnapshot().activeProject;

    return {
      isDetailsOpen: () => getProjectWidgetValues(project(), 'preview').metadataOpen === true,
      press: (focusTarget: WorkbenchFocusTarget) =>
        toggleItemDetails({
          focusTarget,
          getWidgetsForRegion,
          project: project(),
          widgets,
        }),
      project,
      widgets,
    };
  };

  it('toggles Preview details where Preview shows, and reveals a tab it docks behind with them open', () => {
    const compose = pressDetailsKey();

    compose.press({ kind: 'region', region: 'right' });
    expect(compose.isDetailsOpen()).toBe(true);
    compose.press({ kind: 'region', region: 'right' });
    expect(compose.isDetailsOpen()).toBe(false);

    // Edit docks Preview behind Layers in the right rail; the Gallery is in the bottom panel.
    const edit = pressDetailsKey(
      workbenchReducer(createInitialWorkbenchState(), { presetId: 'edit', type: 'applyPreset' })
    );
    const regionsBefore = edit.project().widgetRegions;
    edit.press({ kind: 'region', region: 'bottom' });

    expect(edit.project().widgetRegions.right.activeInstanceId).toBe('preview');
    expect(edit.project().widgetRegions.center).toEqual(regionsBefore.center);
    expect(edit.isDetailsOpen()).toBe(true);
  });

  it('leaves a Preview docked only behind the pressed Gallery where it is', () => {
    const regionsHolding = (project: Project, instanceId: string) =>
      WIDGET_REGIONS.filter((region) => project.widgetRegions[region].instanceIds.includes(instanceId));
    const expectUnchanged = (key: ReturnType<typeof pressDetailsKey>, region: WidgetRegion) => {
      const before = key.project().widgetRegions;
      key.press({ kind: 'region', region });
      expect(key.project().widgetRegions).toEqual(before);
      expect(key.isDetailsOpen()).toBe(false);
    };

    // Compose's center Gallery in front of Preview.
    const center = pressDetailsKey();
    center.widgets.select({ projectId: center.project().id, region: 'center', widgetId: 'gallery:center' });
    expectUnchanged(center, 'center');
    expect(regionsHolding(center.project(), 'preview')).toEqual(['center']);

    // Gallery and Preview tabbed in the right rail.
    const rail = pressDetailsKey();
    rail.widgets.move({ fromRegion: 'center', instanceId: 'preview', toIndex: 3, toRegion: 'right' });
    rail.widgets.select({ projectId: rail.project().id, region: 'right', widgetId: 'gallery' });
    expectUnchanged(rail, 'right');
    expect(regionsHolding(rail.project(), 'preview')).toEqual(['right']);
  });

  it('keeps a floating Gallery the key was pressed in above a floating Preview', () => {
    const key = pressDetailsKey();
    key.widgets.float('preview', 'center');
    key.widgets.float('gallery', 'right');
    const isGalleryInFront = () => {
      const { gallery, preview } = key.project().floatingWidgets ?? {};
      return gallery!.stackOrder > preview!.stackOrder;
    };

    key.press({ instanceId: 'gallery', kind: 'floating' });
    expect(isGalleryInFront()).toBe(true);
    expect(key.isDetailsOpen()).toBe(true);

    // Unshading shows the details; it never toggles them away.
    key.widgets.setFloatingMode('preview', 'shaded');
    key.press({ instanceId: 'gallery', kind: 'floating' });
    expect(key.project().floatingWidgets?.preview?.mode).toBe('windowed');
    expect(isGalleryInFront()).toBe(true);
    expect(key.isDetailsOpen()).toBe(true);

    key.press({ kind: 'region', region: 'center' });
    expect(isGalleryInFront()).toBe(false);
    expect(key.isDetailsOpen()).toBe(false);
  });

  it.each(['docked', 'floating'])('changes nothing under a maximized Gallery covering a %s Preview', (placement) => {
    const key = pressDetailsKey();
    if (placement === 'floating') {
      key.widgets.float('preview', 'center');
    }
    key.widgets.float('gallery', 'right');
    key.widgets.setFloatingMode('gallery', 'maximized');
    const before = key.project();

    key.press({ instanceId: 'gallery', kind: 'floating' });

    expect(key.project()).toBe(before);
  });
});
