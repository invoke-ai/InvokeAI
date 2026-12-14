import type { WidgetRegion } from '@workbench/layoutContracts';

import { getLayoutPresetCommandTitleOverrides } from '@workbench/layoutPresetSnapshots';
import { getWidgetsForRegion } from '@workbench/widgetRegistry';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { createInitialWorkbenchState } from '@workbench/workbenchState';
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

  it('toggles Preview details, and shows Preview with them beside a Gallery covering its only tab', () => {
    const store = createWorkbenchStore();
    const { widgets } = store.commands;
    const project = () => store.getSnapshot().activeProject;
    const isDetailsOpen = () => getProjectWidgetValues(project(), 'preview').metadataOpen;
    const press = (region: WidgetRegion) =>
      toggleItemDetails({ focusTarget: { kind: 'region', region }, getWidgetsForRegion, project: project(), widgets });

    // Compose: Gallery in the right rail, Preview fronting the center, with the center Gallery behind it.
    press('right');
    expect(isDetailsOpen()).toBe(true);

    widgets.select({ projectId: project().id, region: 'center', widgetId: 'gallery:center' });
    press('center');

    expect(project().widgetRegions.center.activeInstanceId).toBe('gallery:center');
    expect(project().widgetRegions.right.activeInstanceId).toBe('preview');
    expect(isDetailsOpen()).toBe(true);

    press('center');
    expect(isDetailsOpen()).toBe(false);
  });
});
