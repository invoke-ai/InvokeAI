import type { WidgetContributionSource } from '@workbench/widgetContracts';

import { isModalPresent } from '@platform/ui/modalPresence';
import { isToastActivationKeyEvent } from '@platform/ui/toaster';
import { useWorkbenchFocusTarget } from '@workbench/focusRegions';
import { useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { areWidgetPlacementProjectsEqual, getWidgetPlacementProject } from '@workbench/widgetPlacementMeta';
import { useActiveProjectSelector, useWorkbenchExtensions } from '@workbench/WorkbenchContext';
import { useEffect, useEffectEvent, useMemo, useSyncExternalStore } from 'react';
import { tinykeys } from 'tinykeys';

import type { RegisteredHotkey } from './types';

import { firstPartyHotkeyCatalog } from './catalog';
import { useExtensionHotkeyDefinitions } from './extensionHotkeys';
import { useRegisterFirstPartyCommands } from './firstPartyCommands';
import { toTinykeysBindings } from './keys';
import { applyCustomHotkeys, resolveHotkey } from './resolve';
import { getHotkeyTargetWidget, resolveHotkeyTarget } from './targetWidget';

export const getHotkeyExecutionSource = (
  hotkey: Pick<RegisteredHotkey, 'scope' | 'source'>,
  activeSource: WidgetContributionSource | null
): WidgetContributionSource | null => (hotkey.scope.kind === 'global' ? (hotkey.source ?? null) : activeSource);

/** Claimed bindings suppress browser defaults unless preventDefault is explicitly false. */
export const shouldPreventHotkeyDefault = (hotkey: RegisteredHotkey | null): boolean =>
  hotkey !== null && hotkey.preventDefault !== false;

export const WorkbenchHotkeyRuntime = () => {
  useRegisterFirstPartyCommands();

  const { commands: commandApi, stores } = useWorkbenchExtensions();
  const commandContributions = useSyncExternalStore(
    stores.commands.subscribe,
    stores.commands.list,
    stores.commands.list
  );
  const customHotkeys = useWorkbenchPreferenceSelector((preferences) => preferences.customHotkeys);
  const hotkeyLayout = useWorkbenchPreferenceSelector((preferences) => preferences.hotkeyLayout) ?? 'us';
  const project = useActiveProjectSelector(getWidgetPlacementProject, areWidgetPlacementProjectsEqual);
  const extensionHotkeys = useExtensionHotkeyDefinitions();
  const getFocusTarget = useWorkbenchFocusTarget();

  const registeredHotkeys = useMemo(() => {
    // The catalog lists every binding a widget can contribute, mounted or not. A row binds only while its command has a
    // handler, so a key nothing is handling keeps its browser meaning; and a mounted widget's own contribution of the
    // same id replaces the row, so one binding answers with the widget's scope and flags.
    const handledCommandIds = new Set(commandContributions.map(({ id }) => id));
    const contributedIds = new Set(extensionHotkeys.map(({ id }) => id));
    const firstPartyHotkeys = firstPartyHotkeyCatalog
      .filter((hotkey) => handledCommandIds.has(hotkey.commandId) && !contributedIds.has(hotkey.id))
      .map((hotkey) => applyCustomHotkeys(hotkey, customHotkeys, hotkeyLayout));
    const widgetHotkeys = extensionHotkeys.map((hotkey) => applyCustomHotkeys(hotkey, customHotkeys, hotkeyLayout));

    return [...firstPartyHotkeys, ...widgetHotkeys];
  }, [commandContributions, customHotkeys, extensionHotkeys, hotkeyLayout]);

  const executeHotkey = useEffectEvent((hotkey: RegisteredHotkey, source: WidgetContributionSource | null) => {
    void commandApi.executeForSource(hotkey.commandId, getHotkeyExecutionSource(hotkey, source));
  });

  const handleHotkey = useEffectEvent((event: KeyboardEvent, matchedKey: string): void | false => {
    // A focused toast button keeps its activation keys; no shortcut, however scoped, takes them.
    if (isToastActivationKeyEvent(event)) {
      return;
    }

    const { source, ...target } = resolveHotkeyTarget({
      focusTarget: getFocusTarget(),
      project,
      targetWidget: getHotkeyTargetWidget(event.target),
    });
    const hotkey = resolveHotkey({
      context: { ...target, isModalPresent: isModalPresent(event), projectId: project.projectId ?? '' },
      event,
      hotkeys: registeredHotkeys,
      matchedKey,
    });

    if (!hotkey) {
      return false;
    }

    if (shouldPreventHotkeyDefault(hotkey)) {
      event.preventDefault();
    }

    if (event.repeat && hotkey.ignoreRepeat) {
      return;
    }

    executeHotkey(hotkey, source);
  });

  useEffect(() => {
    const bindings = toTinykeysBindings(
      registeredHotkeys.flatMap((hotkey) => hotkey.keys),
      (event, key) => handleHotkey(event, key)
    );

    if (Object.keys(bindings).length === 0) {
      return;
    }

    return tinykeys(window, bindings, { ignore: () => false });
  }, [registeredHotkeys]);

  return null;
};
