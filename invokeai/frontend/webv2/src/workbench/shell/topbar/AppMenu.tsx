import type { DonationMenuItemProps } from '@workbench/shell/DonationMenuItem';

import { Badge, Box, chakra, HStack, Icon, Menu, Portal } from '@chakra-ui/react';
import { useCapabilities } from '@features/identity';
import { getQueueSummary } from '@features/queue/contracts';
import { APP_VERSION, DOCS_URL } from '@platform/runtime/appMetadata';
import { IconButton } from '@platform/ui/Button';
import { InvokeMark } from '@platform/ui/InvokeMark';
import { MenuContent, MenuHeadingGroup } from '@platform/ui/Menu';
import { Tooltip } from '@platform/ui/Tooltip';
import { DiscordIcon, LightbulbFilamentIcon } from '@platform/ui/VendoredIcon';
import { useQueryClient } from '@tanstack/react-query';
import { useNavigate } from '@tanstack/react-router';
import { OPEN_COMMAND_PALETTE_HOTKEY } from '@workbench/hotkeys/catalog';
import { ShortcutKeycaps } from '@workbench/hotkeys/keyGlyphs';
import { useShortcutBinding } from '@workbench/hotkeys/useShortcutBinding';
import { openCommandPaletteFrom } from '@workbench/palette/paletteStore';
import { openWorkbenchSettings } from '@workbench/settings/settingsDialogStore';
import { openWhatsNew } from '@workbench/shell/whatsNewStore';
import { openWidgetsDialogFrom } from '@workbench/shell/widgetsDialogStore';
import {
  useActiveProjectId,
  useActiveProjectSelector,
  useWorkbenchCommands,
  useWorkbenchQueries,
} from '@workbench/WorkbenchContext';
import { useIsCustomizing } from '@workbench/workspace/useStructureLock';
import { useWorkspaceOpen } from '@workbench/workspace/useWorkspaceOpen';
import { startCustomizing } from '@workbench/workspace/workspaceNavigation';
import {
  BookOpenTextIcon,
  BlocksIcon,
  BoxIcon,
  FolderIcon,
  HouseIcon,
  LayoutGridIcon,
  ListOrderedIcon,
  PencilRulerIcon,
  SearchIcon,
  SettingsIcon,
  TypeIcon,
  UsersIcon,
} from 'lucide-react';
import { useCallback, useRef, useState, type ComponentType, type ElementType } from 'react';
import { useTranslation } from 'react-i18next';

import { TopbarMenuChevron } from './TopbarMenuChevron';

const MENU_POSITIONING = { placement: 'bottom-start' } as const;
const DISCORD_URL = 'https://discord.gg/ZmtBAhwWhy';
// Loaded on trigger hover or focus, so neither the chunk nor its request is part of route startup.
const loadDonationMenuItem = () => import('@workbench/shell/DonationMenuItem');

export const AppMenu = () => {
  const { t } = useTranslation();
  const { canManageModels, canManageNodes, canManageUsers } = useCapabilities();
  const navigate = useNavigate();
  const projectId = useActiveProjectId();
  const open = useWorkspaceOpen();
  const queuedCount = useActiveProjectSelector((project) => getQueueSummary(project.queue.items).total);

  const openLaunchpad = useCallback(() => {
    void navigate({ to: '/' });
  }, [navigate]);
  const openProjects = useCallback(() => {
    void navigate({ to: '/projects' });
  }, [navigate]);
  const openModels = useCallback(() => {
    void navigate({ search: { project: projectId }, to: '/models' });
  }, [navigate, projectId]);
  const openNodes = useCallback(() => {
    void navigate({ to: '/nodes' });
  }, [navigate]);
  const openFonts = useCallback(() => {
    void navigate({ to: '/fonts' });
  }, [navigate]);
  const openUsers = useCallback(() => {
    void navigate({ to: '/users' });
  }, [navigate]);
  const openQueue = useCallback(() => open({ typeId: 'queue' }), [open]);
  const triggerRef = useRef<HTMLButtonElement>(null);
  // The menu item is gone once a dialog it opened closes; focus returns to the menu's own button.
  const getTrigger = useCallback(() => triggerRef.current, []);
  const openSettings = useCallback(() => openWorkbenchSettings(undefined, triggerRef.current ?? undefined), []);
  const openPalette = useCallback(() => openCommandPaletteFrom(triggerRef.current), []);
  const openWidgets = useCallback(() => openWidgetsDialogFrom(getTrigger), [getTrigger]);
  const commands = useWorkbenchCommands();
  const queries = useWorkbenchQueries();
  const isCustomizing = useIsCustomizing();
  const customize = useCallback(
    () => startCustomizing({ commands, queries }, { returnFocus: getTrigger }),
    [commands, getTrigger, queries]
  );
  const queryClient = useQueryClient();
  // Rendered only once loaded: a lazy() boundary would suspend on open and React delays its reveal, shifting rows.
  const [DonationMenuItem, setDonationMenuItem] = useState<ComponentType<DonationMenuItemProps> | null>(null);
  const preloadDonationMenuItem = useCallback(() => {
    void loadDonationMenuItem().then(
      (module) => {
        setDonationMenuItem(() => module.DonationMenuItem);
        return module.prefetchDonationMenuItem(queryClient);
      },
      () => undefined
    );
  }, [queryClient]);
  // Assistive technology can activate the trigger with a bare click, without hovering or focusing it first.
  const handleOpenChange = useCallback(
    ({ open }: { open: boolean }) => {
      if (open) {
        preloadDonationMenuItem();
      }
    },
    [preloadDonationMenuItem]
  );

  return (
    <Menu.Root lazyMount positioning={MENU_POSITIONING} onOpenChange={handleOpenChange}>
      <Menu.Trigger asChild>
        <IconButton
          ref={triggerRef}
          aria-label={t('topbar.appMenu.open')}
          className="group"
          pe="1.5"
          size="lg"
          variant="ghost"
          onFocus={preloadDonationMenuItem}
          onPointerEnter={preloadDonationMenuItem}
        >
          <AppMenuGlyph />
        </IconButton>
      </Menu.Trigger>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="15rem">
            <MenuHeadingGroup label="Invoke" trailing={`v${APP_VERSION}`}>
              <Menu.Item value="launchpad" onClick={openLaunchpad}>
                <Icon as={HouseIcon} boxSize="3.5" />
                <Menu.ItemText>{t('topbar.appMenu.launchpad')}</Menu.ItemText>
              </Menu.Item>
              <ShortcutMenuItem
                commandId="app.openSettings"
                icon={SettingsIcon}
                label={t('common.settings')}
                value="settings"
                onClick={openSettings}
              />
              <ShortcutMenuItem
                commandId={OPEN_COMMAND_PALETTE_HOTKEY.commandId}
                icon={SearchIcon}
                label={t('commandPalette.buttonLabel')}
                value="command-palette"
                onClick={openPalette}
              />
            </MenuHeadingGroup>
            <Menu.Separator />
            <Menu.ItemGroup>
              <Menu.ItemGroupLabel>{t('topbar.appMenu.manage')}</Menu.ItemGroupLabel>
              <Menu.Item value="projects" onClick={openProjects}>
                <Icon as={FolderIcon} boxSize="3.5" />
                <Menu.ItemText>{t('launchpad.sections.projects')}</Menu.ItemText>
              </Menu.Item>
              {canManageModels ? (
                <Menu.Item value="models" onClick={openModels}>
                  <Icon as={BoxIcon} boxSize="3.5" />
                  <Menu.ItemText>{t('launchpad.sections.models')}</Menu.ItemText>
                </Menu.Item>
              ) : null}
              {canManageNodes ? (
                <Menu.Item value="nodes" onClick={openNodes}>
                  <Icon as={BlocksIcon} boxSize="3.5" />
                  <Menu.ItemText>{t('launchpad.sections.nodes')}</Menu.ItemText>
                </Menu.Item>
              ) : null}
              <Menu.Item value="fonts" onClick={openFonts}>
                <Icon as={TypeIcon} boxSize="3.5" />
                <Menu.ItemText>{t('launchpad.sections.fonts')}</Menu.ItemText>
              </Menu.Item>
              {canManageUsers ? (
                <Menu.Item value="users" onClick={openUsers}>
                  <Icon as={UsersIcon} boxSize="3.5" />
                  <Menu.ItemText>{t('launchpad.sections.users')}</Menu.ItemText>
                </Menu.Item>
              ) : null}
              <Menu.Item value="queue" onClick={openQueue}>
                <Icon as={ListOrderedIcon} boxSize="3.5" />
                <Menu.ItemText>{t('widgets.labels.queue')}</Menu.ItemText>
                {queuedCount > 0 ? (
                  <Badge colorPalette="accent" fontSize="xs" ms="auto" variant="surface">
                    {queuedCount}
                  </Badge>
                ) : null}
              </Menu.Item>
              <Menu.Item value="widgets" onClick={openWidgets}>
                <Icon as={LayoutGridIcon} boxSize="3.5" />
                <Menu.ItemText>{t('shell.widgets.menuItem')}</Menu.ItemText>
              </Menu.Item>
              {isCustomizing ? null : (
                <ShortcutMenuItem
                  commandId="app.customizeWorkspace"
                  icon={PencilRulerIcon}
                  label={t('shell.workspace.customizeWorkspace')}
                  value="customize-workspace"
                  onClick={customize}
                />
              )}
            </Menu.ItemGroup>
            {DonationMenuItem ? <DonationMenuItem separated /> : null}
            <Menu.Separator />
            <HStack gap="0.5" px="0" py="0">
              <AppMenuAction
                icon={LightbulbFilamentIcon}
                label={t('whatsNew.whatsNewInInvoke')}
                value="whats-new"
                onClick={openWhatsNew}
              />
              <AppMenuLink
                href={DOCS_URL}
                icon={BookOpenTextIcon}
                label={t('topbar.appMenu.documentation')}
                value="documentation"
              />
              <AppMenuLink href={DISCORD_URL} icon={DiscordIcon} label="Discord" value="discord" />
            </HStack>
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

const AppMenuGlyph = () => (
  <HStack gap="0" role="presentation">
    <Box alignItems="center" display="flex" justifyContent="center" w="8">
      <InvokeMark size={14} />
    </Box>
    <TopbarMenuChevron />
  </HStack>
);

/** An app-level item with its effective shortcut: a remapped or unbound shortcut is never advertised as working. */
const ShortcutMenuItem = ({
  commandId,
  icon,
  label,
  onClick,
  value,
}: {
  commandId: string;
  icon: ElementType;
  label: string;
  onClick: () => void;
  value: string;
}) => {
  const shortcut = useShortcutBinding(commandId);

  return (
    // The keycaps stay out of the name ("Settings", not "Settingsctrl,"); aria-keyshortcuts announces the binding.
    <Menu.Item aria-keyshortcuts={shortcut?.aria} value={value} onClick={onClick}>
      <Icon as={icon} boxSize="3.5" />
      <Menu.ItemText>{label}</Menu.ItemText>
      {shortcut ? (
        <Menu.ItemCommand aria-hidden>
          <ShortcutKeycaps parts={shortcut.parts} />
        </Menu.ItemCommand>
      ) : null}
    </Menu.Item>
  );
};

const FOOTER_ITEM_PROPS = {
  alignItems: 'center',
  flex: '0 0 auto',
  h: 'control.md',
  justifyContent: 'center',
  minW: 'control.md',
  p: '0',
  w: 'control.md',
} as const;

const AppMenuAction = ({
  icon,
  label,
  onClick,
  value,
}: {
  /** Lucide for generic actions, a vendored glyph where one is kept for continuity. */
  icon: ElementType;
  label: string;
  onClick: () => void;
  value: string;
}) => (
  <Menu.Item {...FOOTER_ITEM_PROPS} aria-label={label} value={value} onClick={onClick}>
    <Tooltip content={label} showArrow>
      <Box alignItems="center" display="flex" h="full" justifyContent="center" w="full">
        <Icon as={icon} boxSize="3.5" />
      </Box>
    </Tooltip>
  </Menu.Item>
);

const AppMenuLink = ({
  href,
  icon,
  label,
  value,
}: {
  href: string;
  /** Lucide for generic destinations, a brand mark where the destination has one. */
  icon: ElementType;
  label: string;
  value: string;
}) => (
  <Menu.Item {...FOOTER_ITEM_PROPS} aria-label={label} asChild value={value}>
    <chakra.a href={href} rel="noreferrer" target="_blank">
      <Tooltip content={label} showArrow>
        <Box alignItems="center" display="flex" h="full" justifyContent="center" w="full">
          <Icon as={icon} boxSize="3.5" />
        </Box>
      </Tooltip>
    </chakra.a>
  </Menu.Item>
);
