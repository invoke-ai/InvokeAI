import { Icon, Menu, Portal } from '@chakra-ui/react';
import { useGenerationUi } from '@features/generation/ui/GenerationUiContext';
import { IconButton } from '@platform/ui/Button';
import { MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { TableOfContentsIcon } from 'lucide-react';
import { Activity, useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import { getPanelSections, revealPanelSection, usePanelSections } from './sectionPanel';

const JUMP_MENU_POSITIONING = { placement: 'bottom-end' } as const;

const JumpMenuItems = ({ panelId }: { panelId: string }) =>
  usePanelSections(panelId).map((section) => (
    <Menu.Item key={section.key} value={section.key}>
      {section.label}
    </Menu.Item>
  ));

/**
 * A widget header's list of its panel's sections, in order. Choosing one opens it when folded, brings it to the top of
 * the panel and focuses its title. Hidden while the panel shows fewer than two sections.
 */
export const GenerationSectionJumpMenu = ({ panelId }: { panelId: string | undefined }) => {
  const { t } = useTranslation();
  const ids = useTooltipTriggerIds();
  const sectionCount = usePanelSections(panelId).length;
  const ui = useGenerationUi();
  const handleSelect = useCallback(
    ({ value }: { value: string }) => {
      const section = panelId && getPanelSections(panelId).find((entry) => entry.key === value);

      if (section) {
        revealPanelSection(section, ui.sectionPreferences.setSectionsOpen);
      }
    },
    [panelId, ui]
  );

  if (panelId === undefined) {
    return null;
  }

  const label = t('widgets.generate.jumpToSection');

  // Kept while the panel is hidden and lists no sections, so its return does not rebuild the menu.
  return (
    <Activity mode={sectionCount < 2 ? 'hidden' : 'visible'}>
      <Menu.Root ids={ids} lazyMount positioning={JUMP_MENU_POSITIONING} unmountOnExit onSelect={handleSelect}>
        <Menu.Trigger asChild>
          <Tooltip content={label} ids={ids}>
            <IconButton aria-label={label} color="fg.muted" size="sm" variant="ghost">
              <Icon as={TableOfContentsIcon} boxSize="3.5" />
            </IconButton>
          </Tooltip>
        </Menu.Trigger>
        <Portal>
          <Menu.Positioner>
            <MenuContent>
              <JumpMenuItems panelId={panelId} />
            </MenuContent>
          </Menu.Positioner>
        </Portal>
      </Menu.Root>
    </Activity>
  );
};
