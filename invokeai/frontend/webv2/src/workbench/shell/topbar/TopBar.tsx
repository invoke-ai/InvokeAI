import { Box, HStack, type SystemStyleObject } from '@chakra-ui/react';
import { HORIZONTAL_SCROLL_STRIP_CSS, markHiddenEdges } from '@platform/ui/scrollStripEdges';
import { PaletteButton } from '@workbench/palette/PaletteButton';
import { SettingsDialogHost } from '@workbench/settings/SettingsDialogHost';
import { WidgetsDialog } from '@workbench/shell/WidgetsDialog';

import { AppMenu } from './AppMenu';
import { InvocationCluster } from './InvocationCluster';
import { LayoutPresetAdminDialogs } from './LayoutPresetAdminDialogs';
import { LayoutPresetManagerDialog } from './LayoutPresetManagerDialog';
import { LayoutPresetStrip } from './LayoutPresetStrip';
import { ProjectSwitcher } from './ProjectSwitcher';
import { HIDE_BELOW_MOBILE_WIDTH } from './topbarBreakpoints';
import { TopbarProgressRail } from './TopbarProgressRail';

/** Desktop centers presets in a 3-column grid; narrow viewports scroll horizontally so controls never crush. */
const TOPBAR_STRIP_CSS: SystemStyleObject = {
  alignItems: 'center',
  display: 'grid',
  gap: '2',
  gridTemplateColumns: 'minmax(0, 1fr) auto minmax(0, 1fr)',
  h: 'full',
  px: '1.5',
  w: 'full',
  '@media (max-width: 767px)': {
    ...HORIZONTAL_SCROLL_STRIP_CSS,
    display: 'flex',
    flexWrap: 'nowrap',
    gap: '1.5',
    px: '1',
    '& > *': {
      flexShrink: 0,
    },
  },
};

export const TopBar = () => (
  <>
    <Box
      as="header"
      bg="bg.subtle"
      borderBottomWidth="1px"
      borderColor="border.subtle"
      flexShrink={0}
      h="44px"
      // Positioning context for the progress rail, which overlays the bottom border rather than taking a row of its
      // own.
      position="relative"
      w="full"
    >
      <Box css={TOPBAR_STRIP_CSS} ref={markHiddenEdges}>
        <HStack gap="0.5" minW="0">
          <AppMenu />
          <ProjectSwitcher />
          {/* The palette's own button, beside the project, so its shortcut is not the only way in. */}
          <Box css={HIDE_BELOW_MOBILE_WIDTH}>
            <PaletteButton />
          </Box>
        </HStack>

        <LayoutPresetStrip />

        <InvocationCluster />
      </Box>

      <TopbarProgressRail />
    </Box>
    {/* Dialog hosts, not controls: every surface that can open one writes to a store, so the body cannot belong to
        whichever trigger happens to be mounted. */}
    <LayoutPresetManagerDialog />
    <LayoutPresetAdminDialogs />
    <SettingsDialogHost />
    <WidgetsDialog />
  </>
);
