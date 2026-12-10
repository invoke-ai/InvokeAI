import { Box, Grid, HStack } from '@chakra-ui/react';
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

/** Use minmax(0,1fr) side columns to center presets independently of project-name width. */
const TOPBAR_COLUMNS = 'minmax(0, 1fr) auto minmax(0, 1fr)';
const TOPBAR_GAP = { base: '1', md: '2' } as const;
const TOPBAR_PX = { base: '1', md: '1.5' } as const;

export const TopBar = () => (
  <>
    <Grid
      alignItems="center"
      as="header"
      bg="bg.subtle"
      borderBottomWidth="1px"
      borderColor="border.subtle"
      flexShrink={0}
      gap={TOPBAR_GAP}
      gridTemplateColumns={TOPBAR_COLUMNS}
      h="44px"
      // Positioning context for the progress rail, which overlays the bottom border rather than taking a row of its
      // own.
      position="relative"
      px={TOPBAR_PX}
      w="full"
    >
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

      <TopbarProgressRail />
    </Grid>
    {/* Dialog hosts, not controls: every surface that can open one writes to a store, so the body cannot belong to
        whichever trigger happens to be mounted. */}
    <LayoutPresetManagerDialog />
    <LayoutPresetAdminDialogs />
    <SettingsDialogHost />
    <WidgetsDialog />
  </>
);
