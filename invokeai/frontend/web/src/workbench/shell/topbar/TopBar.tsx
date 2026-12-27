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
import { TOPBAR_NARROW_MEDIA } from './topbarBreakpoints';
import { TopbarProgressRail } from './TopbarProgressRail';

/**
 * Equal side columns center the presets whatever the project's name. Narrow, the sides never shrink below their
 * controls: the presets drift off center, then scroll, and on a phone the whole bar scrolls.
 */
const TOPBAR_COLUMNS_CSS = {
  gridTemplateColumns: 'minmax(0, 1fr) auto minmax(0, 1fr)',
  [TOPBAR_NARROW_MEDIA]: {
    gridTemplateColumns: 'minmax(max-content, 1fr) minmax(7rem, auto) minmax(max-content, 1fr)',
    overflowX: 'auto',
    overflowY: 'hidden',
    scrollbarWidth: 'none',
  },
} as const;

export const TopBar = () => (
  <>
    {/* Positions the progress rail, which overlays the bar's bottom border and stays put while the bar scrolls. */}
    <Box flexShrink={0} position="relative" w="full">
      <Grid
        alignItems="center"
        as="header"
        bg="bg.subtle"
        borderBottomWidth="1px"
        borderColor="border.subtle"
        css={TOPBAR_COLUMNS_CSS}
        gap="2"
        h="44px"
        px="1.5"
        w="full"
      >
        <HStack gap="0.5" minW="0">
          <AppMenu />
          <ProjectSwitcher />
          {/* The palette's own button, beside the project, so its shortcut is not the only way in. */}
          <PaletteButton />
        </HStack>

        <LayoutPresetStrip />

        <InvocationCluster />
      </Grid>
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
