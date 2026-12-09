import { Grid, GridItem, HStack } from '@chakra-ui/react';
import { PaletteButton } from '@workbench/palette/PaletteButton';
import { SettingsDialogHost } from '@workbench/settings/SettingsDialogHost';
import { useWorkbenchPreferenceSelector } from '@workbench/settings/store';
import { WidgetsDialog } from '@workbench/shell/WidgetsDialog';

import { AppMenu } from './AppMenu';
import { InvocationCluster } from './InvocationCluster';
import { LayoutPresetAdminDialogs } from './LayoutPresetAdminDialogs';
import { LayoutPresetManagerDialog } from './LayoutPresetManagerDialog';
import { LayoutPresetStrip } from './LayoutPresetStrip';
import { ProjectSwitcher } from './ProjectSwitcher';
import { TopbarProgressRail } from './TopbarProgressRail';

// Mirror the app-menu track at the opposite edge so the presets stay centered.
const TOPBAR_COLUMNS = '3.25rem minmax(0, 1fr) auto minmax(0, 1fr) 3.25rem';

export const TopBar = () => {
  const swapTopBarControls = useWorkbenchPreferenceSelector((preferences) => preferences.swapTopBarControls);
  const projectControls = (
    <HStack
      key="project-controls"
      gap="0.5"
      gridColumn={swapTopBarControls ? '4 / 6' : '2'}
      gridRow="1"
      justify={swapTopBarControls ? 'end' : 'start'}
      minW="0"
    >
      <ProjectSwitcher />
      {/* The palette's own button, beside the project, so its shortcut is not the only way in. */}
      <PaletteButton />
    </HStack>
  );
  const invocationControls = (
    <HStack
      key="invocation-controls"
      gridColumn={swapTopBarControls ? '2' : '4 / 6'}
      gridRow="1"
      justify={swapTopBarControls ? 'start' : 'end'}
      minW="0"
    >
      <InvocationCluster />
    </HStack>
  );

  return (
    <>
      <Grid
        alignItems="center"
        as="header"
        bg="bg.subtle"
        borderBottomWidth="1px"
        borderColor="border.subtle"
        flexShrink={0}
        columnGap="0.5"
        gridTemplateColumns={TOPBAR_COLUMNS}
        h="44px"
        // Positioning context for the progress rail, which overlays the bottom border rather than taking a row of its
        // own.
        position="relative"
        px="1.5"
        w="full"
      >
        <GridItem gridColumn="1" gridRow="1" minW="0">
          <AppMenu />
        </GridItem>

        {/* Keyed siblings keep the control instances mounted while their DOM order changes. */}
        {swapTopBarControls ? invocationControls : projectControls}

        <GridItem gridColumn="3" gridRow="1" mx="1.5" minW="0">
          <LayoutPresetStrip />
        </GridItem>

        {swapTopBarControls ? projectControls : invocationControls}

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
};
