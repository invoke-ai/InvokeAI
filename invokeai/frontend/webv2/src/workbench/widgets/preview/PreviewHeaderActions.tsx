import type { ViewerAutoSwitchMode } from '@workbench/settings/contracts';
import type { WidgetViewProps } from '@workbench/widgetContracts';

import { Box, HStack } from '@chakra-ui/react';
import {
  galleryImageItemToGalleryImage,
  getPersistedSelectedGalleryItemKeys,
  isGalleryImageItem,
} from '@features/gallery/contracts';
import { AutoSwitchMenu } from '@workbench/widgets/shared/AutoSwitchMenu';
import { getProjectWidgetValues } from '@workbench/widgetState';
import { useActiveProjectSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { useCallback, useMemo } from 'react';

import { useLivePreviewFollow } from './livePreviewFollow';
import { PreviewActionStrip } from './PreviewActionStrip';
import { PreviewDetailsPanel } from './PreviewDetailsPanel';
import { usePreviewHeaderContext, usePreviewStageContext, type PreviewZoomControls } from './previewHeaderStore';
import { getPreviewMetadataOpen } from './previewSettings';
import { PreviewZoomMenu } from './PreviewZoomMenu';

const Divider = () => <Box bg="border.subtle" flexShrink={0} h="4" w="1px" />;

const AUTO_SWITCH_POSITIONING = { placement: 'bottom-end' } as const;

/** Selection actions, then zoom, auto-switch and Details, sized by the view's published density. */
export const PreviewHeaderActions = (_props: WidgetViewProps) => {
  const livePreview = useLivePreviewFollow();
  const autoSwitch = useActiveProjectSelector((project) => project.settings.viewerAutoSwitch);
  const {
    actionItem,
    actions,
    cancelCompare,
    copyCurrentVideoFrame,
    getRegion,
    isVideoFrameCopyAvailable,
    openItemMenu,
    position,
    zoom,
  } = usePreviewHeaderContext();
  const { density, stageElement, zoom: zoomReadout } = usePreviewStageContext();
  const zoomControls = useMemo<PreviewZoomControls | null>(
    () => (zoom && zoomReadout ? { ...zoom, ...zoomReadout } : null),
    [zoom, zoomReadout]
  );
  const isDetailsOpen = useActiveProjectSelector((project) =>
    getPreviewMetadataOpen(getProjectWidgetValues(project, 'preview'))
  );
  const { account, gallery, widgets } = useWorkbenchCommands();
  const singleSelection = useActiveProjectSelector(
    (project) => getPersistedSelectedGalleryItemKeys(getProjectWidgetValues(project, 'gallery')).length <= 1
  );
  const selectVideoForCompare = useCallback(() => {
    if (actionItem?.kind === 'video') {
      gallery.setCompareItem(actionItem);
    }
  }, [actionItem, gallery]);
  // Compact until the view has measured; minimal chrome is too narrow for more.
  const controlDensity = density === 'full' ? 'full' : 'compact';
  // A chosen mode follows the newest work again, so a session pinned from a tile lets go.
  const setAutoSwitch = useCallback(
    (mode: ViewerAutoSwitchMode) => {
      livePreview.showAll();
      account.updateProjectPreferences({ viewerAutoSwitch: mode });
    },
    [account, livePreview]
  );
  const setDetailsOpen = useCallback(
    (open: boolean) => widgets.patchValues('preview', { metadataOpen: open }),
    [widgets]
  );
  const hasItem = actionItem !== null && actions !== null;

  return (
    <HStack gap="1">
      {hasItem ? (
        <>
          <PreviewActionStrip
            actions={actions}
            // The strip has a band of its own below compact; until the view measures, it is compact.
            density={density ?? 'compact'}
            getRegion={getRegion ?? undefined}
            isVideoFrameCopyAvailable={isVideoFrameCopyAvailable}
            item={actionItem}
            onCancelCompare={cancelCompare ?? undefined}
            onCopyCurrentFrame={copyCurrentVideoFrame ?? undefined}
            onOpenMenu={openItemMenu}
            onSelectVideoForCompare={actionItem.kind === 'video' && singleSelection ? selectVideoForCompare : undefined}
          />
          <Divider />
        </>
      ) : null}
      {/* Compact chrome has no room for a readout at fit, but a zoomed image must
          still say so and offer the way back. */}
      {zoomControls && (controlDensity === 'full' || zoomControls.isZoomed) ? (
        <PreviewZoomMenu density={controlDensity} zoom={zoomControls} />
      ) : null}
      <AutoSwitchMenu
        chrome="header"
        density="compact"
        // A comparison waiting for its second image keeps the hold through an Invoke (`releaseAutoSwitchHoldForSubmission`).
        pausedUntil={livePreview.held ? (cancelCompare ? 'compare' : 'gallery') : null}
        positioning={AUTO_SWITCH_POSITIONING}
        value={autoSwitch}
        onChange={setAutoSwitch}
      />
      {hasItem ? (
        <PreviewDetailsPanel
          actions={actions}
          image={isGalleryImageItem(actionItem) ? galleryImageItemToGalleryImage(actionItem) : null}
          isOpen={isDetailsOpen}
          item={actionItem}
          position={position}
          stageElement={stageElement}
          onOpenChange={setDetailsOpen}
        />
      ) : null}
    </HStack>
  );
};
