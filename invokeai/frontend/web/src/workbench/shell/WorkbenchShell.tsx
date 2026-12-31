import { Flex, HStack, Text, VisuallyHidden } from '@chakra-ui/react';
import {
  DndContext,
  DragOverlay,
  KeyboardSensor,
  useSensor,
  useSensors,
  type DragEndEvent,
  type DragStartEvent,
} from '@dnd-kit/core';
import { restrictToWindowEdges } from '@dnd-kit/modifiers';
import { sortableKeyboardCoordinates } from '@dnd-kit/sortable';
import { GalleryDragCursor, GalleryDragScope } from '@features/gallery/utility';
import { useMountEffect } from '@platform/react/useMountEffect';
import { WidgetIcon } from '@workbench/iconResolver';
import { PROJECT_CONTENT_PANEL_ID } from '@workbench/projects/projectTabsA11y';
import { FloatingWidgetLayer } from '@workbench/widget-frame/FloatingWidgetLayer';
import { GraphPreviewInvokeScopeContext } from '@workbench/widget-frame/graphPreviewInvoke';
import {
  getRegionDropState,
  isWidgetDndData,
  isWidgetInstanceDragData,
  resolveWidgetDragEnd,
  type ActiveWidgetDrag,
  workbenchAutoScroll,
  widgetCollisionDetection,
} from '@workbench/widgetDnd';
import { resolveWidgetLabel } from '@workbench/widgetLabels';
import { dispatchWidgetDragEndPlacement } from '@workbench/widgetPlacementCommands';
import { getWidgetById, widgetRegistrationFailures } from '@workbench/widgetRegistry';
import { useActiveProjectSelector, useWorkbenchCommands } from '@workbench/WorkbenchContext';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { BottomPanel } from './BottomPanel';
import { CenterArea } from './CenterArea';
import { DocumentTitleProgress } from './DocumentTitleProgress';
import {
  HoldToDragSensor,
  PrimaryMouseSensor,
  TOUCH_DRAG_HOLD_DELAY_MS,
  TOUCH_DRAG_MOVE_TOLERANCE_PX,
} from './holdToDragSensor';
import { LayoutPreparation } from './LayoutPreparation';
import { LayoutUndoNotices } from './LayoutUndoNotices';
import { WorkbenchNotificationToaster } from './notifications';
import { PasteMediaRuntime } from './PasteMediaRuntime';
import { ProjectConflictBanner } from './ProjectConflictBanner';
import { QueueRecoveryBanner } from './QueueRecoveryBanner';
import { SideRegion } from './SideRegion';
import { StatusBar } from './StatusBar';
import { GraphPreviewInvokeScope, TopBar } from './topbar';
import { useReadPlacementProject } from './useRegionPlacement';

const DND_MODIFIERS = [restrictToWindowEdges];

export const WorkbenchShell = () => {
  const { notifications, widgets } = useWorkbenchCommands();
  const { t } = useTranslation();
  const projectName = useActiveProjectSelector((project) => project.name);
  const readPlacement = useReadPlacementProject();
  const sensors = useSensors(
    useSensor(PrimaryMouseSensor, { activationConstraint: { distance: 6 } }),
    useSensor(HoldToDragSensor, {
      activationConstraint: { delay: TOUCH_DRAG_HOLD_DELAY_MS, tolerance: TOUCH_DRAG_MOVE_TOLERANCE_PX },
    }),
    useSensor(KeyboardSensor, { coordinateGetter: sortableKeyboardCoordinates })
  );
  const [activeDrag, setActiveDrag] = useState<ActiveWidgetDrag | null>(null);
  const leftDropState = useActiveProjectSelector((project) =>
    getRegionDropState(project, activeDrag, 'left', getWidgetById)
  );
  const rightDropState = useActiveProjectSelector((project) =>
    getRegionDropState(project, activeDrag, 'right', getWidgetById)
  );
  const bottomDropState = useActiveProjectSelector((project) =>
    getRegionDropState(project, activeDrag, 'bottom', getWidgetById)
  );

  useMountEffect(() => {
    for (const failure of widgetRegistrationFailures) {
      notifications.recordWidgetFailure(failure);
    }
  });

  const handleDragStart = useCallback(
    (event: DragStartEvent) => {
      const activeData = event.active.data.current;

      if (!isWidgetInstanceDragData(activeData)) {
        return;
      }

      const instance = readPlacement().widgetInstances[activeData.instanceId];
      const widget = instance ? getWidgetById(instance.typeId) : undefined;

      if (!instance || !widget) {
        return;
      }

      setActiveDrag({
        fromRegion: activeData.region,
        icon: widget.manifest.icon,
        instanceId: activeData.instanceId,
        label: instance.title ?? resolveWidgetLabel(widget.manifest, t),
        typeId: instance.typeId,
      });
    },
    [readPlacement, t]
  );

  const handleDragEnd = useCallback(
    (event: DragEndEvent) => {
      const activeData = event.active.data.current;
      const overData = event.over?.data.current ?? null;

      setActiveDrag(null);

      if (!isWidgetInstanceDragData(activeData) || !isWidgetDndData(overData)) {
        return;
      }

      const resolution = resolveWidgetDragEnd(readPlacement(), activeData, overData, getWidgetById);

      if (!resolution) {
        return;
      }

      dispatchWidgetDragEndPlacement({ resolution, widgets });
    },
    [readPlacement, widgets]
  );
  const handleDragCancel = useCallback(() => setActiveDrag(null), []);

  return (
    <DndContext
      autoScroll={workbenchAutoScroll}
      collisionDetection={widgetCollisionDetection}
      modifiers={DND_MODIFIERS}
      sensors={sensors}
      onDragCancel={handleDragCancel}
      onDragEnd={handleDragEnd}
      onDragStart={handleDragStart}
    >
      <GalleryDragScope value>
        <GraphPreviewInvokeScopeContext value={GraphPreviewInvokeScope}>
          <Flex direction="column" h="100vh" w="100vw">
            <WorkbenchNotificationToaster />
            <LayoutUndoNotices />
            <DocumentTitleProgress />
            <TopBar />
            <ProjectConflictBanner />
            <QueueRecoveryBanner />

            <Flex aria-labelledby="workbench-project-heading" as="main" flex="1" minH="0" overflow="hidden">
              <VisuallyHidden as="h1" id="workbench-project-heading">
                {projectName}
              </VisuallyHidden>
              {/* Use a named content region: the project switcher is no longer a tablist. */}
              <Flex
                aria-labelledby="workbench-project-heading"
                flex="1"
                id={PROJECT_CONTENT_PANEL_ID}
                minH="0"
                overflow="hidden"
                role="region"
              >
                <LayoutPreparation>
                  <SideRegion dropState={leftDropState} region="left" />
                  <CenterArea />
                  <SideRegion dropState={rightDropState} region="right" />
                </LayoutPreparation>
              </Flex>
            </Flex>

            <BottomPanel />
            <StatusBar dropState={bottomDropState} />
          </Flex>
          <FloatingWidgetLayer />
          <GalleryDragCursor />
          <PasteMediaRuntime />
          {/* Allow pointer events through the full-size drag overlay so another finger can reach Preview pinch
              handlers. */}
          <DragOverlay style={DRAG_OVERLAY_STYLE}>
            {activeDrag ? <WidgetDragPreview activeDrag={activeDrag} /> : null}
          </DragOverlay>
        </GraphPreviewInvokeScopeContext>
      </GalleryDragScope>
    </DndContext>
  );
};

const DRAG_OVERLAY_STYLE = { pointerEvents: 'none' } as const;

const WidgetDragPreview = ({ activeDrag }: { activeDrag: ActiveWidgetDrag }) => (
  <HStack bg="bg" borderWidth="1px" gap="2" px="3" py="2" rounded="md" shadow="lg">
    <WidgetIcon icon={activeDrag.icon} boxSize="4" />
    <Text fontSize="md" fontWeight="700">
      {activeDrag.label}
    </Text>
  </HStack>
);
