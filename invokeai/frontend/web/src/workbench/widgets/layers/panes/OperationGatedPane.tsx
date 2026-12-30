import type { ReactNode } from 'react';

import { Box, Flex, Stack, useScrollAreaContext } from '@chakra-ui/react';
import { Scrollable } from '@platform/ui/Scrollable';
import { useCanvasEngine, type CanvasEngineHandle } from '@workbench/canvas-operations/react';
import { useCanvasOperation } from '@workbench/widgets/canvas/engineStoreHooks';
import { OPERATION_PRESENTATION_ADAPTERS } from '@workbench/widgets/canvas/tool-presentation/toolAdapters';
import { useLayoutEffect, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import { createOperationSection } from './OperationSection';

const OPERATION_SECTIONS = {
  filter: createOperationSection(OPERATION_PRESENTATION_ADAPTERS.filter),
  'select-object': createOperationSection(OPERATION_PRESENTATION_ADAPTERS['select-object']),
} as const;

type PaneBody = (engine: CanvasEngineHandle, operationRunning: boolean) => ReactNode;

/** A running operation is modal over the Layer and Tool panes: its section leads, the pane's own waits inert below. */
export const OperationGatedPane = ({ children }: { children: PaneBody }) => {
  const { t } = useTranslation();
  const engine = useCanvasEngine();

  if (!engine) {
    return (
      <Flex align="center" color="fg.muted" fontSize="md" h="full" justify="center" p="4">
        {t('widgets.properties.noCanvas')}
      </Flex>
    );
  }

  return (
    <Scrollable h="full">
      <OperationGate engine={engine}>{children}</OperationGate>
    </Scrollable>
  );
};

const OperationGate = ({ children, engine }: { children: PaneBody; engine: CanvasEngineHandle }) => {
  const operation = useCanvasOperation(engine);
  // Zag makes a viewport focusable only when both axes overflow; disabled controls alone must still scroll by keyboard.
  const overflows = useScrollAreaContext().hasOverflowY;
  const RunningSection = operation.status === 'active' ? OPERATION_SECTIONS[operation.identity.kind] : null;
  const running = RunningSection !== null;

  // `inert` will blur a focused pane control once an operation starts; hand focus to the operation's Cancel first.
  const root = useRef<HTMLDivElement>(null);
  const paneSection = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (running && paneSection.current?.contains(document.activeElement)) {
      root.current?.querySelector<HTMLElement>('[data-pane-action="cancel"]')?.focus();
    }
  }, [running]);

  return (
    <Stack ref={root} focusVisibleRing="inside" gap="0" tabIndex={overflows ? 0 : undefined}>
      {RunningSection ? <RunningSection engine={engine} /> : null}
      <Box ref={paneSection}>{children(engine, running)}</Box>
    </Stack>
  );
};
