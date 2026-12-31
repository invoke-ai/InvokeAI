import type { WorkflowVisualGroup, XYPosition } from '@features/workflow/contracts';

import { Box, Flex, Text } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button, IconButton } from '@platform/ui/Button';
import { usePointerDrag } from '@platform/ui/ResizeHandle';
import { useReactFlow, ViewportPortal } from '@xyflow/react';
import { UngroupIcon } from 'lucide-react';
import { memo, useCallback, useRef, type KeyboardEvent, type PointerEvent } from 'react';
import { useTranslation } from 'react-i18next';

export interface GroupOffset extends XYPosition {
  groupId: string;
}
interface GroupFrameActions {
  onMove: (move: GroupOffset) => void;
  onPreview: (move: GroupOffset | null) => void;
  onUngroup: (id: string) => void;
}
const offsets: Record<string, XYPosition> = {
  ArrowDown: { x: 0, y: 10 },
  ArrowLeft: { x: -10, y: 0 },
  ArrowRight: { x: 10, y: 0 },
  ArrowUp: { x: 0, y: -10 },
};
const Frame = memo(
  ({ frame, actions, preview }: { frame: WorkflowVisualGroup; actions?: GroupFrameActions; preview?: GroupOffset }) => {
    const { t } = useTranslation();
    const { screenToFlowPosition } = useReactFlow();
    const beginDrag = usePointerDrag();
    const dragging = useRef(false);
    const onPreview = actions?.onPreview;
    useMountEffect(() => () => {
      if (dragging.current) {
        onPreview?.(null);
      }
    });
    const onPointerDown = useCallback(
      (event: PointerEvent<HTMLButtonElement>) => {
        if (!actions || event.button !== 0 || !event.isPrimary) {
          return;
        }
        event.stopPropagation();
        event.currentTarget.focus();
        const { clientX, clientY } = event;
        const origin = screenToFlowPosition({ x: clientX, y: clientY }, { snapToGrid: false });
        let move: GroupOffset | null = null;
        dragging.current = true;
        beginDrag(event, {
          cursor: 'grabbing',
          onMove(dx, dy) {
            const next = screenToFlowPosition({ x: clientX + dx, y: clientY + dy }, { snapToGrid: false });
            move = { groupId: frame.id, x: next.x - origin.x, y: next.y - origin.y };
            actions.onPreview(move);
          },
          onEnd(reason) {
            dragging.current = false;
            actions.onPreview(null);
            if (reason === 'release' && move) {
              actions.onMove(move);
            }
          },
        });
      },
      [actions, frame.id, screenToFlowPosition, beginDrag]
    );
    const onKeyDown = useCallback(
      (event: KeyboardEvent<HTMLButtonElement>) => {
        const delta = offsets[event.key];
        if (!actions || !delta) {
          return;
        }
        event.preventDefault();
        event.stopPropagation();
        actions.onMove({ groupId: frame.id, ...delta });
      },
      [actions, frame.id]
    );
    const ungroupLabel = t('widgets.workflow.toolbar.ungroup', { name: frame.label });
    const ungroup = useCallback(() => actions?.onUngroup(frame.id), [actions, frame.id]);
    return (
      <Box
        data-workflow-visual-group={frame.id}
        position="absolute"
        pointerEvents="none"
        borderWidth="2px"
        borderColor="border.emphasized"
        borderRadius="lg"
        // eslint-disable-next-line react-perf/jsx-no-new-object-as-prop -- inline geometry avoids generating a class per drag position
        style={{
          height: frame.height,
          transform: `translate(${frame.x + (preview?.x ?? 0)}px, ${frame.y + (preview?.y ?? 0)}px)`,
          width: frame.width,
        }}
      >
        <Flex
          pos="absolute"
          top="1"
          left="2"
          gap="1"
          align="center"
          maxW="calc(100% - 1rem)"
          className="nodrag nopan"
          pointerEvents={actions ? 'auto' : 'none'}
        >
          {actions ? (
            <>
              <Button
                size="xs"
                variant="subtle"
                maxW="full"
                cursor="grab"
                aria-label={t('widgets.workflow.toolbar.moveGroup', { name: frame.label })}
                onPointerDown={onPointerDown}
                onKeyDown={onKeyDown}
              >
                <Text truncate>{frame.label}</Text>
              </Button>
              <IconButton size="xs" variant="ghost" aria-label={ungroupLabel} tooltip={ungroupLabel} onClick={ungroup}>
                <UngroupIcon />
              </IconButton>
            </>
          ) : (
            <Text fontWeight="semibold">{frame.label}</Text>
          )}
        </Flex>
      </Box>
    );
  }
);
Frame.displayName = 'WorkflowGroupFrame';
export const WorkflowGroupFrames = ({
  frames,
  actions,
  preview,
}: {
  frames: WorkflowVisualGroup[];
  actions?: GroupFrameActions;
  preview?: GroupOffset | null;
}) => (
  <ViewportPortal>
    {frames.map((frame) => (
      <Frame
        key={frame.id}
        frame={frame}
        actions={actions}
        preview={preview?.groupId === frame.id ? preview : undefined}
      />
    ))}
  </ViewportPortal>
);
