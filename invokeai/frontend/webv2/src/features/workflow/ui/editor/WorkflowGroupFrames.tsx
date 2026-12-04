import type { WorkflowNode, XYPosition } from '@features/workflow/contracts';

import { Box, Flex, Text } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button, IconButton } from '@platform/ui/Button';
import { usePointerDrag } from '@platform/ui/ResizeHandle';
import { useReactFlow, useStore, ViewportPortal, type ReactFlowState } from '@xyflow/react';
import { UngroupIcon } from 'lucide-react';
import { memo, useCallback, useMemo, useRef, type KeyboardEvent, type PointerEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { UNMEASURED_WORKFLOW_NODE_SIZE } from './performanceConstants';

export interface GroupOffset extends XYPosition {
  groupId: string;
}
interface GroupFrameActions {
  onMove: (move: GroupOffset) => void;
  onPreview: (move: GroupOffset | null) => void;
  onUngroup: (id: string) => void;
}
interface VisualFrame {
  id: string;
  label: string;
  members: WorkflowNode[];
}

const getFrames = (nodes: WorkflowNode[]) => {
  const frames = new Map<string, VisualFrame>();
  for (const member of nodes) {
    if (!member.visualGroup) {
      continue;
    }
    const { id, label } = member.visualGroup;
    const frame = frames.get(id);
    if (frame) {
      frame.members.push(member);
    } else {
      frames.set(id, { id, label, members: [member] });
    }
  }
  return [...frames.values()];
};
const offsets: Record<string, XYPosition> = {
  ArrowDown: { x: 0, y: 10 },
  ArrowLeft: { x: -10, y: 0 },
  ArrowRight: { x: 10, y: 0 },
  ArrowUp: { x: 0, y: -10 },
};
const Frame = memo(({ frame, actions }: { frame: VisualFrame; actions?: GroupFrameActions }) => {
  const { t } = useTranslation();
  const { screenToFlowPosition } = useReactFlow();
  const beginDrag = usePointerDrag();
  const dragging = useRef(false);
  const getBounds = useCallback(
    (state: ReactFlowState) => {
      let left = Infinity,
        top = Infinity,
        right = -Infinity,
        bottom = -Infinity;
      for (const member of frame.members) {
        // A large graph can contain members the viewport has not measured yet.
        const live = state.nodeLookup.get(member.id);
        const { x, y } = live?.internals.positionAbsolute ?? member.position;
        left = Math.min(left, x);
        top = Math.min(top, y);
        right = Math.max(right, x + (live?.measured.width ?? UNMEASURED_WORKFLOW_NODE_SIZE.width));
        bottom = Math.max(bottom, y + (live?.measured.height ?? UNMEASURED_WORKFLOW_NODE_SIZE.height));
      }
      return [left - 16, top - 48, right - left + 32, bottom - top + 64];
    },
    [frame]
  );
  const [x, y, w, h] = useStore(getBounds, (a, b) => a.every((value, i) => value === b[i]));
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
      transform={`translate(${x}px, ${y}px)`}
      w={`${w}px`}
      h={`${h}px`}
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
});
Frame.displayName = 'WorkflowGroupFrame';
export const WorkflowGroupFrames = ({ nodes, actions }: { nodes: WorkflowNode[]; actions?: GroupFrameActions }) => {
  const frames = useMemo(() => getFrames(nodes), [nodes]);
  return frames.length ? (
    <ViewportPortal>
      {frames.map((frame) => (
        <Frame key={frame.id} frame={frame} actions={actions} />
      ))}
    </ViewportPortal>
  ) : null;
};
