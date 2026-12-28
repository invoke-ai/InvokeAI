import type { ProjectGraphState } from '@features/workflow/contracts';

import { Box, Text } from '@chakra-ui/react';
import { useIsWorkflowImageExport } from '@features/workflow/ui/nodeChrome';
import {
  getForLoopBodyBoundaries,
  type LoopBodyBoundary,
  type LoopBodyBoundaryStatus,
} from '@features/workflow/utility';
import { type ReactFlowState, useStore, ViewportPortal } from '@xyflow/react';
import { memo, useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { getBranchArmLabel, getBranchViews } from './flowAdapters';

const BOUNDARY_PADDING = 24;

interface BoundaryRect {
  height: number;
  width: number;
  x: number;
  y: number;
}

const getStatusColor = (status: LoopBodyBoundaryStatus) =>
  status === 'complete'
    ? { border: 'border.success', text: 'fg.success' }
    : { border: 'border.warning', text: 'fg.warning' };

/** Bounds of the measured body nodes from xyflow's live lookup, so drags and remeasures update the box. */
const getMeasuredBounds = (nodeLookup: ReactFlowState['nodeLookup'], nodeIds: string[]): BoundaryRect | null => {
  let x = Infinity;
  let y = Infinity;
  let x2 = -Infinity;
  let y2 = -Infinity;

  for (const nodeId of nodeIds) {
    const node = nodeLookup.get(nodeId);
    const width = node?.measured.width;
    const height = node?.measured.height;

    if (!node || !width || !height) {
      continue;
    }

    const { x: nodeX, y: nodeY } = node.internals.positionAbsolute;

    x = Math.min(x, nodeX);
    y = Math.min(y, nodeY);
    x2 = Math.max(x2, nodeX + width);
    y2 = Math.max(y2, nodeY + height);
  }

  return x2 > x && y2 > y ? { height: y2 - y, width: x2 - x, x, y } : null;
};

const areSameRects = (a: (BoundaryRect | null)[], b: (BoundaryRect | null)[]): boolean =>
  a.length === b.length &&
  a.every((rect, i) => {
    const other = b[i] ?? null;

    return rect === other
      ? true
      : rect !== null &&
          other !== null &&
          rect.x === other.x &&
          rect.y === other.y &&
          rect.width === other.width &&
          rect.height === other.height;
  });

type BodyBoundary =
  | LoopBodyBoundary
  | {
      arm: 'true' | 'false';
      bodyNodeIds: string[];
      branchName: number | string;
      ownerId: string;
    };

/** Empty arms and ordinary graphs need no subscription to xyflow's live geometry. */
export const LoopBodyBoundaryOverlay = ({
  nodes,
  edges,
  branches,
}: Pick<ProjectGraphState, 'nodes' | 'edges' | 'branches'>) => {
  const loops = getForLoopBodyBoundaries(nodes, edges);
  const boundaries = useMemo(() => {
    if (!branches) {
      return loops;
    }
    const bodies: BodyBoundary[] = [...loops];
    for (const { ownerId, pair, branchName } of getBranchViews({ branches, edges, nodes })) {
      for (const arm of ['true', 'false'] as const) {
        const bodyNodeIds = pair[`${arm}_members`];
        if (bodyNodeIds.length) {
          bodies.push({ arm, bodyNodeIds, branchName, ownerId });
        }
      }
    }
    return bodies;
  }, [branches, edges, loops, nodes]);

  return boundaries.length > 0 ? <BodyBoundaries boundaries={boundaries} /> : null;
};

const BodyBoundaries = memo(({ boundaries }: { boundaries: BodyBoundary[] }) => {
  const isWorkflowImageExport = useIsWorkflowImageExport();
  const { t } = useTranslation();
  const selectBounds = useCallback(
    (state: ReactFlowState) => boundaries.map((boundary) => getMeasuredBounds(state.nodeLookup, boundary.bodyNodeIds)),
    [boundaries]
  );
  const boundsByIndex = useStore(selectBounds, areSameRects);

  return (
    <ViewportPortal>
      {boundaries.map((boundary, index) => {
        const bounds = boundsByIndex[index];

        if (!bounds) {
          return null;
        }

        const isBranch = 'arm' in boundary;
        const isFalse = isBranch && boundary.arm === 'false';
        // True precedes False. Stack their captions only when they share the same anchor.
        const previous = boundsByIndex[index - 1];
        const stacked = isFalse && previous?.x === bounds.x && previous.y === bounds.y;
        const armColor = isFalse ? 'azure.fg' : 'fg.success';
        const colors = isBranch
          ? { border: armColor, text: armColor }
          : isWorkflowImageExport
            ? { border: 'border.emphasized', text: 'fg.subtle' }
            : getStatusColor(boundary.status);
        const bodyLabel = isBranch
          ? getBranchArmLabel(t, boundary.branchName, boundary.arm)
          : t('nodes.forLoopBodyBoundary');
        const statusLabel =
          isBranch || isWorkflowImageExport || boundary.status === 'complete'
            ? ''
            : t(`nodes.forLoopBodyBoundaryStatus.${boundary.status}`);
        const label = statusLabel ? `${bodyLabel} - ${statusLabel}` : bodyLabel;

        return (
          <Box
            key={
              isBranch
                ? `${boundary.ownerId}-${boundary.arm}`
                : `${boundary.forNodeId ?? 'orphan'}-${boundary.returnNodeId ?? 'return'}-${boundary.status}`
            }
            aria-label={label}
            border="2px dashed"
            borderColor={colors.border}
            borderRadius="base"
            data-branch-arm={isBranch ? boundary.arm : undefined}
            data-loop-body-boundary={isBranch ? undefined : (boundary.forNodeId ?? boundary.returnNodeId)}
            data-loop-body-status={isBranch || isWorkflowImageExport ? undefined : boundary.status}
            pointerEvents="none"
            position="absolute"
            role={isBranch ? 'img' : undefined}
            // Inline, so moving a body node changes no generated class.
            // eslint-disable-next-line react-perf/jsx-no-new-object-as-prop -- geometry; changes whenever this renders
            style={{
              height: bounds.height + BOUNDARY_PADDING * 2,
              transform: `translate(${bounds.x - BOUNDARY_PADDING}px, ${bounds.y - BOUNDARY_PADDING}px)`,
              width: bounds.width + BOUNDARY_PADDING * 2,
            }}
            zIndex={0}
          >
            <Text
              position="absolute"
              top={stacked ? -11 : -6}
              left={8}
              px={1}
              bg="bg.canvas"
              color={colors.text}
              fontSize="md"
              lineHeight="short"
              whiteSpace="nowrap"
            >
              {label}
            </Text>
          </Box>
        );
      })}
    </ViewportPortal>
  );
});

export default memo(LoopBodyBoundaryOverlay);
