import type { ComponentProps } from 'react';

import { chakra } from '@chakra-ui/react';
import { MiniMap } from '@xyflow/react';

/** Style the MiniMap frame with Chakra tokens and its SVG fills with flowTheme variables. */
const StyledMiniMap = chakra(MiniMap);

/** Minimap node classes a caller may set; each tints the node in a state colour. */
export const FLOW_MINIMAP_ERROR_CLASS = 'workflow-minimap-error';
export const FLOW_MINIMAP_RUNNING_CLASS = 'workflow-minimap-running';

const MINIMAP_CSS = {
  // Past xyflow's own panel margin, so the map sits as far from the edges as the toolbars do.
  '&.react-flow__panel': { m: '2' },
  [`& .react-flow__minimap-node.${FLOW_MINIMAP_ERROR_CLASS}`]: {
    // A flat error fill outweighs the nodes it stands for.
    fill: 'color-mix(in oklab, {colors.border.error} 45%, {colors.bg.emphasized})',
  },
  [`& .react-flow__minimap-node.${FLOW_MINIMAP_RUNNING_CLASS}`]: { fill: '{colors.accent.solid}' },
};

export const FlowMiniMap = ({ nodeClassName }: Pick<ComponentProps<typeof MiniMap>, 'nodeClassName'>) => (
  <StyledMiniMap
    borderColor="border.subtle"
    borderWidth="1px"
    css={MINIMAP_CSS}
    nodeClassName={nodeClassName}
    overflow="hidden"
    pannable
    position="bottom-right"
    rounded="lg"
    shadow="sm"
    zoomable
  />
);
