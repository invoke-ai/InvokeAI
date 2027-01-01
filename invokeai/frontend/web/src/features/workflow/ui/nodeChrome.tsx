import type { BoxProps, FlexProps, IconButtonProps } from '@chakra-ui/react';
import type { FieldType } from '@features/workflow/contracts';
import type { LucideIcon } from 'lucide-react';
import type { CSSProperties, ReactNode } from 'react';

import { Box, Icon, IconButton, ProgressCircle, Spinner, Stack, Text } from '@chakra-ui/react';
import { getFieldTypeColor, isModelFieldType } from '@features/workflow/utility';
import { useUnavailableControl } from '@platform/ui/Button';
import { Tooltip } from '@platform/ui/Tooltip';
import { CheckIcon, InfoIcon, OctagonXIcon, SquareArrowUpIcon, TriangleAlertIcon } from 'lucide-react';
import { createContext, useContext, useMemo } from 'react';

const WorkflowImageExportContext = createContext(false);

export const WorkflowImageExportProvider = ({
  children,
  isExporting,
}: {
  children: ReactNode;
  isExporting: boolean;
}) => <WorkflowImageExportContext value={isExporting}>{children}</WorkflowImageExportContext>;

export const useIsWorkflowImageExport = () => useContext(WorkflowImageExportContext);

/** The node body surface. `flowThemeCss` bridges it to `--wb-node-surface` for inline xyflow styles. */
export const WORKFLOW_NODE_SURFACE_TOKEN = 'bg.muted';

export const WORKFLOW_NODE_DENSITY = {
  bodyPaddingY: '1',
  headerGap: '2',
  headerButtonInset: '1',
  headerTextInset: '2.5',
  /** Whole pixels: a shorter line box centred in a taller line would round its glyphs a pixel off the port. */
  labelLine: '20px',
  rowPaddingX: '3',
  rowPaddingY: '0.5',
} as const;

/**
 * Trimmed to x-height and baseline, so the port and icons beside it centre on the lowercase letters. Clipped
 * horizontally only, so ascenders and descenders still draw.
 */
const WORKFLOW_NODE_LABEL_TEXT_BOX_CSS = {
  // A clipped box is not a scroll container, so it shrinks below its text's width only with a zero minimum.
  minW: '0',
  overflow: 'clip visible',
  textBox: 'trim-both ex alphabetic',
} as const;

export const WORKFLOW_NODE_LABEL_TEXT_CSS = {
  ...WORKFLOW_NODE_LABEL_TEXT_BOX_CSS,
  textOverflow: 'ellipsis',
  whiteSpace: 'nowrap',
} as const;

/** For `MiddleTruncate`: only the box is trimmed; its spans keep their own white-space and ellipsis. */
export const WORKFLOW_NODE_SPLIT_LABEL_TEXT_PROPS = {
  css: { '& > span': WORKFLOW_NODE_LABEL_TEXT_BOX_CSS },
  overflow: 'clip visible',
} as const;

/** Independent facts about a node; `getWorkflowNodeAppearance` composes them, so no state overwrites another. */
export interface WorkflowNodeChromeState {
  invalid?: boolean;
  /** The node's last invocation failed. It is drawn like an invalid node, so it shows when zoomed out. */
  failed?: boolean;
  /** The node's version differs from its template's; it still runs, so the tint is a warning, not an error. */
  outdated?: boolean;
  running?: boolean;
  selected: boolean;
}

export type WorkflowNodeTone = 'error' | 'neutral' | 'warning';

export interface WorkflowNodeAppearance {
  tone: WorkflowNodeTone;
  border: string;
  /** The outline under the pointer: accent on a neutral node; a toned node takes a stronger step of its own tone. */
  hoverBorder: string;
  /** The selection ring, outside the border, in the node's state colour (accent when neutral); null when unselected. */
  selectionRing: string | null;
  glows: boolean;
}

// The theme has no `border.warning`; warning borders use the warning foreground.
const TONE_BORDERS: Record<WorkflowNodeTone, string> = {
  error: 'border.error',
  neutral: 'border.emphasized',
  warning: 'fg.warning',
};

/** Pulled toward the foreground, so the hover step always differs from the resting outline. */
const getStrongerToneColor = (token: string): string => `color-mix(in oklab, {colors.${token}} 60%, {colors.fg})`;

export const getWorkflowNodeAppearance = ({
  failed,
  invalid,
  outdated,
  running,
  selected,
}: WorkflowNodeChromeState): WorkflowNodeAppearance => {
  const tone: WorkflowNodeTone = invalid || failed ? 'error' : outdated ? 'warning' : 'neutral';
  const stateColor = tone === 'neutral' ? 'accent.solid' : TONE_BORDERS[tone];

  return {
    border: TONE_BORDERS[tone],
    glows: Boolean(running),
    hoverBorder: tone === 'neutral' ? 'accent.solid' : getStrongerToneColor(TONE_BORDERS[tone]),
    selectionRing: selected ? stateColor : null,
    tone,
  };
};

/** The surface behind the node: the canvas inside a flow, the panel outside one. */
const RING_GAP = 'var(--xy-background-color, {colors.bg.panel})';
const NODE_RUNNING_GLOW = '0 0 0 2px {colors.brand.solid/70}, 0 0 10px {colors.brand.solid/50}';
/**
 * Keyboard focus draws its own ring just beyond the selection ring, set from CSS on focus. Every ring stays within
 * 6px, under a port's dot, so none crosses an edge.
 */
const NODE_FOCUS_RING_PROPERTY = '--wb-node-focus-ring';
const NODE_FOCUS_RING = `0 0 0 4px ${RING_GAP}, 0 0 0 6px {colors.fg}`;

const getChromeStateKey = ({ failed, invalid, outdated, running, selected }: WorkflowNodeChromeState): number =>
  (failed ? 1 : 0) | (invalid ? 2 : 0) | (outdated ? 4 : 0) | (running ? 8 : 0) | (selected ? 16 : 0);

// Shared per state, so every node render hands Chakra the same style objects.
const chromePropsCache = new Map<number, BoxProps>();
const shellPropsCache = new Map<number, BoxProps>();

const createWorkflowNodeChromeProps = (state: WorkflowNodeChromeState): BoxProps => {
  const { border, glows, hoverBorder, selectionRing } = getWorkflowNodeAppearance(state);
  // Earlier shadows paint on top: the selection ring over the focus ring's gap, both over the glow.
  const shadows = [
    selectionRing ? `0 0 0 2px ${RING_GAP}, 0 0 0 4px {colors.${selectionRing}}` : null,
    `var(${NODE_FOCUS_RING_PROPERTY}, 0 0 #0000)`,
    glows ? NODE_RUNNING_GLOW : null,
    '{shadows.sm}',
  ];

  return {
    borderColor: border,
    borderWidth: '1px',
    shadow: shadows.filter(Boolean).join(', '),
    transition: 'border-color var(--wb-motion-duration-fast) ease, box-shadow var(--wb-motion-duration-fast) ease',
    _hover: { borderColor: hoverBorder },
    css: { '.react-flow__node:focus-visible &': { [NODE_FOCUS_RING_PROPERTY]: NODE_FOCUS_RING } },
  };
};

export const getWorkflowNodeChromeProps = (state: WorkflowNodeChromeState): BoxProps => {
  const key = getChromeStateKey(state);
  const cached = chromePropsCache.get(key);

  if (cached) {
    return cached;
  }

  const props = createWorkflowNodeChromeProps(state);
  chromePropsCache.set(key, props);

  return props;
};

export const getWorkflowNodeShellProps = (state: WorkflowNodeChromeState): BoxProps => {
  const key = getChromeStateKey(state);
  const cached = shellPropsCache.get(key);

  if (cached) {
    return cached;
  }

  const props: BoxProps = { bg: 'bg', fontSize: 'md', rounded: 'lg', ...getWorkflowNodeChromeProps(state) };
  shellPropsCache.set(key, props);

  return props;
};

const HEADER_TONES: Record<WorkflowNodeTone, Pick<FlexProps, 'bg' | 'color'>> = {
  error: { bg: 'bg.error', color: 'fg.error' },
  neutral: { bg: 'bg.subtle' },
  warning: { bg: 'bg.warning', color: 'fg.warning' },
};

/** `roundedBottom` for collapsed nodes, where nothing renders beneath the header. */
export const getWorkflowNodeHeaderProps = ({
  endsWithButton = false,
  roundedBottom = false,
  startsWithButton = false,
  tone = 'neutral',
}: {
  /** The header ends in a ghost button (status, info): it sits as far from the right border as one at the start. */
  endsWithButton?: boolean;
  roundedBottom?: boolean;
  startsWithButton?: boolean;
  tone?: WorkflowNodeTone;
} = {}): FlexProps => ({
  alignItems: 'center',
  borderBottomRadius: roundedBottom ? 'lg' : undefined,
  borderBottomWidth: roundedBottom ? '0' : '1px',
  borderColor: 'border.subtle',
  borderTopRadius: 'lg',
  gap: WORKFLOW_NODE_DENSITY.headerGap,
  minH: '1.875rem',
  pe: endsWithButton ? WORKFLOW_NODE_DENSITY.headerButtonInset : WORKFLOW_NODE_DENSITY.headerTextInset,
  ps: startsWithButton ? WORKFLOW_NODE_DENSITY.headerButtonInset : WORKFLOW_NODE_DENSITY.headerTextInset,
  py: '0.5',
  ...HEADER_TONES[tone],
});

/** A header tint of the button's own colour, so a red or amber header never gets a grey block. */
const HEADER_BUTTON_FILL = 'color-mix(in oklab, currentColor 14%, transparent)';

const WORKFLOW_NODE_HEADER_BUTTON_PROPS = {
  boxSize: '1.375rem',
  color: 'inherit',
  flexShrink: 0,
  minW: '1.375rem',
  p: '0',
  rounded: 'sm',
  size: 'xs',
  variant: 'ghost',
  _expanded: { bg: HEADER_BUTTON_FILL },
  _focusVisible: { bg: HEADER_BUTTON_FILL },
  _hover: { bg: HEADER_BUTTON_FILL },
} as const satisfies IconButtonProps;

/** Marks a field row, and the control or static value inside it, for the body's bottom inset. */
export const WORKFLOW_NODE_FIELD_ROW_ATTRIBUTE = 'data-node-field-row';
export const WORKFLOW_NODE_FIELD_CONTROL_ATTRIBUTE = 'data-node-field-control';

/** A body ending in a control gets bottom space matching the rows' side inset; a label-only row keeps its rhythm. */
const BODY_LAST_CONTROL_CSS = {
  [`& > [${WORKFLOW_NODE_FIELD_ROW_ATTRIBUTE}]:last-child:has([${WORKFLOW_NODE_FIELD_CONTROL_ATTRIBUTE}], [data-workflow-export-field-value])`]:
    {
      pb: `calc({spacing.${WORKFLOW_NODE_DENSITY.rowPaddingX}} - {spacing.${WORKFLOW_NODE_DENSITY.bodyPaddingY}})`,
    },
};

/** Header supplies the divider. Inferred styles avoid BoxProps direction conflicts when spread into Stack/Flex. */
export const getWorkflowNodeBodyProps = ({ roundedBottom = true }: { roundedBottom?: boolean } = {}) => ({
  bg: WORKFLOW_NODE_SURFACE_TOKEN,
  borderBottomRadius: roundedBottom ? ('lg' as const) : ('none' as const),
  css: BODY_LAST_CONTROL_CSS,
  py: WORKFLOW_NODE_DENSITY.bodyPaddingY,
});

export const WORKFLOW_NODE_HANDLE_SIZE = 12;
/** Raw px (equal to `radii.xs`) so the inline xyflow flavor renders identically to the Chakra one. */
const HANDLE_ANGULAR_RADIUS = 2;
const HANDLE_BORDER_WIDTH = 2;
const HANDLE_RING_WIDTH = 1.5;

/** One visual grammar for field handles: filled = single cardinality, angular = model/batch types, diamond = batch. */
const getHandleVisual = (type: FieldType) => ({
  color: getFieldTypeColor(type),
  isAngular: isModelFieldType(type) || type.batch,
  isDiamond: Boolean(type.batch),
  isFilled: type.cardinality === 'SINGLE',
});

/** A batch port's diamond: the handle's own rotation, which `flowThemeCss` turns back for the port's grab area. */
export const WORKFLOW_NODE_DIAMOND_ROTATION = 'rotate(45deg)';

/** Inline handle diamonds must retain side-specific xyflow centering before rotation. */
export const getWorkflowNodeHandleStyle = (type: FieldType, side: 'left' | 'right'): CSSProperties => {
  const visual = getHandleVisual(type);

  return {
    background: visual.isFilled ? visual.color : 'var(--wb-node-surface)',
    border: visual.isFilled ? 'none' : `${HANDLE_BORDER_WIDTH}px solid ${visual.color}`,
    borderRadius: visual.isAngular ? HANDLE_ANGULAR_RADIUS : '50%',
    boxShadow: `0 0 0 ${HANDLE_RING_WIDTH}px var(--wb-node-surface)`,
    height: WORKFLOW_NODE_HANDLE_SIZE,
    transform: visual.isDiamond
      ? `translate(${side === 'left' ? '-' : ''}50%, -50%) ${WORKFLOW_NODE_DIAMOND_ROTATION}`
      : undefined,
    width: WORKFLOW_NODE_HANDLE_SIZE,
  };
};

export const WorkflowNodeHandleDot = ({ side, type }: { side: 'left' | 'right'; type: FieldType }) => {
  const visual = getHandleVisual(type);

  return (
    <Box
      bg={visual.isFilled ? visual.color : WORKFLOW_NODE_SURFACE_TOKEN}
      borderColor={visual.color}
      borderRadius={visual.isAngular ? `${HANDLE_ANGULAR_RADIUS}px` : 'full'}
      borderWidth={visual.isFilled ? '0' : `${HANDLE_BORDER_WIDTH}px`}
      boxShadow={`0 0 0 ${HANDLE_RING_WIDTH}px {colors.${WORKFLOW_NODE_SURFACE_TOKEN}}`}
      boxSize={`${WORKFLOW_NODE_HANDLE_SIZE}px`}
      data-node-port-dot={side}
      position="absolute"
      top="50%"
      transform={`translate(${side === 'left' ? '-50%' : '50%'}, -50%)${visual.isDiamond ? ` ${WORKFLOW_NODE_DIAMOND_ROTATION}` : ''}`}
      {...(side === 'left' ? { left: '0' } : { right: '0' })}
    />
  );
};

const PANEL_POSITIONING = { placement: 'top-end' } as const;
/** A plain status mark takes a header button's box, so the header's end inset holds. */
const WORKFLOW_NODE_STATUS_MARK_SIZE = { boxSize: '1.375rem' } as const;

export const WorkflowNodeHeaderButton = ({
  children,
  closeOnClick = true,
  content,
  disabled,
  unavailableReason,
  ...props
}: Omit<IconButtonProps, 'content'> & {
  'aria-label': string;
  closeOnClick?: boolean;
  content: ReactNode;
  unavailableReason?: string;
}) => {
  const unavailable = useUnavailableControl(unavailableReason, props['aria-describedby']);
  const tooltipContent = useMemo(
    () =>
      unavailableReason ? (
        <Stack gap="0">
          <Text as="div">{content}</Text>
          <Text color="fg.muted">{unavailableReason}</Text>
        </Stack>
      ) : (
        content
      ),
    [content, unavailableReason]
  );

  return (
    <Tooltip closeOnClick={closeOnClick} content={tooltipContent} positioning={PANEL_POSITIONING} showArrow>
      <IconButton
        {...WORKFLOW_NODE_HEADER_BUTTON_PROPS}
        {...props}
        {...unavailable?.props}
        disabled={unavailable ? undefined : disabled}
      >
        {children}
        {unavailable?.description}
      </IconButton>
    </Tooltip>
  );
};

export const WorkflowNodeInfoButton = ({
  content,
  label,
  onPreload,
}: {
  content: ReactNode;
  label: string;
  onPreload?: () => void;
}) => (
  <WorkflowNodeHeaderButton
    aria-label={label}
    closeOnClick={false}
    content={content}
    data-node-info-icon="true"
    onFocus={onPreload}
    onPointerEnter={onPreload}
  >
    <Icon as={InfoIcon} boxSize="3.5" />
  </WorkflowNodeHeaderButton>
);

export type WorkflowNodeStatus = 'completed' | 'failed' | 'invalid' | 'running' | 'updatable' | 'versionMismatch';

/** No status glyph is a circle, so none reads as the info button's circled "i" beside it. */
const STATUS_GLYPHS: Record<Exclude<WorkflowNodeStatus, 'running'>, { color: string; icon: LucideIcon }> = {
  completed: { color: 'fg.success', icon: CheckIcon },
  failed: { color: 'fg.error', icon: OctagonXIcon },
  invalid: { color: 'fg.error', icon: TriangleAlertIcon },
  updatable: { color: 'fg.warning', icon: SquareArrowUpIcon },
  versionMismatch: { color: 'fg.warning', icon: TriangleAlertIcon },
};

const NodeProgressRing = ({ progress }: { progress: number | null }) =>
  progress === null ? (
    <Spinner aria-hidden borderWidth="2px" boxSize="3.5" />
  ) : (
    <ProgressCircle.Root aria-hidden size="xs" value={Math.round(progress * 100)}>
      <ProgressCircle.Circle>
        <ProgressCircle.Track stroke="{colors.border.emphasized}" />
        <ProgressCircle.Range stroke="currentColor" />
      </ProgressCircle.Circle>
    </ProgressCircle.Root>
  );

/** With no panel content it is a plain mark named by `label`, with no button or tooltip to mount. */
export const WorkflowNodeStatusButton = ({
  content,
  label,
  onPreload,
  progress = null,
  status,
}: {
  content: ReactNode;
  label: string;
  onPreload?: () => void;
  progress?: number | null;
  status: WorkflowNodeStatus;
}) =>
  content === null ? (
    <Box
      aria-label={label}
      color={status === 'running' ? 'brand.fg' : STATUS_GLYPHS[status].color}
      data-node-status={status}
      data-node-status-indicator="true"
      display="grid"
      flexShrink={0}
      placeItems="center"
      role="img"
      {...WORKFLOW_NODE_STATUS_MARK_SIZE}
    >
      {status === 'running' ? (
        <NodeProgressRing progress={progress} />
      ) : (
        <Icon aria-hidden as={STATUS_GLYPHS[status].icon} boxSize="3.5" />
      )}
    </Box>
  ) : (
    <WorkflowNodeHeaderButton
      aria-label={label}
      closeOnClick={false}
      color={status === 'running' ? 'brand.fg' : STATUS_GLYPHS[status].color}
      content={content}
      data-node-status={status}
      data-node-status-indicator="true"
      onFocus={onPreload}
      onPointerEnter={onPreload}
    >
      {status === 'running' ? (
        <NodeProgressRing progress={progress} />
      ) : (
        <Icon as={STATUS_GLYPHS[status].icon} boxSize="3.5" />
      )}
    </WorkflowNodeHeaderButton>
  );
