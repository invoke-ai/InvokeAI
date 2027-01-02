/* oxlint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-jsx-as-prop */
import type {
  WorkflowFieldInstance,
  FieldInputTemplate,
  FieldOutputTemplate,
  WorkflowInvocationNode,
} from '@features/workflow/contracts';
import type { WorkflowNodeExecutionState as NodeExecutionState } from '@features/workflow/ui/contracts';
import type { TFunction } from 'i18next';

import { Box, Field, Flex, HStack, Icon, IconButton, Input, Stack, Switch, Text } from '@chakra-ui/react';
import { getWorkflowFieldSeedMode, isSeedInputField } from '@features/workflow/graph';
import { ExplainedTooltip } from '@features/workflow/ui/ExplainedTooltip';
import { FieldDescriptionPopover } from '@features/workflow/ui/fields/FieldDescriptionPopover';
import { WorkflowFieldInput, WorkflowFieldSnapshot } from '@features/workflow/ui/fields/WorkflowFieldInput';
import {
  getWorkflowNodeAppearance,
  getWorkflowNodeBodyProps,
  getWorkflowNodeHandleStyle,
  getWorkflowNodeHeaderProps,
  getWorkflowNodeShellProps,
  WORKFLOW_NODE_DENSITY,
  WORKFLOW_NODE_FIELD_CONTROL_ATTRIBUTE,
  WORKFLOW_NODE_LABEL_TEXT_CSS,
  WORKFLOW_NODE_SPLIT_LABEL_TEXT_PROPS,
  WORKFLOW_NODE_FIELD_ROW_ATTRIBUTE,
  WorkflowNodeHeaderButton,
  WorkflowNodeInfoButton,
  WorkflowNodeStatusButton,
  useIsWorkflowImageExport,
  type WorkflowNodeChromeState,
  type WorkflowNodeStatus,
} from '@features/workflow/ui/nodeChrome';
import { getNodeSettingConnectionHint, getNodeSettingLabel } from '@features/workflow/ui/nodeSettingText';
import { useProjectGraphCommands } from '@features/workflow/ui/useProjectGraphCommands';
import {
  useOpenNodesManager,
  useWorkflowCapabilitiesSelector,
  useWorkflowNodeExecutionSelector,
  useWorkflowNodeExecutionState,
} from '@features/workflow/ui/WorkflowUiContext';
import {
  CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX,
  cloneWorkflowFieldDefault,
  formatOutputFieldValue,
  getEffectiveWorkflowFieldDescription,
  getFieldTypeLabel,
  getNodeUpdateStatus,
  getOutputFieldNamesByScope,
  getNodeSettingChecked,
  getNodeSettingTemplate,
  getShownNodeSettingNames,
  getWorkflowBatchGroupId,
  isWorkflowBatchNodeType,
  getOutputFieldRows,
  isDirectInputField,
  isExposableField,
  isWorkflowFieldValueDefault,
  USE_CACHE_SETTING,
  type NodeSettingName,
  type WorkflowFieldState,
  type WorkflowNodeFieldStates,
  type WorkflowNodeUpdateStatus,
} from '@features/workflow/utility';
import { createDeferredModule } from '@platform/react/deferredModule';
import { Button } from '@platform/ui/Button';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { Tooltip } from '@platform/ui/Tooltip';
import { Handle, Position, useStore, type NodeProps } from '@xyflow/react';
import {
  ChevronDownIcon,
  ChevronRightIcon,
  CpuIcon,
  FlaskConicalIcon,
  HammerIcon,
  LinkIcon,
  MinusIcon,
  PlusIcon,
  RotateCcwIcon,
  TriangleAlertIcon,
  ZapIcon,
  type LucideIcon,
} from 'lucide-react';
import {
  memo,
  useCallback,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type KeyboardEvent,
  type ReactNode,
} from 'react';
import { useTranslation } from 'react-i18next';

import type { InvocationFlowNode as InvocationFlowNodeType, InvocationNodeTemplateView } from './flowAdapters';
import type * as NodePanelsModule from './NodePanels';

import { getHandleTypeTooltip } from './handleTooltip';
import { getExecutionStatusText, getFieldIssueMessage, type InvocationNodeFieldIssue } from './nodeStatusText';

const NODE_WIDTH = '18rem';
/** Row padding-x in px; inline handles sit in the label rows, so they pull back out past it. */
const ROW_PADDING_X = 12;
const PORT_TOP = `calc(${WORKFLOW_NODE_DENSITY.labelLine} / 2)`;
/** A wrapping export title has no single line to centre; `ex` padding sets its first line's x-height on the port. */
const EXPORT_OUTPUT_TITLE_CSS = {
  '@supports (text-box: trim-start ex alphabetic)': {
    pt: `calc(${PORT_TOP} - 0.5ex)`,
    textBox: 'trim-start ex alphabetic',
  },
} as const;
/** Below this viewport zoom, field content renders as skeleton bars (ComfyUI-style) for performance/readability. */
export const CONTENT_VISIBILITY_ZOOM = 0.4;

const useIsZoomedOut = (): boolean => {
  const isWorkflowImageExport = useIsWorkflowImageExport();
  const isZoomedOut = useStore((state) => state.transform[2] < CONTENT_VISIBILITY_ZOOM);

  return isZoomedOut && !isWorkflowImageExport;
};

export const shouldShowCallSavedWorkflowLoadingHint = (node: WorkflowInvocationNode): boolean =>
  node.data.type === 'call_saved_workflow' && node.data.callSavedWorkflowStatus === 'loading';

export const shouldShowCallSavedWorkflowNoExposedFieldsHint = (node: WorkflowInvocationNode): boolean => {
  if (node.data.type !== 'call_saved_workflow' || node.data.callSavedWorkflowStatus !== 'ready') {
    return false;
  }

  const workflowId = node.data.inputs.workflow_id?.value;
  const hasSelectedWorkflow = typeof workflowId === 'string' && workflowId.trim() !== '';
  const hasDynamicFields =
    Object.keys(node.data.dynamicInputTemplates ?? {}).length > 0 ||
    Object.keys(node.data.inputs).some((name) => name.startsWith(CALL_SAVED_WORKFLOW_DYNAMIC_FIELD_PREFIX));

  return hasSelectedWorkflow && !hasDynamicFields;
};

/** Static placeholder bar standing in for text/controls at far zoom. No animation — there may be hundreds. */
const SkeletonBar = ({ h = '2', w }: { h?: string; w?: string }) => <Box bg="bg.emphasized" h={h} rounded="sm" w={w} />;

const EMPTY_FIELD_ISSUES: InvocationNodeFieldIssue[] = [];

const toNodeFieldIssues = (
  node: WorkflowInvocationNode,
  fieldStates: WorkflowNodeFieldStates | null
): InvocationNodeFieldIssue[] =>
  fieldStates && fieldStates.issues.length > 0
    ? fieldStates.issues.flatMap(({ fieldName, issue, markedFieldNames }) => {
        const state = fieldStates.fields.get(fieldName);

        return state
          ? [
              {
                issue,
                label: node.data.inputs[fieldName]?.label || state.nodeTemplate.title,
                markedFieldNames,
                template: state.nodeTemplate,
              },
            ]
          : [];
      })
    : EMPTY_FIELD_ISSUES;

/** A node without a template is invalid only once templates have loaded, so the minimap can ask. */
export const isInvocationFlowNodeInvalid = (data: InvocationFlowNodeType['data']): boolean =>
  data.fieldStates ? data.fieldStates.issues.length > 0 : data.templateStatus === 'loaded';

/** Status priority: a live run, a failed run, a run blocker, a version change, then a completed run. */
export const getInvocationNodeState = ({
  execution,
  hasFieldIssues,
  isMissingTemplate = false,
  updateStatus,
}: {
  execution: Pick<NodeExecutionState, 'status'> | null;
  hasFieldIssues: boolean;
  isMissingTemplate?: boolean;
  /** Null for a node without a template. */
  updateStatus: WorkflowNodeUpdateStatus | null;
}): { chrome: Omit<WorkflowNodeChromeState, 'selected'>; status: WorkflowNodeStatus | null } => {
  const executionStatus = execution?.status ?? null;
  const isOutdated = updateStatus !== null && updateStatus !== 'current';

  return {
    chrome: {
      failed: executionStatus === 'failed',
      invalid: hasFieldIssues || isMissingTemplate,
      outdated: isOutdated,
      running: executionStatus === 'running',
    },
    status:
      executionStatus === 'running' || executionStatus === 'failed'
        ? executionStatus
        : hasFieldIssues
          ? 'invalid'
          : updateStatus === 'updatable'
            ? 'updatable'
            : isOutdated
              ? 'versionMismatch'
              : executionStatus,
  };
};

const selectExecutionStatus = (execution: NodeExecutionState | null) => execution?.status ?? null;
const selectLatestOutput = (execution: NodeExecutionState | null) => execution?.latestOutput;

const NodeShell = ({
  chrome,
  children,
  onArm,
  selected,
}: {
  chrome?: Omit<WorkflowNodeChromeState, 'selected'>;
  children: React.ReactNode;
  /** Called on the first pointer or focus arrival, to mount the rows' pointer-only parts. */
  onArm?: () => void;
  selected: boolean;
}) => (
  <Box
    data-is-selected={selected}
    data-workflow-node-shell="true"
    position="relative"
    w={NODE_WIDTH}
    onFocus={onArm}
    onPointerEnter={onArm}
    {...getWorkflowNodeShellProps({ ...chrome, selected })}
  >
    {children}
  </Box>
);

// Panels load on first hover or focus; a failed load retries on the next open, showing the button's label meanwhile.
const nodePanels = createDeferredModule(() => import('./NodePanels'));
const preloadNodePanels = nodePanels.preload;

const DeferredNodePanel = ({
  label,
  render,
}: {
  label: string;
  render: (module: typeof NodePanelsModule) => ReactNode;
}) => <nodePanels.Deferred fallback={<Text>{label}</Text>} render={render} />;

/** The only part of a node that reads progress, so a progress tick renders this button alone. */
const NodeStatusButton = ({
  isPlain = false,
  issues,
  node,
  status,
  template,
}: {
  /** A plain mark with no panel, for compact nodes; selecting the node opens it with its full header. */
  isPlain?: boolean;
  issues: readonly InvocationNodeFieldIssue[];
  node: WorkflowInvocationNode;
  status: WorkflowNodeStatus | null;
  template: InvocationNodeTemplateView['template'];
}) => {
  const { t } = useTranslation();
  const execution = useWorkflowNodeExecutionState(node.id);

  if (status === null) {
    return null;
  }

  const updateText = getUpdateStatusText(t, node, template);
  const summary =
    status === 'invalid'
      ? issues.length === 1
        ? getFieldIssueMessage(t, issues[0]!)
        : t('nodes.status.issueCount', { count: issues.length })
      : status === 'updatable' || status === 'versionMismatch'
        ? updateText
        : getExecutionStatusText(t, execution!);

  const label = t('nodes.status.label', { status: summary });

  return (
    <WorkflowNodeStatusButton
      content={
        isPlain ? null : (
          <DeferredNodePanel
            label={label}
            render={(module) => (
              <module.NodeStatusPanel execution={execution} issues={issues} node={node} updateText={updateText} />
            )}
          />
        )
      }
      label={label}
      onPreload={preloadNodePanels}
      progress={execution?.status === 'running' ? execution.progress : null}
      status={status}
    />
  );
};

/** Lies over its label in the label's text size, on its own surface, so nothing around it moves when it opens. */
const INLINE_RENAME_FIELD_PROPS = {
  left: '-6px',
  minW: '10rem',
  position: 'absolute',
  top: '50%',
  transform: 'translateY(-50%)',
  w: 'calc(100% + 12px)',
  zIndex: 1,
} as const;
const INLINE_RENAME_INPUT_PROPS = { bg: 'bg', color: 'fg', fontWeight: '400', px: '1.5' } as const;

const INLINE_RENAME_HIDDEN_LABEL_CSS = { '& > :first-child': { visibility: 'hidden' } } as const;

const InlineRename = ({ children, editor }: { children: ReactNode; editor: ReactNode }) => (
  <Box
    alignItems="center"
    display="flex"
    minW="0"
    position="relative"
    css={editor ? INLINE_RENAME_HIDDEN_LABEL_CSS : undefined}
  >
    {children}
    {editor}
  </Box>
);

const InlineLabelInput = ({
  ariaLabel,
  fontSize,
  initialValue,
  onCommit,
  onEnd,
}: {
  ariaLabel: string;
  fontSize: 'md' | 'sm';
  initialValue: string;
  onCommit: (value: string) => void;
  onEnd: () => void;
}) => {
  const [draft, setDraft] = useState(initialValue);
  const isCancelled = useRef(false);

  // Its own field: inside a value row it would otherwise take that control's id and invalid state.
  return (
    <Field.Root {...INLINE_RENAME_FIELD_PROPS}>
      <Input
        autoFocus
        aria-label={ariaLabel}
        className="nodrag"
        {...INLINE_RENAME_INPUT_PROPS}
        fontSize={fontSize}
        value={draft}
        onBlur={() => {
          if (!isCancelled.current && draft.trim() !== initialValue) {
            onCommit(draft.trim());
          }

          onEnd();
        }}
        onChange={(event: ChangeEvent<HTMLInputElement>) => setDraft(event.currentTarget.value)}
        onFocus={(event) => event.currentTarget.select()}
        onKeyDown={(event: KeyboardEvent<HTMLInputElement>) => {
          if (event.key === 'Escape') {
            isCancelled.current = true;
          }

          if (event.key === 'Enter' || event.key === 'Escape') {
            event.stopPropagation();
            // Hand focus back to the node so editor shortcuts (undo) keep working; the blur commits.
            const node = event.currentTarget.closest<HTMLElement>('.react-flow__node');

            if (node) {
              node.focus({ preventScroll: true });
            } else {
              event.currentTarget.blur();
            }
          }
        }}
      />
    </Field.Root>
  );
};

const NodeTitle = ({
  isWorkflowImageExport,
  node,
  title,
}: {
  isWorkflowImageExport: boolean;
  node: WorkflowInvocationNode;
  title: string;
}) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const [isEditing, setIsEditing] = useState(false);

  if (isWorkflowImageExport) {
    return (
      <MiddleTruncate
        {...WORKFLOW_NODE_SPLIT_LABEL_TEXT_PROPS}
        data-workflow-export-node-title="true"
        data-workflow-export-static-node-content="true"
        fontWeight="600"
        minW="0"
        text={title}
      />
    );
  }

  return (
    <InlineRename
      editor={
        isEditing ? (
          <InlineLabelInput
            ariaLabel={t('nodes.nodeLabel')}
            fontSize="md"
            initialValue={title}
            onCommit={(label) => editGraph({ label, nodeId: node.id, type: 'setNodeLabel' })}
            onEnd={() => setIsEditing(false)}
          />
        ) : null
      }
    >
      <MiddleTruncate
        {...WORKFLOW_NODE_SPLIT_LABEL_TEXT_PROPS}
        fontWeight="600"
        minW="0"
        text={title}
        title={t('nodes.nodeTitleHint', { title })}
        onDoubleClick={() => setIsEditing(true)}
      />
    </InlineRename>
  );
};

const InputFieldTooltip = ({
  description,
  isConnected,
  isExposed,
  issue,
  label,
  template,
}: {
  description: string;
  isConnected: boolean;
  isExposed: boolean;
  issue: InvocationNodeFieldIssue | null;
  label: string;
  template: FieldInputTemplate;
}) => {
  const { t } = useTranslation();

  return (
    <Stack gap="0.5" maxW="18rem">
      <Text fontWeight="600">{label}</Text>
      <Text color="fg.subtle">
        {t('nodes.fieldInfo', { name: template.name, type: getFieldTypeLabel(template.type) })} ·{' '}
        {t(template.required ? 'nodes.required' : 'nodes.optional')} · {t(`nodes.inputModes.${template.input}`)}
        {isConnected ? ` · ${t('nodes.providedByConnection')}` : null}
        {isExposed ? ` · ${t('nodes.inForm')}` : null}
      </Text>
      {issue ? <Text color="fg.error">{getFieldIssueMessage(t, issue)}</Text> : null}
      {description ? <Text>{description}</Text> : null}
      <Text color="fg.subtle">{t('nodes.renameFieldHint')}</Text>
    </Stack>
  );
};

const NodeSettingTooltip = ({ hint, label }: { hint: string | null; label: string }) => {
  const { t } = useTranslation();

  return (
    <Stack gap="0.5" maxW="18rem">
      <Text fontWeight="600">{label}</Text>
      <Text color="fg.subtle">{t('nodes.providedByConnection')}</Text>
      {hint ? <Text>{hint}</Text> : null}
    </Stack>
  );
};

const OutputFieldTooltip = ({
  includeTitle = true,
  template,
}: {
  includeTitle?: boolean;
  template: FieldOutputTemplate;
}) => {
  const { t } = useTranslation();

  return (
    <Stack gap="0.5" maxW="18rem">
      {includeTitle ? <Text fontWeight="700">{template.title}</Text> : null}
      <Text color="fg.subtle">
        {t('nodes.fieldInfo', { name: template.name, type: getFieldTypeLabel(template.type) })} · {t('nodes.output')}
      </Text>
      {template.description ? <Text>{template.description}</Text> : null}
    </Stack>
  );
};

const getUpdateStatusText = (
  t: ReturnType<typeof useTranslation>['t'],
  node: WorkflowInvocationNode,
  template: InvocationNodeTemplateView['template']
): string | null => {
  const status = getNodeUpdateStatus(node, template);
  const versions = { from: node.data.version, to: template.version };

  return status === 'current'
    ? null
    : status === 'updatable'
      ? t('nodes.nodeUpdateAvailable', versions)
      : status === 'newer'
        ? t('nodes.nodeNewerThanBackend', versions)
        : t('nodes.nodeVersionIncompatible', versions);
};

/** Legacy's group tints, so a zipped group reads as one colour across the canvas. */
const BATCH_GROUP_COLORS: Record<string, string> = {
  'Group 1': 'green.fg',
  'Group 2': 'blue.fg',
  'Group 3': 'purple.fg',
  'Group 4': 'red.fg',
  'Group 5': 'yellow.fg',
};

const BatchGroupSuffix = ({ node }: { node: WorkflowInvocationNode }) => {
  const { t } = useTranslation();

  if (!isWorkflowBatchNodeType(node.data.type)) {
    return null;
  }

  const groupId = getWorkflowBatchGroupId(node);

  return (
    <Text
      color={BATCH_GROUP_COLORS[groupId] ?? 'fg.subtle'}
      css={WORKFLOW_NODE_LABEL_TEXT_CSS}
      flexShrink={0}
      fontSize="xs"
      fontWeight="600"
    >
      ({groupId === 'None' ? t('nodes.noBatchGroup') : groupId})
    </Text>
  );
};

const CLASSIFICATION_GLYPHS: Record<string, { color: string; icon: LucideIcon }> = {
  beta: { color: 'yellow.fg', icon: HammerIcon },
  internal: { color: 'purple.fg', icon: CpuIcon },
  prototype: { color: 'red.fg', icon: FlaskConicalIcon },
  special: { color: 'green.fg', icon: ZapIcon },
};

const CLASSIFICATION_TOOLTIP_POSITIONING = { placement: 'top-start' } as const;
const INPUT_HANDLE_TOOLTIP_POSITIONING = { placement: 'right-end' } as const;
const INPUT_TITLE_TOOLTIP_POSITIONING = { placement: 'top-start' } as const;
const OUTPUT_HANDLE_TOOLTIP_POSITIONING = { placement: 'left-start' } as const;
const OUTPUT_TOOLTIP_POSITIONING = { placement: 'top-end' } as const;

const NodeClassificationIcon = ({ classification, isPlain = false }: { classification: string; isPlain?: boolean }) => {
  const { t } = useTranslation();
  const glyph = CLASSIFICATION_GLYPHS[classification];

  if (!glyph) {
    return null;
  }

  const description = t(`nodes.classificationDescriptions.${classification}`);

  const icon = (
    <Icon aria-label={description} as={glyph.icon} boxSize="3.5" color={glyph.color} flexShrink={0} role="img" />
  );

  return isPlain ? (
    icon
  ) : (
    <Tooltip content={description} positioning={CLASSIFICATION_TOOLTIP_POSITIONING} showArrow>
      {icon}
    </Tooltip>
  );
};

const NodeInfoButton = ({
  node,
  template,
}: {
  node: WorkflowInvocationNode;
  template: InvocationNodeTemplateView['template'];
}) => {
  const { t } = useTranslation();
  const label = t('nodes.showNodeDetails', { title: node.data.label || template.title });

  return (
    <WorkflowNodeInfoButton
      content={
        <DeferredNodePanel
          label={label}
          render={(module) => <module.NodeInfoPanel node={node} template={template} />}
        />
      }
      label={label}
      onPreload={preloadNodePanels}
    />
  );
};

const FormToggleButton = ({
  fieldName,
  isExposed,
  label,
  nodeId,
}: {
  fieldName: string;
  isExposed: boolean;
  label: string;
  nodeId: string;
}) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const formLabel = isExposed ? t('nodes.removeFieldFromForm', { label }) : t('nodes.addFieldToForm', { label });

  return (
    <Tooltip content={formLabel}>
      <IconButton
        aria-label={formLabel}
        className="nodrag"
        color="fg.subtle"
        size="xs"
        variant="ghost"
        onClick={() =>
          editGraph({
            fieldIdentifier: { fieldName, nodeId },
            type: isExposed ? 'unexposeField' : 'exposeField',
          })
        }
      >
        <Icon as={isExposed ? MinusIcon : PlusIcon} boxSize="3" />
      </IconButton>
    </Tooltip>
  );
};

/** A leaf, so only this row subscribes to i18n. */
const ProvidedByConnectionNote = () => {
  const { t } = useTranslation();

  return (
    <Text color="fg.subtle" fontSize="xs" mt="0.5">
      {t('nodes.providedByConnection')}
    </Text>
  );
};

/**
 * Value controls sit in a `--wb-control-well` of the canvas colour, a step darker than the node body; every control
 * surface reads it. Scoped to the node's rows, so the form view and the form builder keep their own surfaces.
 */
const NODE_FIELD_WELL_VARIABLE = { '--wb-control-well': '{colors.bg}' } as const;
const NODE_FIELD_WELL_CSS = {
  '& :is(input:not([type="checkbox"], [type="radio"], [type="range"], [type="file"]), textarea, [data-scope="select"][data-part="trigger"], [data-scope="combobox"][data-part="control"], button[aria-haspopup="listbox"])':
    { bg: 'var(--wb-control-well)' },
} as const;

/** Row actions stay in the tab order; CSS shows them while the row is hovered, holds focus, or has a popover open. */
const INPUT_ROW_CSS = {
  ...NODE_FIELD_WELL_VARIABLE,
  '& [data-node-field-actions]': {
    opacity: 0,
    transition: 'opacity var(--wb-motion-duration-fast) ease',
  },
  '&:hover [data-node-field-actions], &:focus-within [data-node-field-actions], & [data-node-field-actions]:has([data-state="open"])':
    { opacity: 1 },
} as const;

const InputFieldActions = ({
  fieldName,
  instance,
  isExposed,
  isLocked,
  label,
  nodeId,
  showsControl,
  template,
}: {
  fieldName: string;
  instance: WorkflowFieldInstance | undefined;
  isExposed: boolean;
  isLocked: boolean;
  label: string;
  nodeId: string;
  showsControl: boolean;
  template: FieldInputTemplate;
}) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const isResetDisabled = isLocked || (showsControl && isWorkflowFieldValueDefault(template, instance?.value));

  return (
    <HStack data-node-field-actions="true" flexShrink={0} gap="0" ml="auto">
      <FieldDescriptionPopover
        description={instance?.description}
        fieldName={fieldName}
        nodeId={nodeId}
        size="xs"
        templateDescription={template.description}
      />
      {showsControl ? (
        // As legacy: present but disabled at the default. A disabled button shows no tooltip, so none is mounted.
        <Tooltip content={t('nodes.resetToDefault')} disabled={isResetDisabled}>
          <IconButton
            aria-label={t('nodes.resetFieldToDefault', { label })}
            className="nodrag"
            color="fg.subtle"
            disabled={isResetDisabled}
            size="sm"
            variant="ghost"
            onClick={() =>
              editGraph({
                fieldName,
                nodeId,
                type: 'setFieldValue',
                value: cloneWorkflowFieldDefault(template),
              })
            }
          >
            <Icon as={RotateCcwIcon} boxSize="3" />
          </IconButton>
        </Tooltip>
      ) : null}
      {showsControl && isExposableField(template) ? (
        <FormToggleButton fieldName={fieldName} isExposed={isExposed} label={label} nodeId={nodeId} />
      ) : null}
    </HStack>
  );
};

/** Memoized on the row's own input, so an edit to one field renders that row alone. */
const InputFieldRow = memo(function InputFieldRow({
  fieldState,
  instance,
  isExposed,
  isPointerArmed,
  isSkeleton,
  issue,
  nodeId,
  template,
}: {
  /** Absent only when the row's template has no judged state; the row then shows no control. */
  fieldState: WorkflowFieldState | undefined;
  instance: WorkflowFieldInstance | undefined;
  isExposed: boolean;
  /** Pointer-only parts (tooltips, row actions) mount once the pointer or focus first reaches the node. */
  isPointerArmed: boolean;
  issue: InvocationNodeFieldIssue | null;
  isSkeleton: boolean;
  nodeId: string;
  template: FieldInputTemplate;
}) {
  const isWorkflowImageExport = useIsWorkflowImageExport();
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const isConnected = fieldState?.isConnected ?? false;
  const showsControl = fieldState !== undefined && !isConnected && isDirectInputField(template);
  const label = instance?.label || template.title;
  const description = getEffectiveWorkflowFieldDescription(instance, template);
  const isInvalid = issue !== null;
  const showInvalid = isInvalid && !isWorkflowImageExport;
  const showsInForm = isExposed && !isWorkflowImageExport;
  const handleTooltip = getHandleTypeTooltip(template.type, t('nodes.any'), t);
  const [isEditingLabel, setIsEditingLabel] = useState(false);
  const fieldTitle = (
    <Text
      alignItems="center"
      color={showInvalid ? 'fg.error' : showsInForm ? 'accent.fg' : showsControl ? 'fg' : 'fg.muted'}
      data-node-input-field-title="true"
      display="flex"
      fontSize="sm"
      fontWeight={showsControl ? '600' : '400'}
      gap="1"
      h={WORKFLOW_NODE_DENSITY.labelLine}
      lineHeight={WORKFLOW_NODE_DENSITY.labelLine}
      minW="0"
      onDoubleClick={isWorkflowImageExport ? undefined : () => setIsEditingLabel(true)}
    >
      <Text as="span" css={WORKFLOW_NODE_LABEL_TEXT_CSS}>
        {label}
        {template.required ? (
          <Text as="span" color="fg.error">
            {' *'}
          </Text>
        ) : null}
      </Text>
      {showsInForm ? <Icon aria-label={t('nodes.inForm')} as={LinkIcon} boxSize="3" flexShrink={0} role="img" /> : null}
    </Text>
  );

  if (isSkeleton) {
    return (
      <Box px={WORKFLOW_NODE_DENSITY.rowPaddingX} py={WORKFLOW_NODE_DENSITY.rowPaddingY}>
        <HStack gap="1.5" h={WORKFLOW_NODE_DENSITY.labelLine} position="relative">
          {template.input !== 'direct' ? (
            <Tooltip content={handleTooltip} disabled={!isPointerArmed} showArrow>
              <Handle
                id={template.name}
                position={Position.Left}
                style={{ ...getWorkflowNodeHandleStyle(template.type, 'left'), left: -ROW_PADDING_X, top: PORT_TOP }}
                type="target"
              />
            </Tooltip>
          ) : null}
          <SkeletonBar w="55%" />
        </HStack>
        {showsControl ? <SkeletonBar h="6" w="full" /> : null}
      </Box>
    );
  }

  return (
    <Box
      css={INPUT_ROW_CSS}
      {...{ [WORKFLOW_NODE_FIELD_ROW_ATTRIBUTE]: '' }}
      data-control-well=""
      data-workflow-export-field-content={isWorkflowImageExport ? 'true' : undefined}
      px={WORKFLOW_NODE_DENSITY.rowPaddingX}
      py={WORKFLOW_NODE_DENSITY.rowPaddingY}
      w="full"
    >
      <Field.Root gap="0" invalid={isInvalid && !isWorkflowImageExport} minW="0" w="full">
        {/* Inside the label row, so the handle stays centred on the label as the control grows the row. */}
        <HStack
          gap="1.5"
          h={WORKFLOW_NODE_DENSITY.labelLine}
          justify="space-between"
          minW="0"
          position="relative"
          w="full"
        >
          {template.input !== 'direct' ? (
            <Tooltip
              content={handleTooltip}
              disabled={!isPointerArmed}
              positioning={INPUT_HANDLE_TOOLTIP_POSITIONING}
              showArrow
            >
              <Handle
                id={template.name}
                position={Position.Left}
                style={{ ...getWorkflowNodeHandleStyle(template.type, 'left'), left: -ROW_PADDING_X, top: PORT_TOP }}
                type="target"
              />
            </Tooltip>
          ) : null}
          {isWorkflowImageExport ? (
            fieldTitle
          ) : (
            <InlineRename
              editor={
                isEditingLabel ? (
                  <InlineLabelInput
                    ariaLabel={t('nodes.fieldLabel')}
                    fontSize="sm"
                    initialValue={label}
                    // The template title is the unset label, so renaming back to it follows template changes again.
                    onCommit={(next) =>
                      editGraph({
                        fieldName: template.name,
                        label: next === template.title ? '' : next,
                        nodeId,
                        type: 'setFieldLabel',
                      })
                    }
                    onEnd={() => setIsEditingLabel(false)}
                  />
                ) : null
              }
            >
              <Tooltip
                disabled={isEditingLabel || !isPointerArmed}
                positioning={INPUT_TITLE_TOOLTIP_POSITIONING}
                content={
                  <InputFieldTooltip
                    description={description}
                    isConnected={isConnected}
                    isExposed={isExposed}
                    issue={issue}
                    label={label}
                    template={template}
                  />
                }
              >
                {fieldTitle}
              </Tooltip>
            </InlineRename>
          )}
          {!isWorkflowImageExport && isPointerArmed ? (
            <InputFieldActions
              fieldName={template.name}
              instance={instance}
              isExposed={isExposed}
              isLocked={fieldState?.isLocked ?? false}
              label={label}
              nodeId={nodeId}
              showsControl={showsControl}
              template={template}
            />
          ) : null}
        </HStack>
        {showsControl ? (
          isWorkflowImageExport ? (
            <WorkflowFieldSnapshot
              seedMode={getWorkflowFieldSeedMode(instance)}
              template={fieldState.template}
              value={fieldState.value}
            />
          ) : (
            <Box css={NODE_FIELD_WELL_CSS} mt="0.5" w="full" {...{ [WORKFLOW_NODE_FIELD_CONTROL_ATTRIBUTE]: '' }}>
              <WorkflowFieldInput
                disabled={fieldState.isLocked}
                id={`${nodeId}-${template.name}-value`}
                invalid={isInvalid}
                nodeId={nodeId}
                seedMode={getWorkflowFieldSeedMode(instance)}
                template={fieldState.template}
                value={fieldState.value}
                onChange={(value) => editGraph({ fieldName: template.name, nodeId, type: 'setFieldValue', value })}
                onSeedModeChange={(seedMode) =>
                  editGraph({ fieldName: template.name, nodeId, seedMode, type: 'setFieldSeedMode' })
                }
              />
            </Box>
          )
        ) : !isWorkflowImageExport && fieldState?.isConnected && isSeedInputField(fieldState.template) ? (
          <ProvidedByConnectionNote />
        ) : null}
        {/* On screen the reason lives in the status panel and the label's hover. */}
        {showInvalid && issue ? <Field.ErrorText srOnly>{getFieldIssueMessage(t, issue)}</Field.ErrorText> : null}
      </Field.Root>
    </Box>
  );
});

const SWITCH_CHECKED_PROPS = { bg: 'accent.solid' } as const;

/** A footer setting as a field row: its handle sits on the label, and it joins the form like any input. */
const NodeSettingRow = memo(function NodeSettingRow({
  canUseCache,
  checked,
  isConnected,
  isExposed,
  isPointerArmed,
  isSkeleton,
  name,
  nodeId,
}: {
  canUseCache: boolean;
  checked: boolean;
  isConnected: boolean;
  isExposed: boolean;
  isPointerArmed: boolean;
  isSkeleton: boolean;
  name: NodeSettingName;
  nodeId: string;
}) {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const template = getNodeSettingTemplate(name);
  const label = getNodeSettingLabel(t, name);
  const hint = getNodeSettingConnectionHint(t, name);
  const isAdminOnly = name === USE_CACHE_SETTING;
  const canEdit = !isAdminOnly || canUseCache;
  const handleTooltip = [getHandleTypeTooltip(template.type, t('nodes.any'), t), hint].filter(Boolean).join(' · ');
  const handle = (
    <Tooltip
      content={handleTooltip}
      disabled={!isPointerArmed}
      positioning={INPUT_HANDLE_TOOLTIP_POSITIONING}
      showArrow
    >
      <Handle
        id={name}
        isConnectable={canEdit}
        position={Position.Left}
        style={{ ...getWorkflowNodeHandleStyle(template.type, 'left'), left: -ROW_PADDING_X, top: PORT_TOP }}
        type="target"
      />
    </Tooltip>
  );

  if (isSkeleton) {
    return (
      <Box px={WORKFLOW_NODE_DENSITY.rowPaddingX} py={WORKFLOW_NODE_DENSITY.rowPaddingY}>
        <HStack gap="1.5" h={WORKFLOW_NODE_DENSITY.labelLine} position="relative">
          {handle}
          <SkeletonBar w="40%" />
        </HStack>
      </Box>
    );
  }

  // As a connected input: the label alone. Where the connection needs explaining, the label takes focus for it.
  const connectedTitle = (
    <Text
      color={isExposed ? 'accent.fg' : 'fg.muted'}
      css={WORKFLOW_NODE_LABEL_TEXT_CSS}
      data-node-input-field-title="true"
      focusVisibleRing="outside"
      fontSize="xs"
      rounded="l1"
      tabIndex={hint ? 0 : undefined}
    >
      {label}
    </Text>
  );
  const connectedTooltip = <NodeSettingTooltip hint={hint} label={label} />;

  return (
    <Box
      css={INPUT_ROW_CSS}
      {...{ [WORKFLOW_NODE_FIELD_ROW_ATTRIBUTE]: '' }}
      data-node-setting={name}
      px={WORKFLOW_NODE_DENSITY.rowPaddingX}
      py={WORKFLOW_NODE_DENSITY.rowPaddingY}
      w="full"
    >
      <HStack gap="1.5" h={WORKFLOW_NODE_DENSITY.labelLine} minW="0" position="relative" w="full">
        {handle}
        {isConnected && hint ? (
          // Never unarmed: arming on focus would replace the focused label and drop its focus.
          <ExplainedTooltip content={connectedTooltip} explanation={hint} positioning={INPUT_TITLE_TOOLTIP_POSITIONING}>
            {connectedTitle}
          </ExplainedTooltip>
        ) : isConnected ? (
          <Tooltip content={connectedTooltip} disabled={!isPointerArmed} positioning={INPUT_TITLE_TOOLTIP_POSITIONING}>
            {connectedTitle}
          </Tooltip>
        ) : (
          <Switch.Root
            checked={checked}
            disabled={!canEdit}
            gap="1.5"
            minW="0"
            size="sm"
            onCheckedChange={(event) =>
              editGraph(
                isAdminOnly
                  ? { nodeId, type: 'setNodeUseCache', useCache: event.checked }
                  : { isIntermediate: !event.checked, nodeId, type: 'setNodeIsIntermediate' }
              )
            }
          >
            <Switch.HiddenInput />
            <Switch.Control _checked={SWITCH_CHECKED_PROPS}>
              <Switch.Thumb />
            </Switch.Control>
            <Switch.Label color={isExposed ? 'accent.fg' : undefined} css={WORKFLOW_NODE_LABEL_TEXT_CSS} fontSize="xs">
              {label}
            </Switch.Label>
          </Switch.Root>
        )}
        {/* Beside the switch, not in its label: the mark would join the switch's accessible name. */}
        {isExposed ? (
          <Icon aria-label={t('nodes.inForm')} as={LinkIcon} boxSize="3" color="accent.fg" flexShrink={0} role="img" />
        ) : null}
        {isPointerArmed && canEdit && (!isConnected || isExposed) ? (
          <HStack data-node-field-actions="true" flexShrink={0} gap="0" ml="auto">
            <FormToggleButton fieldName={name} isExposed={isExposed} label={label} nodeId={nodeId} />
          </HStack>
        ) : null}
      </HStack>
    </Box>
  );
});

const NodeFooter = ({
  canUseCache,
  connectedNames,
  exposedNames,
  isPointerArmed,
  isSkeleton,
  names,
  node,
}: {
  canUseCache: boolean;
  connectedNames: ReadonlySet<string>;
  exposedNames: ReadonlySet<string>;
  isPointerArmed: boolean;
  isSkeleton: boolean;
  names: readonly NodeSettingName[];
  node: WorkflowInvocationNode;
}) => (
  <Box
    bg="bg.subtle"
    borderBottomRadius="lg"
    borderColor="border.subtle"
    borderTopWidth="1px"
    className="nodrag"
    data-node-footer="true"
    py="0.5"
  >
    {names.map((name) => (
      <NodeSettingRow
        key={name}
        canUseCache={canUseCache}
        checked={getNodeSettingChecked(node, name)}
        isConnected={connectedNames.has(name)}
        isExposed={exposedNames.has(name)}
        isPointerArmed={isPointerArmed}
        isSkeleton={isSkeleton}
        name={name}
        nodeId={node.id}
      />
    ))}
  </Box>
);

const OutputFieldRow = memo(function OutputFieldRow({
  isPointerArmed,
  isSkeleton,
  latestResult,
  template,
}: {
  isPointerArmed: boolean;
  isSkeleton: boolean;
  latestResult: unknown;
  template: FieldOutputTemplate;
}) {
  const isWorkflowImageExport = useIsWorkflowImageExport();
  const { t } = useTranslation();
  const handleTooltip = getHandleTypeTooltip(template.type, t('nodes.any'), t);
  const value =
    !isWorkflowImageExport && latestResult !== undefined ? formatOutputFieldValue(latestResult, template.name) : null;

  return (
    <Box px={WORKFLOW_NODE_DENSITY.rowPaddingX} py={WORKFLOW_NODE_DENSITY.rowPaddingY}>
      <Flex
        align="center"
        h={isWorkflowImageExport ? 'auto' : WORKFLOW_NODE_DENSITY.labelLine}
        justify="flex-end"
        minH={isWorkflowImageExport ? WORKFLOW_NODE_DENSITY.labelLine : undefined}
        position="relative"
      >
        <Tooltip
          content={handleTooltip}
          disabled={!isPointerArmed}
          positioning={OUTPUT_HANDLE_TOOLTIP_POSITIONING}
          showArrow
        >
          <Handle
            id={template.name}
            position={Position.Right}
            style={{ ...getWorkflowNodeHandleStyle(template.type, 'right'), right: -ROW_PADDING_X, top: PORT_TOP }}
            type="source"
          />
        </Tooltip>
        {isSkeleton ? (
          <Flex justify="flex-end" w="full">
            <SkeletonBar w="40%" />
          </Flex>
        ) : isWorkflowImageExport ? (
          <Box alignSelf="flex-start" flexShrink={0} maxW="full" textAlign="end">
            <Text
              color="fg.muted"
              css={EXPORT_OUTPUT_TITLE_CSS}
              data-workflow-export-output-title="true"
              fontSize="xs"
              lineHeight={WORKFLOW_NODE_DENSITY.labelLine}
              maxW="full"
              overflowWrap="anywhere"
              textAlign="end"
              whiteSpace="normal"
            >
              {template.title}
            </Text>
          </Box>
        ) : (
          <HStack gap="1.5" justify="flex-end" minW="0" w="full">
            {value ? (
              <Tooltip content={value.full} disabled={!isPointerArmed} positioning={OUTPUT_TOOLTIP_POSITIONING}>
                <Text
                  color="fg.subtle"
                  css={WORKFLOW_NODE_LABEL_TEXT_CSS}
                  fontSize="xs"
                  lineHeight={WORKFLOW_NODE_DENSITY.labelLine}
                  minW="0"
                >
                  {value.short}
                </Text>
              </Tooltip>
            ) : null}
            <Box flexShrink={0} maxW={value ? '60%' : 'full'} textAlign="end">
              <Tooltip
                content={<OutputFieldTooltip template={template} />}
                disabled={!isPointerArmed}
                positioning={OUTPUT_TOOLTIP_POSITIONING}
              >
                <MiddleTruncate
                  as="span"
                  color="fg.muted"
                  {...WORKFLOW_NODE_SPLIT_LABEL_TEXT_PROPS}
                  data-node-output-field-title="true"
                  fontSize="xs"
                  justifyContent="flex-end"
                  lineHeight={WORKFLOW_NODE_DENSITY.labelLine}
                  maxW="full"
                  text={template.title}
                />
              </Tooltip>
            </Box>
          </HStack>
        )}
      </Flex>
    </Box>
  );
});

const OutputScopeHeader = ({ scope }: { scope: 'iteration' | 'final' }) => {
  const { t } = useTranslation();

  return (
    <Box px={WORKFLOW_NODE_DENSITY.rowPaddingX} py={WORKFLOW_NODE_DENSITY.rowPaddingY}>
      <Text color="fg.subtle" fontSize="xs" fontWeight="600" textAlign="end">
        {scope === 'iteration' ? t('nodes.iterationOutputs') : t('nodes.finalOutputs')}
      </Text>
    </Box>
  );
};

/** Keeps every handle mounted (invisible) so edges stay attached when rows are not rendered. */
const HiddenHandles = ({
  inputTemplates,
  outputTemplates,
}: {
  inputTemplates: FieldInputTemplate[];
  outputTemplates: FieldOutputTemplate[];
}) => (
  <Box position="relative" h="0">
    {outputTemplates.map((outputTemplate) => (
      <Handle
        key={outputTemplate.name}
        id={outputTemplate.name}
        position={Position.Right}
        style={{ ...getWorkflowNodeHandleStyle(outputTemplate.type, 'right'), opacity: 0, right: 0, top: -14 }}
        type="source"
      />
    ))}
    {inputTemplates.map((inputTemplate) =>
      inputTemplate.input !== 'direct' ? (
        <Handle
          key={inputTemplate.name}
          id={inputTemplate.name}
          position={Position.Left}
          style={{ ...getWorkflowNodeHandleStyle(inputTemplate.type, 'left'), left: 0, opacity: 0, top: -14 }}
          type="target"
        />
      ) : null
    )}
  </Box>
);

const MERGED_PORT_SIZE = 14;
/** Behind a merged port: present so edges attach there, port-sized so they leave its outer side; not connectable. */
const COLLAPSED_FIELD_HANDLE_STYLE = {
  height: MERGED_PORT_SIZE,
  minHeight: 0,
  minWidth: 0,
  visibility: 'hidden',
  width: MERGED_PORT_SIZE,
} as const;

const MergedPort = ({ side }: { side: 'left' | 'right' }) => (
  <Box
    aria-hidden
    bg="border.emphasized"
    boxShadow="0 0 0 1.5px var(--xy-background-color, {colors.bg})"
    boxSize={`${MERGED_PORT_SIZE}px`}
    data-collapsed-port={side}
    pointerEvents="none"
    position="absolute"
    rounded="3px"
    top="50%"
    transform={side === 'left' ? 'translate(-50%, -50%)' : 'translate(50%, -50%)'}
    {...(side === 'left' ? { left: '0' } : { right: '0' })}
  />
);

/** Every field keeps a hidden, unconnectable handle at the merged port, so edges draw from it unchanged. */
const CollapsedPorts = ({
  connected,
  inputTemplates,
  outputTemplates,
}: {
  /** In a large graph's compact mode, only the handles with edges mount, as `CompactHiddenHandles` does. */
  connected?: { sources: readonly string[]; targets: readonly string[] };
  inputTemplates: FieldInputTemplate[];
  outputTemplates: FieldOutputTemplate[];
}) => {
  const targetTemplates = inputTemplates.filter((inputTemplate) => inputTemplate.input !== 'direct');
  const targetHandles = connected
    ? targetTemplates.filter((inputTemplate) => connected.targets.includes(inputTemplate.name))
    : targetTemplates;
  const sourceHandles = connected
    ? outputTemplates.filter((outputTemplate) => connected.sources.includes(outputTemplate.name))
    : outputTemplates;

  return (
    <>
      {targetTemplates.length > 0 ? <MergedPort side="left" /> : null}
      {targetHandles.map((inputTemplate) => (
        <Handle
          key={inputTemplate.name}
          id={inputTemplate.name}
          isConnectable={false}
          position={Position.Left}
          style={COLLAPSED_FIELD_HANDLE_STYLE}
          type="target"
        />
      ))}
      {outputTemplates.length > 0 ? <MergedPort side="right" /> : null}
      {sourceHandles.map((outputTemplate) => (
        <Handle
          key={outputTemplate.name}
          id={outputTemplate.name}
          isConnectable={false}
          position={Position.Right}
          style={COLLAPSED_FIELD_HANDLE_STYLE}
          type="source"
        />
      ))}
    </>
  );
};

const CompactHiddenHandles = ({
  connectedSourceHandles,
  edgedTargetHandles,
  inputTemplates,
  outputTemplates,
}: {
  connectedSourceHandles: string[];
  edgedTargetHandles: readonly string[];
  inputTemplates: FieldInputTemplate[];
  outputTemplates: FieldOutputTemplate[];
}) => {
  const connectedSources = new Set(connectedSourceHandles);
  const edgedTargets = new Set(edgedTargetHandles);

  return (
    <HiddenHandles
      inputTemplates={inputTemplates.filter((inputTemplate) => edgedTargets.has(inputTemplate.name))}
      outputTemplates={outputTemplates.filter((outputTemplate) => connectedSources.has(outputTemplate.name))}
    />
  );
};

const CompactNodeBody = ({ inputCount, outputCount }: { inputCount: number; outputCount: number }) => {
  const { t } = useTranslation();

  return (
    <Flex
      align="center"
      color="fg.muted"
      fontSize="xs"
      gap="2"
      px={WORKFLOW_NODE_DENSITY.rowPaddingX}
      {...getWorkflowNodeBodyProps()}
    >
      <Text>{t('nodes.inputCount', { count: inputCount })}</Text>
      <Text>·</Text>
      <Text>{t('nodes.outputCount', { count: outputCount })}</Text>
      <Text ms="auto">{t('nodes.selectForFields')}</Text>
    </Flex>
  );
};

const getTemplatelessNodeMessage = (
  t: TFunction,
  { documentNode, templateStatus }: InvocationFlowNodeType['data'],
  isCompact: boolean
): string =>
  templateStatus === 'loading'
    ? t('nodes.loadingNode')
    : templateStatus === 'error'
      ? t('nodes.nodeDefinitionsUnavailable')
      : isCompact
        ? t('nodes.unknownNodeType')
        : t('nodes.unknownNodeTypeOnBackend', { type: documentNode.data.type });

const MissingNodeTypeAction = () => {
  const { t } = useTranslation();
  const canManageNodes = useWorkflowCapabilitiesSelector((capabilities) => capabilities.canManageNodes);
  const openNodesManager = useOpenNodesManager();

  return canManageNodes ? (
    <Button alignSelf="flex-start" className="nodrag" mt="1.5" size="xs" variant="outline" onClick={openNodesManager}>
      {t('nodes.openNodesManager')}
    </Button>
  ) : (
    <Text color="fg.subtle" fontSize="xs">
      {t('nodes.unknownNodeTypeAskAdmin')}
    </Text>
  );
};

const CompactInvocationNode = ({ data, selected }: NodeProps<InvocationFlowNodeType>) => {
  const { t } = useTranslation();
  const node = data.documentNode;
  const templateView = data.template;
  const executionStatus = useWorkflowNodeExecutionSelector(node.id, selectExecutionStatus);
  const inputTemplates = templateView?.inputTemplates ?? [];
  const outputTemplates = templateView?.outputTemplates ?? [];
  const settingTemplates = getShownNodeSettingNames(
    templateView?.template,
    data.canUseCache,
    data.edgedTargetHandles
  ).map(getNodeSettingTemplate);
  const title = node.data.label || templateView?.template.title || node.data.type;
  const fieldIssues = toNodeFieldIssues(node, data.fieldStates);
  const { chrome, status } = getInvocationNodeState({
    execution: executionStatus ? { status: executionStatus } : null,
    hasFieldIssues: fieldIssues.length > 0,
    isMissingTemplate: !templateView && data.templateStatus === 'loaded',
    updateStatus: templateView ? getNodeUpdateStatus(node, templateView.template) : null,
  });
  const { tone } = getWorkflowNodeAppearance({ ...chrome, selected: false });
  const isCollapsed = templateView !== null && !node.data.isOpen;

  // Compact nodes stay cheap in a large graph: the status is a plain mark named for what it means, with no tooltip.
  return (
    <NodeShell chrome={chrome} selected={selected ?? false}>
      <Flex
        {...getWorkflowNodeHeaderProps({
          endsWithButton: templateView !== null && status !== null,
          roundedBottom: isCollapsed,
          tone,
        })}
      >
        {templateView ? <NodeClassificationIcon classification={templateView.template.classification} isPlain /> : null}
        <MiddleTruncate {...WORKFLOW_NODE_SPLIT_LABEL_TEXT_PROPS} fontWeight="600" minW="0" text={title} />
        <BatchGroupSuffix node={node} />
        <Box flex="1" />
        {templateView ? (
          <NodeStatusButton isPlain issues={fieldIssues} node={node} status={status} template={templateView.template} />
        ) : null}
      </Flex>
      {isCollapsed ? (
        <CollapsedPorts
          connected={{ sources: data.connectedSourceHandles, targets: data.edgedTargetHandles }}
          inputTemplates={[...inputTemplates, ...settingTemplates]}
          outputTemplates={outputTemplates}
        />
      ) : (
        <>
          {templateView ? (
            <CompactNodeBody inputCount={inputTemplates.length} outputCount={outputTemplates.length} />
          ) : (
            <Text color="fg.subtle" fontSize="xs" px="3" {...getWorkflowNodeBodyProps()} py="2">
              {getTemplatelessNodeMessage(t, data, true)}
            </Text>
          )}
          <CompactHiddenHandles
            connectedSourceHandles={data.connectedSourceHandles}
            edgedTargetHandles={data.edgedTargetHandles}
            inputTemplates={[...inputTemplates, ...settingTemplates]}
            outputTemplates={outputTemplates}
          />
        </>
      )}
    </NodeShell>
  );
};

const ExpandedInvocationNode = ({ data, selected }: NodeProps<InvocationFlowNodeType>) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const isWorkflowImageExport = useIsWorkflowImageExport();
  const isZoomedOut = useIsZoomedOut();
  const node = data.documentNode;
  const templateView = data.template;
  const executionStatus = useWorkflowNodeExecutionSelector(node.id, selectExecutionStatus);
  const latestOutput = useWorkflowNodeExecutionSelector(node.id, selectLatestOutput, Object.is);
  const [isPointerArmed, setIsPointerArmed] = useState(false);
  const armPointer = useCallback(() => setIsPointerArmed(true), []);
  const fieldIssues = useMemo(() => toNodeFieldIssues(node, data.fieldStates), [data.fieldStates, node]);
  const issuesByField = useMemo(
    () =>
      new Map(
        fieldIssues.flatMap((fieldIssue) => fieldIssue.markedFieldNames.map((name) => [name, fieldIssue] as const))
      ),
    [fieldIssues]
  );

  if (!templateView) {
    const isMissing = !isWorkflowImageExport && data.templateStatus === 'loaded';

    return (
      <NodeShell chrome={{ invalid: isMissing }} selected={selected ?? false}>
        <HStack gap="1.5" minW={isWorkflowImageExport ? '0' : undefined} p="3">
          {isMissing ? <Icon as={TriangleAlertIcon} boxSize="3.5" color="fg.error" /> : null}
          <Stack flex={isWorkflowImageExport ? '1' : undefined} gap="0" minW={isWorkflowImageExport ? '0' : undefined}>
            {isWorkflowImageExport ? (
              <MiddleTruncate
                data-workflow-export-node-title="true"
                data-workflow-export-static-node-content="true"
                fontWeight="600"
                minW="0"
                text={node.data.label || node.data.type}
              />
            ) : (
              <Text fontWeight="600">{node.data.label || node.data.type}</Text>
            )}
            {!isWorkflowImageExport ? (
              <Text color="fg.subtle" fontSize="xs">
                {getTemplatelessNodeMessage(t, data, false)}
              </Text>
            ) : null}
            {isMissing ? <MissingNodeTypeAction /> : null}
          </Stack>
        </HStack>
      </NodeShell>
    );
  }

  const template = templateView.template;
  const exposedFieldNames = new Set(data.exposedFieldNames);
  const inputTemplates = templateView.inputTemplates;
  const outputTemplates = templateView.outputTemplates;
  const outputTemplatesByName = new Map(outputTemplates.map((template) => [template.name, template]));
  const outputRows = getOutputFieldRows(getOutputFieldNamesByScope(outputTemplates));
  const isOpen = node.data.isOpen || isWorkflowImageExport;
  const { chrome, status } = isWorkflowImageExport
    ? { chrome: undefined, status: null }
    : getInvocationNodeState({
        execution: executionStatus ? { status: executionStatus } : null,
        hasFieldIssues: fieldIssues.length > 0,
        updateStatus: getNodeUpdateStatus(node, template),
      });
  const { tone } = getWorkflowNodeAppearance({ ...chrome, selected: false });
  const isCompact = data.isCompact && !selected && !isWorkflowImageExport;
  const settingNames = getShownNodeSettingNames(template, data.canUseCache, data.edgedTargetHandles);
  const settingTemplates = settingNames.map(getNodeSettingTemplate);
  const connectedNames = new Set(data.connectedTargetHandles);
  const edgedNames = new Set(data.edgedTargetHandles);
  const withFooter = !isWorkflowImageExport && settingNames.length > 0;
  const latestResult = isWorkflowImageExport ? undefined : latestOutput;
  const title = node.data.label || template.title;
  const isRowPointerArmed = isPointerArmed && !isWorkflowImageExport;

  return (
    <NodeShell
      chrome={chrome}
      selected={selected ?? false}
      onArm={isPointerArmed || isWorkflowImageExport ? undefined : armPointer}
    >
      {/* Buttons at either end of the header sit at the same inset from the border. */}
      <Flex
        {...getWorkflowNodeHeaderProps({
          endsWithButton: !isWorkflowImageExport && !isZoomedOut,
          roundedBottom: !isOpen,
          startsWithButton: !isWorkflowImageExport,
          tone,
        })}
        gap="0.5"
      >
        {!isWorkflowImageExport ? (
          <WorkflowNodeHeaderButton
            aria-label={isOpen ? t('nodes.collapseNode') : t('nodes.expandNode')}
            className="nodrag"
            content={isOpen ? t('nodes.collapseNode') : t('nodes.expandNode')}
            onClick={() => editGraph({ isOpen: !isOpen, nodeId: node.id, type: 'setNodeIsOpen' })}
          >
            <Icon as={isOpen ? ChevronDownIcon : ChevronRightIcon} boxSize="3.5" />
          </WorkflowNodeHeaderButton>
        ) : null}
        {!isWorkflowImageExport && !isZoomedOut ? (
          <NodeClassificationIcon classification={template.classification} />
        ) : null}
        {isZoomedOut ? (
          <MiddleTruncate {...WORKFLOW_NODE_SPLIT_LABEL_TEXT_PROPS} fontWeight="600" minW="0" text={title} />
        ) : (
          <>
            <NodeTitle isWorkflowImageExport={isWorkflowImageExport} node={node} title={title} />
            <BatchGroupSuffix node={node} />
            <Box flex="1" />
            {!isWorkflowImageExport ? (
              <>
                <NodeStatusButton issues={fieldIssues} node={node} status={status} template={template} />
                <NodeInfoButton node={node} template={template} />
              </>
            ) : null}
          </>
        )}
      </Flex>
      {isOpen && isCompact ? (
        <>
          <CompactNodeBody inputCount={inputTemplates.length} outputCount={outputTemplates.length} />
          <HiddenHandles inputTemplates={[...inputTemplates, ...settingTemplates]} outputTemplates={outputTemplates} />
        </>
      ) : isOpen ? (
        <Box {...getWorkflowNodeBodyProps({ roundedBottom: !withFooter })}>
          {outputRows.map((row) =>
            row.type === 'header' ? (
              <OutputScopeHeader key={`output-scope-${row.scope}`} scope={row.scope} />
            ) : (
              <OutputFieldRow
                key={row.fieldName}
                isPointerArmed={isRowPointerArmed}
                isSkeleton={isZoomedOut}
                latestResult={latestResult}
                template={outputTemplatesByName.get(row.fieldName) as FieldOutputTemplate}
              />
            )
          )}
          {inputTemplates.map((inputTemplate) => (
            <InputFieldRow
              key={inputTemplate.name}
              fieldState={data.fieldStates?.fields.get(inputTemplate.name)}
              instance={node.data.inputs[inputTemplate.name]}
              issue={issuesByField.get(inputTemplate.name) ?? null}
              isExposed={exposedFieldNames.has(inputTemplate.name)}
              isPointerArmed={isRowPointerArmed}
              isSkeleton={isZoomedOut}
              nodeId={node.id}
              template={inputTemplate}
            />
          ))}
          {!isWorkflowImageExport && shouldShowCallSavedWorkflowLoadingHint(node) ? (
            <Text color="fg.subtle" fontSize="xs" px={WORKFLOW_NODE_DENSITY.rowPaddingX} py="1">
              {t('nodes.savedWorkflowDetailLoading')}
            </Text>
          ) : !isWorkflowImageExport && shouldShowCallSavedWorkflowNoExposedFieldsHint(node) ? (
            <Text color="fg.subtle" fontSize="xs" px={WORKFLOW_NODE_DENSITY.rowPaddingX} py="1">
              {t('nodes.savedWorkflowNoExposedFields')}
            </Text>
          ) : null}
        </Box>
      ) : (
        <CollapsedPorts inputTemplates={[...inputTemplates, ...settingTemplates]} outputTemplates={outputTemplates} />
      )}
      {isOpen && !isCompact && withFooter ? (
        <NodeFooter
          canUseCache={data.canUseCache}
          connectedNames={connectedNames}
          exposedNames={exposedFieldNames}
          isPointerArmed={isRowPointerArmed}
          isSkeleton={isZoomedOut}
          names={settingNames}
          node={node}
        />
      ) : null}
      {/* The export draws no footer, yet an edge into a setting still needs its anchor. */}
      {isWorkflowImageExport ? (
        <HiddenHandles
          inputTemplates={settingTemplates.filter((setting) => edgedNames.has(setting.name))}
          outputTemplates={[]}
        />
      ) : null}
    </NodeShell>
  );
};

const InvocationFlowNodeComponent = (props: NodeProps<InvocationFlowNodeType>) => {
  const isWorkflowImageExport = useIsWorkflowImageExport();

  return props.data.isCompact && !props.selected && !isWorkflowImageExport ? (
    <CompactInvocationNode {...props} />
  ) : (
    <ExpandedInvocationNode {...props} />
  );
};

export const InvocationFlowNode = memo(InvocationFlowNodeComponent);
