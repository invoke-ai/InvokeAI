import type { SeedMode } from '@platform/core/seed';

import { Alert, Box, Field, HStack, Icon, Input, Stack, Text } from '@chakra-ui/react';
import {
  isInvocationNode,
  type NodeFieldFormElement,
  type ProjectGraphState,
  type WorkflowInvocationNode,
} from '@features/workflow/contracts';
import { getWorkflowFieldSeedMode, isSeedInputField } from '@features/workflow/graph';
import { useInvocationTemplatesSelector } from '@features/workflow/react';
import { getFieldIssueReason } from '@features/workflow/ui/editor/nodeStatusText';
import { ExplainedTooltip } from '@features/workflow/ui/ExplainedTooltip';
import { WorkflowFieldInput } from '@features/workflow/ui/fields/WorkflowFieldInput';
import { getNodeSettingConnectionHint, getNodeSettingLabel } from '@features/workflow/ui/nodeSettingText';
import { useProjectGraphCommands } from '@features/workflow/ui/useProjectGraphCommands';
import { useWorkflowCapabilitiesSelector, useWorkflowProjectSelector } from '@features/workflow/ui/WorkflowUiContext';
import {
  cloneWorkflowFieldDefault,
  getEffectiveWorkflowFieldDescription,
  getNodeFieldFormSettings,
  getNodeSettingChecked,
  getNodeSettingTemplate,
  getRandomWorkflowFieldValue,
  isDirectInputField,
  isNamedAutoBoard,
  isWorkflowFieldValueDefault,
  nodeOffersSetting,
  USE_CACHE_SETTING,
  getWorkflowBatchGroupId,
  isWorkflowBatchNodeType,
  judgeWorkflowFields,
  type NodeSettingName,
} from '@features/workflow/utility';
import { FieldLabel, IconButton, Tooltip } from '@platform/ui';
import { DicesIcon, RotateCcwIcon } from 'lucide-react';
import { useCallback, useMemo, useState, type ChangeEvent } from 'react';
import { useTranslation } from 'react-i18next';

import { LinkifiedText } from './LinkifiedText';

/** Resolves a form element's node, field instance, input template and judged state against the document. */
export const useNodeFieldBinding = (element: NodeFieldFormElement, projectGraph: ProjectGraphState) => {
  const { t } = useTranslation();
  const templates = useInvocationTemplatesSelector((snapshot) => snapshot.templates);
  const { fieldName, nodeId } = element.data.fieldIdentifier;
  const node = projectGraph.nodes.find((candidate) => candidate.id === nodeId);
  const invocationNode = node && isInvocationNode(node) ? node : null;
  // One subscription for both: every mounted card has this binding.
  const { hasAutoBoard, projectId } = useWorkflowProjectSelector((project) => ({
    hasAutoBoard: isNamedAutoBoard(project.autoBoardId),
    projectId: project.id,
  }));
  const judgement = judgeWorkflowFields(projectGraph, templates, { hasAutoBoard });
  const fieldState = judgement.nodes.get(nodeId)?.fields.get(fieldName);
  const template = fieldState?.nodeTemplate;
  const instance = invocationNode?.data.inputs[fieldName];
  const formSettings = template ? getNodeFieldFormSettings(element.data.settings, template) : null;
  const groupId =
    invocationNode && isWorkflowBatchNodeType(invocationNode.data.type)
      ? getWorkflowBatchGroupId(invocationNode)
      : null;
  const groupSuffix = groupId === null ? '' : ` (${groupId === 'None' ? t('nodes.noBatchGroup') : groupId})`;
  const nodeContext = invocationNode
    ? `${invocationNode.data.label || templates[invocationNode.data.type]?.title || invocationNode.data.type}${groupSuffix}`
    : '';

  // A node setting has no field instance or judged state; it is bound while its node still offers it.
  const setting =
    invocationNode && nodeOffersSetting(templates[invocationNode.data.type], fieldName) ? fieldName : null;
  // The edges the compiler resolves, not the raw ones: a connector nothing feeds provides no value.
  const isSettingConnected = judgement.connectedInputs.get(nodeId)?.includes(fieldName) ?? false;

  return {
    fieldName,
    fieldState,
    formSettings,
    instance,
    invocationNode,
    isSettingConnected,
    nodeContext,
    nodeId,
    projectId,
    setting,
    template,
  };
};

/** A form entry for Use cache or Save to Gallery: the node's own switch, its label held by the element. */
const NodeSettingFieldControl = ({
  element,
  invocationNode,
  isLabelEditable,
  nodeContext,
  setting,
  isConnected,
}: {
  element: NodeFieldFormElement;
  invocationNode: WorkflowInvocationNode;
  isLabelEditable: boolean;
  isConnected: boolean;
  nodeContext: string;
  setting: NodeSettingName;
}) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const canUseCache = useWorkflowCapabilitiesSelector((capabilities) => capabilities.canUseCache);
  const [draftLabel, setDraftLabel] = useState<string | null>(null);
  const defaultLabel = getNodeSettingLabel(t, setting);
  const label = element.data.label || defaultLabel;
  const isRestricted = setting === USE_CACHE_SETTING && !canUseCache;
  const hint = getNodeSettingConnectionHint(t, setting);
  const checked = getNodeSettingChecked(invocationNode, setting);
  // The switch is named by its template's title: the label shown beside it, renamed or translated.
  const template = useMemo(() => ({ ...getNodeSettingTemplate(setting), title: label }), [label, setting]);
  const onChange = useCallback(
    (value: unknown) =>
      editGraph(
        setting === USE_CACHE_SETTING
          ? { nodeId: invocationNode.id, type: 'setNodeUseCache', useCache: value === true }
          : { isIntermediate: value !== true, nodeId: invocationNode.id, type: 'setNodeIsIntermediate' }
      ),
    [editGraph, invocationNode.id, setting]
  );
  const onLabelChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      setDraftLabel(event.currentTarget.value);
      // The default label is the unset one, so typing it back follows the translation again.
      const next = event.currentTarget.value;

      editGraph({ elementId: element.id, label: next === defaultLabel ? '' : next, type: 'setNodeFieldLabel' });
    },
    [defaultLabel, editGraph, element.id]
  );
  const onLabelBlur = useCallback(() => setDraftLabel(null), []);
  const onLabelFocus = useCallback(() => setDraftLabel(label), [label]);

  // Only administrators see the cache switch in the form; the builder keeps the card so it can still move or go.
  if (isRestricted && !isLabelEditable) {
    return null;
  }

  // What the connection means; the name of the entry takes focus and is described by it.
  const explanation = isConnected ? hint : null;
  const labelInput = (
    <Input
      aria-label={t('nodes.fieldLabel')}
      color="fg.muted"
      fontSize="xs"
      fontWeight="600"
      h="5"
      placeholder={defaultLabel}
      value={draftLabel ?? label}
      variant="flushed"
      w="full"
      onBlur={onLabelBlur}
      onChange={onLabelChange}
      onFocus={onLabelFocus}
    />
  );
  const nameTooltip = [`${nodeContext} → ${defaultLabel}`, explanation].filter(Boolean).join(' · ');
  const name = (
    <Stack flex="1" focusVisibleRing="outside" gap="0" minW="0" rounded="l1" tabIndex={explanation ? 0 : undefined}>
      <FieldLabel>{label}</FieldLabel>
    </Stack>
  );

  return (
    <Field.Root minW="0" w="full">
      <Stack gap="1" minW="0" w="full">
        <HStack gap="1" minH="6" minW="0" w="full">
          {isLabelEditable ? (
            explanation ? (
              <ExplainedTooltip content={explanation} explanation={explanation}>
                {labelInput}
              </ExplainedTooltip>
            ) : (
              labelInput
            )
          ) : explanation ? (
            <ExplainedTooltip content={nameTooltip} explanation={explanation}>
              {name}
            </ExplainedTooltip>
          ) : (
            <Tooltip content={nameTooltip}>{name}</Tooltip>
          )}
        </HStack>
        {isConnected ? (
          <Text color="fg.subtle" fontSize="xs">
            {t('nodes.providedByConnection')}
          </Text>
        ) : (
          <WorkflowFieldInput
            disabled={isRestricted}
            id={`${element.id}-value`}
            nodeId={invocationNode.id}
            template={template}
            value={checked}
            onChange={onChange}
          />
        )}
        {isRestricted ? (
          <Text color="fg.subtle" fontSize="xs">
            {t('nodes.useCacheAdminOnly')}
          </Text>
        ) : null}
      </Stack>
    </Field.Root>
  );
};

export const NodeFieldControl = ({
  element,
  isLabelEditable = false,
  projectGraph,
}: {
  element: NodeFieldFormElement;
  /** Builder mode renders the label as an input bound to the field instance label. */
  isLabelEditable?: boolean;
  projectGraph: ProjectGraphState;
}) => {
  const { t } = useTranslation();
  const { editGraph } = useProjectGraphCommands();
  const {
    fieldName,
    fieldState,
    formSettings,
    instance,
    invocationNode,
    isSettingConnected,
    nodeContext,
    nodeId,
    projectId,
    setting,
    template,
  } = useNodeFieldBinding(element, projectGraph);
  // The form stays mounted across a workflow switch; a value that arrives later (an upload) must still land in the
  // workflow this control rendered.
  const target = useMemo(() => ({ projectId, workflowId: projectGraph.id }), [projectId, projectGraph.id]);
  // Seed focused label drafts from displayed text, including template fallback.
  const [draftLabel, setDraftLabel] = useState<string | null>(null);

  const isConnected = fieldState?.isConnected ?? false;
  const isLocked = fieldState?.isLocked ?? false;
  const label = instance?.label || template?.title || '';
  const description = getEffectiveWorkflowFieldDescription(instance, template);
  const invalidReason = fieldState?.issue ? getFieldIssueReason(t, fieldState.issue) : null;
  const isInvalid = invalidReason !== null;
  const canReset =
    !!template &&
    !isConnected &&
    !isLocked &&
    isDirectInputField(template) &&
    !isWorkflowFieldValueDefault(template, instance?.value);
  const labelInputId = `${element.id}-label-input`;
  const valueInputId = `${element.id}-value`;
  const onResetClick = useCallback(
    () =>
      editGraph({
        fieldName,
        nodeId,
        type: 'setFieldValue',
        value: template ? cloneWorkflowFieldDefault(template) : undefined,
      }),
    [editGraph, fieldName, nodeId, template]
  );
  const onLabelBlur = useCallback(() => setDraftLabel(null), []);
  const onLabelChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      setDraftLabel(event.currentTarget.value);
      editGraph({ fieldName, label: event.currentTarget.value, nodeId, type: 'setFieldLabel' });
    },
    [editGraph, fieldName, nodeId]
  );
  const onLabelFocus = useCallback(() => setDraftLabel(label), [label]);
  const onValueChange = useCallback(
    (value: unknown) => editGraph({ fieldName, nodeId, type: 'setFieldValue', value }, target),
    [editGraph, fieldName, nodeId, target]
  );
  const onSeedModeChange = useCallback(
    (seedMode: SeedMode) => editGraph({ fieldName, nodeId, seedMode, type: 'setFieldSeedMode' }),
    [editGraph, fieldName, nodeId]
  );
  // The field's template, narrowed by every card exposing it, so each card, the node row and the seed planner agree on
  // whether it is a seed.
  const effectiveTemplate = fieldState?.template;
  const isSeed = !!effectiveTemplate && isSeedInputField(effectiveTemplate);
  const showsShuffle =
    element.data.showShuffle && !!effectiveTemplate && !isConnected && !isLocked && fieldState.canShuffle && !isSeed;
  const onShuffleClick = useCallback(() => {
    if (effectiveTemplate) {
      editGraph({ fieldName, nodeId, type: 'setFieldValue', value: getRandomWorkflowFieldValue(effectiveTemplate) });
    }
  }, [editGraph, effectiveTemplate, fieldName, nodeId]);

  if (invocationNode && setting) {
    return (
      <NodeSettingFieldControl
        element={element}
        invocationNode={invocationNode}
        isConnected={isSettingConnected}
        isLabelEditable={isLabelEditable}
        nodeContext={nodeContext}
        setting={setting}
      />
    );
  }

  if (!invocationNode || !template || !fieldState) {
    return (
      <Alert.Root status="error" variant="surface">
        <Alert.Indicator />
        <Alert.Title>{t('nodes.fieldUnavailable')}</Alert.Title>
      </Alert.Root>
    );
  }
  const resetButton = canReset ? (
    <Tooltip content={t('nodes.resetToDefault')}>
      <IconButton
        aria-label={t('nodes.resetFieldToDefault', { label })}
        color="fg.subtle"
        flexShrink={0}
        size="sm"
        variant="ghost"
        onClick={onResetClick}
      >
        <Icon as={RotateCcwIcon} boxSize="3" />
      </IconButton>
    </Tooltip>
  ) : null;

  return (
    <Field.Root invalid={isInvalid} minW="0" w="full">
      <Stack gap="1" minW="0" w="full">
        {/* The label row is always as tall as the reset button, so the input below never moves when it appears. */}
        {isLabelEditable ? (
          <HStack gap="1" minH="6" minW="0" w="full">
            <Input
              aria-label={t('nodes.fieldLabel')}
              color={isInvalid ? 'fg.error' : 'fg.muted'}
              fontSize="xs"
              fontWeight="600"
              h="5"
              id={labelInputId}
              placeholder={template.title}
              value={draftLabel ?? label}
              variant="flushed"
              w="full"
              onBlur={onLabelBlur}
              onChange={onLabelChange}
              onFocus={onLabelFocus}
            />
            {resetButton}
          </HStack>
        ) : (
          <HStack gap="1" minH="6" minW="0" w="full">
            <Tooltip content={`${nodeContext} → ${template.title}`}>
              <Stack color={isInvalid ? 'fg.error' : undefined} flex="1" gap="0" minW="0">
                <FieldLabel>{label}</FieldLabel>
              </Stack>
            </Tooltip>
            {resetButton}
          </HStack>
        )}
        {isConnected ? (
          <Text color="fg.subtle" fontSize="xs">
            {t('nodes.providedByConnection')}
          </Text>
        ) : (
          <HStack alignItems="start" gap="1" minW="0" w="full">
            <Box flex="1" minW="0">
              <WorkflowFieldInput
                disabled={fieldState.isLocked}
                formSettings={formSettings}
                id={valueInputId}
                invalid={isInvalid}
                nodeId={nodeId}
                seedMode={getWorkflowFieldSeedMode(instance)}
                template={fieldState.formTemplates.get(element.id) ?? fieldState.template}
                value={fieldState.value}
                workflowId={projectGraph.id}
                onChange={onValueChange}
                onSeedModeChange={isSeed ? onSeedModeChange : undefined}
              />
            </Box>
            {showsShuffle ? (
              <Tooltip content={t('common.shuffle')}>
                <IconButton
                  aria-label={t('nodes.shuffleField', { label })}
                  color="fg.muted"
                  flexShrink={0}
                  variant="outline"
                  onClick={onShuffleClick}
                >
                  <Icon as={DicesIcon} boxSize="3.5" />
                </IconButton>
              </Tooltip>
            ) : null}
          </HStack>
        )}
        {/* Below the control, as `Field` places helper text: side-by-side fields keep their inputs level. */}
        {element.data.showDescription && description ? (
          <LinkifiedText color="fg.subtle" fontSize="xs" whiteSpace="pre-wrap">
            {description}
          </LinkifiedText>
        ) : null}
        {invalidReason ? <Field.ErrorText fontSize="xs">{invalidReason}</Field.ErrorText> : null}
      </Stack>
    </Field.Root>
  );
};
