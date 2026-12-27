import type {
  CollapsibleFormElement,
  ProjectGraphState,
  WorkflowForm,
  WorkflowFormElement,
} from '@features/workflow/contracts';
import type { KeyboardEvent } from 'react';

import { Box, Collapsible, Flex, Icon, Separator, Stack, Text } from '@chakra-ui/react';
import { useInvocationTemplatesSelector } from '@features/workflow/react';
import {
  useWorkflowHostCommands,
  useWorkflowProjectSelector,
  useWorkflowUi,
} from '@features/workflow/ui/WorkflowUiContext';
import { getFormChildren, isNamedAutoBoard } from '@features/workflow/utility';
import { Button } from '@platform/ui';
import { ChevronRightIcon, CircleAlertIcon } from 'lucide-react';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { getFormSectionOpenState, isFormSectionOpen, updateFormSectionOpenState } from './formSections';
import { getInvalidNodeFieldElementIds, sectionHasInvalidField } from './formSectionStatus';
import { LinkifiedText } from './LinkifiedText';
import { NodeFieldControl } from './NodeFieldControl';

type FormViewContext = {
  projectGraph: ProjectGraphState;
  openSections: Readonly<Record<string, boolean>>;
  invalidFieldIds: ReadonlySet<string>;
  onSectionOpenChange: (sectionId: string, open: boolean) => void;
};

type FormLayout = 'row' | 'column';

// Mirrors GenerateCollapsibleSection tray styling across the feature boundary (tested for visual parity).
const ROOT_INSET = '1';
const ROOT_HEADING_STYLES = {
  '&:not(:first-child)': { borderTopWidth: '1px', mx: `-${ROOT_INSET}`, pt: '3', px: ROOT_INSET },
  // An authored divider or a closed collapsible section above already drew the line. With equal specificity, this must
  // follow the rule above.
  '[data-form-divider] + &, &[data-after-closed-section]': {
    borderTopWidth: 0,
    mx: 0,
    pt: 0,
    px: 0,
  },
} as const;

const CHIP_SHOWN_BG = 'color-mix(in oklab, {colors.bg} 50%, {colors.bg.subtle})';
const SEAM_RADIUS = '2px';
const TRAY_BG = 'bg.muted';
const OPEN_INDICATOR_STYLES = { transform: 'rotate(90deg)' };
const POINTED = ':has(> [data-part="trigger"]:hover)';
const SECTION_STYLES = {
  [`&:is([data-state="open"], ${POINTED}), .workflow-form-section:is([data-state="open"], ${POINTED}) + &, &[data-prev-open]`]:
    {
      borderTopColor: 'transparent',
    },
  [`&:is([data-state="open"], ${POINTED})`]: { borderBottomColor: 'transparent' },
} as const;
const TRIGGER_STYLES = {
  '&[data-state="open"]': { color: 'fg', pb: '2px' },
  '&[data-state="open"] > [data-section-chip]': { bg: CHIP_SHOWN_BG, borderBottomRadius: SEAM_RADIUS },
  '&:hover > [data-section-chip]': { bg: TRAY_BG },
  '&:not([data-state="open"]):hover': { color: 'fg' },
  '& > [data-section-chip][data-issues]': { bg: 'bg.error', color: 'fg.error' },
  '&:hover > [data-section-chip][data-issues]': { bg: 'red.hoverTint/20' },
  '&:focus-visible': { outline: 'none' },
  '&:focus-visible > [data-section-chip]': {
    outline: '2px solid',
    outlineColor: 'accent.solid',
    outlineOffset: '-2px',
  },
} as const;
const FIELDS_STYLES = {
  '--wb-field-surface': '{colors.bg.muted}',
  transformOrigin: 'top',
  '[data-part="content"][data-state="open"] > &': {
    animationDuration: 'moderate',
    animationName: 'wb-section-scale-in',
  },
  '[data-part="content"][data-state="closed"] > &': {
    animationDuration: 'moderate',
    animationName: 'wb-section-scale-out',
  },
} as const;

export const LinearFormView = ({ projectGraph }: { projectGraph: ProjectGraphState }) => {
  const { t } = useTranslation();
  const { widgets } = useWorkflowHostCommands();
  const { project } = useWorkflowUi();
  const templatesStatus = useInvocationTemplatesSelector((snapshot) => snapshot.status);
  const templates = useInvocationTemplatesSelector((snapshot) => snapshot.templates);
  const projectId = useWorkflowProjectSelector((snapshot) => snapshot.id);
  const hasAutoBoard = useWorkflowProjectSelector((snapshot) => isNamedAutoBoard(snapshot.autoBoardId));
  const storedOpenSections = useWorkflowProjectSelector((snapshot) => snapshot.workflowValues?.formSectionsOpen);
  const rootChildren = getFormChildren(projectGraph.form);
  const root = projectGraph.form.elements[projectGraph.form.rootElementId];
  const layout = root?.type === 'container' ? root.data.layout : 'column';
  const invalidFieldIds = useMemo(
    () => getInvalidNodeFieldElementIds(projectGraph, templatesStatus, templates, { hasAutoBoard }),
    [hasAutoBoard, projectGraph, templates, templatesStatus]
  );
  const openSections = useMemo(
    () => getFormSectionOpenState({ formSectionsOpen: storedOpenSections }, projectGraph.id),
    [projectGraph.id, storedOpenSections]
  );
  const onOpenWorkflowEditorClick = useCallback(
    () => widgets.open({ region: 'center', widgetId: 'workflow' }),
    [widgets]
  );
  const onSectionOpenChange = useCallback(
    (sectionId: string, open: boolean) => {
      const snapshot = project.getSnapshot();
      if (snapshot.id !== projectId || snapshot.projectGraph?.id !== projectGraph.id) {
        return;
      }
      const validSectionIds = new Set(
        Object.values(snapshot.projectGraph.form.elements)
          .filter((element) => element.type === 'collapsible')
          .map((element) => element.id)
      );
      widgets.patchValues(
        'workflow',
        updateFormSectionOpenState(snapshot.workflowValues, projectGraph.id, sectionId, open, validSectionIds)
      );
    },
    [project, projectGraph.id, projectId, widgets]
  );
  const context = useMemo(
    () => ({ projectGraph, invalidFieldIds, openSections, onSectionOpenChange }),
    [projectGraph, invalidFieldIds, openSections, onSectionOpenChange]
  );
  const rootAncestors = useMemo(() => new Set([projectGraph.form.rootElementId]), [projectGraph.form.rootElementId]);

  if (rootChildren.length === 0) {
    return (
      // Match panel empty-state text color with comfortable padding when no fields are present.
      <Stack gap="2" p="3">
        <Text color="fg.muted" fontSize="xs">
          {t('widgets.workflow.formView.empty')}
        </Text>
        <Button size="sm" variant="outline" w="fit-content" onClick={onOpenWorkflowEditorClick}>
          {t('widgets.workflow.formView.openEditor')}
        </Button>
      </Stack>
    );
  }

  return (
    <Stack data-workflow-form-view="" direction={layout} gap="2.5" minW="0" px={ROOT_INSET} py="3">
      <ViewChildren ancestors={rootAncestors} context={context} elements={rootChildren} isRootGroup layout={layout} />
    </Stack>
  );
};

const ViewChildren = ({
  ancestors,
  context,
  elements,
  hasNextDivider = false,
  hasNextSection = false,
  isRootGroup = false,
  layout,
  prevSectionClosed = false,
  prevSectionOpen = false,
}: {
  ancestors: ReadonlySet<string>;
  context: FormViewContext;
  elements: readonly WorkflowFormElement[];
  hasNextDivider?: boolean;
  hasNextSection?: boolean;
  isRootGroup?: boolean;
  layout: FormLayout;
  prevSectionClosed?: boolean;
  prevSectionOpen?: boolean;
}) =>
  elements.map((element, index) => {
    if (ancestors.has(element.id)) {
      return null;
    }

    const previousSection =
      layout === 'column' ? getEdgeSection(elements[index - 1], 'end', context.projectGraph.form) : null;
    const currentSection = layout === 'column' ? getEdgeSection(element, 'start', context.projectGraph.form) : null;
    const nextSection =
      layout === 'column' ? getEdgeSection(elements[index + 1], 'start', context.projectGraph.form) : null;
    const isAdjacentSection = previousSection !== null && currentSection !== null;
    const isPreviousSectionOpen =
      previousSection !== null
        ? isFormSectionOpen(context.openSections, previousSection.id)
        : index === 0 && prevSectionOpen;
    const isAfterClosedSection =
      previousSection !== null
        ? !isFormSectionOpen(context.openSections, previousSection.id)
        : index === 0 && prevSectionClosed;
    const continuesToSection = nextSection !== null || (index === elements.length - 1 && hasNextSection);
    const isFollowedByDivider =
      layout === 'column' &&
      (startsWithDivider(elements[index + 1], context.projectGraph.form) ||
        (index === elements.length - 1 && hasNextDivider));

    return (
      <ViewElement
        key={element.id}
        ancestors={ancestors}
        context={context}
        continuesToSection={continuesToSection}
        element={element}
        isAdjacentSection={isAdjacentSection}
        isAfterClosedSection={isAfterClosedSection}
        isFollowedByDivider={isFollowedByDivider}
        isPreviousSectionOpen={isPreviousSectionOpen}
        isRoot={isRootGroup}
        layout={layout}
      />
    );
  });

const getEdgeSection = (
  element: WorkflowFormElement | undefined,
  edge: 'start' | 'end',
  form: WorkflowForm,
  visited: Set<string> = new Set()
): CollapsibleFormElement | null => {
  if (!element || visited.has(element.id)) {
    return null;
  }
  if (element.type === 'collapsible') {
    return element;
  }
  if (element.type !== 'container') {
    return null;
  }
  visited.add(element.id);
  // Layout-only wrappers do not break visual adjacency; multi-item rows have no single vertical edge.
  const children = getFormChildren(form, element.id);
  if (element.data.layout === 'row' && children.length !== 1) {
    return null;
  }
  return getEdgeSection(edge === 'start' ? children[0] : children.at(-1), edge, form, visited);
};

const startsWithDivider = (
  element: WorkflowFormElement | undefined,
  form: WorkflowForm,
  visited: Set<string> = new Set()
): boolean => {
  if (!element || visited.has(element.id)) {
    return false;
  }
  if (element.type === 'divider') {
    return true;
  }
  if (element.type !== 'container') {
    return false;
  }
  visited.add(element.id);
  const children = getFormChildren(form, element.id);
  if (element.data.layout === 'row' && children.length !== 1) {
    return false;
  }
  return startsWithDivider(children[0], form, visited);
};

const ViewElement = ({
  ancestors,
  context,
  continuesToSection,
  element,
  isAdjacentSection,
  isAfterClosedSection,
  isFollowedByDivider,
  isPreviousSectionOpen,
  isRoot,
  layout,
}: {
  ancestors: ReadonlySet<string>;
  context: FormViewContext;
  continuesToSection: boolean;
  element: WorkflowFormElement;
  isAdjacentSection: boolean;
  isAfterClosedSection: boolean;
  isFollowedByDivider: boolean;
  isPreviousSectionOpen: boolean;
  isRoot: boolean;
  layout: FormLayout;
}) => {
  switch (element.type) {
    case 'collapsible':
      return (
        <FormSection
          ancestors={ancestors}
          context={context}
          continuesToSection={continuesToSection}
          element={element}
          isAdjacentSection={isAdjacentSection}
          isFollowedByDivider={isFollowedByDivider}
          isPreviousSectionOpen={isPreviousSectionOpen}
          layout={layout}
        />
      );
    case 'container': {
      const children = getFormChildren(context.projectGraph.form, element.id);
      const nextAncestors = new Set(ancestors);
      nextAncestors.add(element.id);
      // A row with one item has the same geometry as a column; inherit `layout` so a wrapped section keeps full width
      // and column hairlines instead of losing borders as a row item.
      const childLayout = element.data.layout === 'row' && children.length === 1 ? layout : element.data.layout;
      const forwardsColumnEdges = layout === 'column' && childLayout === 'column';

      return (
        <Stack
          direction={childLayout}
          gap="2.5"
          minW="0"
          mt={layout === 'column' && isAdjacentSection ? '-2.5' : undefined}
        >
          <ViewChildren
            ancestors={nextAncestors}
            context={context}
            elements={children}
            hasNextDivider={forwardsColumnEdges && isFollowedByDivider}
            hasNextSection={forwardsColumnEdges && continuesToSection}
            layout={childLayout}
            prevSectionClosed={forwardsColumnEdges && isAfterClosedSection}
            prevSectionOpen={forwardsColumnEdges && isPreviousSectionOpen}
          />
        </Stack>
      );
    }
    case 'node-field':
      return <NodeFieldControl element={element} projectGraph={context.projectGraph} />;
    case 'heading':
      return (
        <Text
          css={isRoot && layout === 'column' ? ROOT_HEADING_STYLES : undefined}
          data-after-closed-section={isRoot && isAfterClosedSection ? '' : undefined}
          fontSize="xs"
          fontWeight="semibold"
          letterSpacing="wider"
          textTransform="uppercase"
        >
          {element.data.content}
        </Text>
      );
    case 'text':
      return (
        <LinkifiedText color="fg.muted" fontSize="xs" whiteSpace="pre-wrap">
          {element.data.content}
        </LinkifiedText>
      );
    case 'divider':
      return <Separator data-form-divider mx={isRoot && layout === 'column' ? `-${ROOT_INSET}` : undefined} />;
  }
};

const FormSection = ({
  ancestors,
  context,
  continuesToSection,
  element,
  isAdjacentSection,
  isFollowedByDivider,
  isPreviousSectionOpen,
  layout,
}: {
  ancestors: ReadonlySet<string>;
  context: FormViewContext;
  continuesToSection: boolean;
  element: CollapsibleFormElement;
  isAdjacentSection: boolean;
  isFollowedByDivider: boolean;
  isPreviousSectionOpen: boolean;
  layout: FormLayout;
}) => {
  const { t } = useTranslation();
  const children = getFormChildren(context.projectGraph.form, element.id);
  const nextAncestors = useMemo(() => {
    const set = new Set(ancestors);
    set.add(element.id);
    return set;
  }, [ancestors, element.id]);
  const open = isFormSectionOpen(context.openSections, element.id);
  const hasInvalidField = sectionHasInvalidField(children, context.projectGraph, context.invalidFieldIds);
  const onOpenChange = useCallback(
    ({ open: nextOpen }: { open: boolean }) => context.onSectionOpenChange(element.id, nextOpen),
    [context, element.id]
  );
  // Section headers behave like tree rows: Up/Down/Home/End move between visible headers, Right opens, Left folds.
  const onTriggerKeyDown = useCallback(
    (event: KeyboardEvent<HTMLButtonElement>) => {
      if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) {
        return;
      }

      if (event.key === 'ArrowRight' || event.key === 'ArrowLeft') {
        const shouldOpen = event.key === 'ArrowRight';
        if (open !== shouldOpen) {
          context.onSectionOpenChange(element.id, shouldOpen);
        }
        event.preventDefault();
        return;
      }

      if (!['ArrowDown', 'ArrowUp', 'End', 'Home'].includes(event.key)) {
        return;
      }

      const root = event.currentTarget.closest('[data-workflow-form-view]');
      if (!root) {
        return;
      }

      const triggers = [...root.querySelectorAll<HTMLButtonElement>('[data-workflow-section-trigger]')].filter(
        (trigger) => trigger.closest('[data-part="content"]:is([hidden], [data-state="closed"])') === null
      );
      const index = triggers.indexOf(event.currentTarget);
      if (index === -1) {
        return;
      }

      const target =
        event.key === 'ArrowDown'
          ? triggers[index + 1]
          : event.key === 'ArrowUp'
            ? triggers[index - 1]
            : event.key === 'Home'
              ? triggers[0]
              : triggers.at(-1);

      target?.focus();
      event.preventDefault();
    },
    [context, element.id, open]
  );

  return (
    <Collapsible.Root
      borderBottomWidth={layout === 'column' && !continuesToSection && !isFollowedByDivider ? '1px' : undefined}
      borderTopWidth={layout === 'column' ? '1px' : undefined}
      className="workflow-form-section"
      css={layout === 'column' ? SECTION_STYLES : undefined}
      data-prev-open={isPreviousSectionOpen ? '' : undefined}
      flex={layout === 'row' ? '1' : undefined}
      minW="0"
      mt={layout === 'column' && isAdjacentSection ? '-2.5' : undefined}
      open={open}
      transition="border-color var(--wb-motion-duration-medium)"
      onOpenChange={onOpenChange}
    >
      <Collapsible.Trigger
        alignItems="center"
        bg="bg.subtle"
        color="fg.muted"
        css={TRIGGER_STYLES}
        data-workflow-section-trigger=""
        display="flex"
        gap={2}
        pb="1px"
        pt="1px"
        px="0.5"
        textAlign="start"
        w="full"
        onKeyDown={onTriggerKeyDown}
      >
        <Flex
          alignItems="center"
          as="span"
          data-issues={hasInvalidField ? '' : undefined}
          data-section-chip=""
          gap={2}
          h="9"
          minW="0"
          pe="2"
          ps="1.5"
          rounded="control"
          transition="background var(--wb-motion-duration-fast), color var(--wb-motion-duration-fast)"
          w="full"
        >
          <Text
            alignItems="center"
            as="span"
            display="inline-flex"
            flex="1"
            fontSize="md"
            fontWeight="medium"
            gap="1"
            minW="0"
          >
            <Collapsible.Indicator
              _open={OPEN_INDICATOR_STYLES}
              flexShrink={0}
              transition="transform var(--wb-motion-duration-slow)"
            >
              <ChevronRightIcon size="14" />
            </Collapsible.Indicator>
            <Text as="span" data-section-label="" truncate>
              {element.data.content.trim() || t('widgets.workflow.formView.unnamedSection')}
            </Text>
            {hasInvalidField ? <Icon as={CircleAlertIcon} aria-hidden boxSize="3" flexShrink={0} /> : null}
          </Text>
          {!open && hasInvalidField ? (
            <Text as="span" color="fg.error" flexShrink="0" fontSize="xs">
              {t('widgets.workflow.formView.needsAttention')}
            </Text>
          ) : null}
        </Flex>
      </Collapsible.Trigger>
      <Collapsible.Content isolation="isolate">
        <Box css={FIELDS_STYLES} px="0.5">
          <Stack bg={TRAY_BG} borderTopRadius={SEAM_RADIUS} direction="column" gap="2.5" minW="0" p="2" rounded="l2">
            <ViewChildren ancestors={nextAncestors} context={context} elements={children} layout="column" />
          </Stack>
        </Box>
      </Collapsible.Content>
    </Collapsible.Root>
  );
};
