import type { InvocationTemplate, InvocationTemplates } from '@features/workflow/contracts';
import type { FieldType, WorkflowEdge, WorkflowNode } from '@features/workflow/core/types';
import type { AddNodeConnectionFilter } from '@features/workflow/ui/workflowUiStore';

import { Box, chakra, HStack, Icon, Portal, ScrollArea, Spinner, Stack, Text } from '@chakra-ui/react';
import { ensureInvocationTemplatesLoaded, useInvocationTemplatesSelector } from '@features/workflow/react';
import { useWorkflowPreferencesSelector, useWorkflowUi } from '@features/workflow/ui/WorkflowUiContext';
import {
  getCompatibleInputTemplate,
  getCompatibleOutputTemplate,
  getFieldTypeColor,
  getFieldTypeLabel,
  LOOP_LINKAGE_FIELD,
  resolveConnectorSource,
} from '@features/workflow/utility';
import { isImeComposing } from '@platform/browser/imeComposition';
import { useExitPresence } from '@platform/react/useExitRetainedValue';
import { Button, CloseButton, IconButton, Tooltip } from '@platform/ui';
import { Dialog } from '@platform/ui/Dialog';
import { MiddleTruncate } from '@platform/ui/MiddleTruncate';
import { dropdownGroupLabel } from '@theme/recipes';
import { ChevronDownIcon, ChevronsDownUpIcon, ChevronsUpDownIcon, HammerIcon, SearchIcon } from 'lucide-react';
import {
  startTransition,
  useCallback,
  useDeferredValue,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type KeyboardEvent,
  type MouseEvent,
  type ReactNode,
} from 'react';
import { useVirtualizer } from 'react-hook-tanstack-virtual';
import { useTranslation } from 'react-i18next';

/**
 * Searching expands all node groups without capping results and ranks the closest names first; idle groups collapse and
 * UI-only nodes lead in Utility. With grouping off, results are one ranked list.
 */

const CATEGORY_ROW_HEIGHT_PX = 28;
const GROUP_LABEL_HEIGHT_PX = 26;
const NODE_ROW_HEIGHT_PX = 44;
/** A category row's 8px inset, 16px chevron and 10px gap. */
const NODE_INDENT_PX = 34;
const RESULT_LIST_ID = 'add-node-dialog-results';
const CONNECTION_TYPE_ID = 'add-node-dialog-connection-type';
const CORE_NODE_PACK = 'invokeai';
const PLACEHOLDER_PROPS = { color: 'fg.subtle' };
const VIRTUALIZER_INITIAL_RECT = { height: 384, width: 0 };

/** Names that title case would misspell. */
const CATEGORY_LABELS: Record<string, string> = {
  controlnet_preprocessors: 'ControlNet Preprocessors',
  llm: 'LLM',
};

/** Clicking a row or toggle leaves the caret in the search, so typing and arrows carry on. */
const keepSearchFocus = (event: MouseEvent) => event.preventDefault();

const toCategoryLabel = (value: string): string =>
  CATEGORY_LABELS[value] ??
  value
    .replace(/[_-]+/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase())
    .trim();

interface SearchQuery {
  terms: string[];
  /** The whole query, lowercased with single spaces. */
  text: string;
}

const parseSearchQuery = (searchTerm: string): SearchQuery => {
  const terms = searchTerm.trim().toLowerCase().split(/\s+/).filter(Boolean);

  return { terms, text: terms.join(' ') };
};

/**
 * Where a match lists, lower first: the exact name or type, a name prefix, every term in the name, then a match
 * anywhere else (type, tags, category). Null when a term matches nothing.
 */
const getSearchRank = (query: SearchQuery, name: string, otherText: string, type?: string): number | null => {
  if (query.terms.length === 0) {
    return 0;
  }

  const lowerName = name.toLowerCase();
  const haystack = `${lowerName} ${otherText.toLowerCase()}`;

  if (!query.terms.every((term) => haystack.includes(term))) {
    return null;
  }

  if (lowerName === query.text || type === query.text) {
    return 0;
  }

  if (lowerName.startsWith(query.text)) {
    return 1;
  }

  return query.terms.every((term) => lowerName.includes(term)) ? 2 : 3;
};

const getTemplateSearchRank = (template: InvocationTemplate, query: SearchQuery): number | null =>
  getSearchRank(
    query,
    template.title,
    `${template.type} ${template.tags.join(' ')} ${template.category}`,
    template.type
  );

const isCompatibleConnectionTemplate = (
  template: InvocationTemplate,
  connectionFilter: AddNodeConnectionFilter | null
): boolean => {
  if (!connectionFilter) {
    return true;
  }

  if (connectionFilter.kind === 'source') {
    if (connectionFilter.sourceHandle === LOOP_LINKAGE_FIELD) {
      return template.type === 'for_return' && template.inputs[LOOP_LINKAGE_FIELD] !== undefined;
    }

    return getCompatibleInputTemplate(template, connectionFilter.sourceType) !== null;
  }

  if (connectionFilter.targetHandle === LOOP_LINKAGE_FIELD) {
    return template.type === 'for' && template.outputs[LOOP_LINKAGE_FIELD] !== undefined;
  }

  return getCompatibleOutputTemplate(template, connectionFilter.targetType) !== null;
};

const isForIterationOutputConnection = (
  connectionFilter: AddNodeConnectionFilter | null,
  nodes: WorkflowNode[],
  edges: WorkflowEdge[],
  templates: InvocationTemplates
): boolean => {
  if (!connectionFilter || connectionFilter.kind !== 'source') {
    return false;
  }

  const sourceNode = nodes.find((node) => node.id === connectionFilter.sourceNodeId);
  const resolvedSource =
    sourceNode?.type === 'connector'
      ? resolveConnectorSource(sourceNode.id, nodes, edges, templates)
      : sourceNode?.type === 'invocation'
        ? { fieldName: connectionFilter.sourceHandle, nodeId: sourceNode.id }
        : null;

  if (!resolvedSource) {
    return false;
  }

  const resolvedSourceNode = nodes.find((node) => node.id === resolvedSource.nodeId);
  return (
    resolvedSourceNode?.type === 'invocation' &&
    resolvedSourceNode.data.type === 'for' &&
    templates[resolvedSourceNode.data.type]?.outputs[resolvedSource.fieldName]?.outputScope === 'iteration'
  );
};

/** The field type a pending connection needs; null when it starts at a connector whose type is still unresolved. */
const getConnectionFilterType = (connectionFilter: AddNodeConnectionFilter): FieldType | null =>
  (connectionFilter.kind === 'source' ? connectionFilter.sourceType : connectionFilter.targetType) ?? null;

interface NodeRow {
  description: string;
  isBeta: boolean;
  isUtility: boolean;
  key: string;
  nodePack: string;
  onAdd: () => void;
  /** From `getSearchRank`; 0 while not searching. */
  rank: number;
  title: string;
}

const FOR_RETURN_KEY = 'template:for_return';

const compareRows = (a: NodeRow, b: NodeRow, shouldPromoteForReturn: boolean): number => {
  if (shouldPromoteForReturn && (a.key === FOR_RETURN_KEY) !== (b.key === FOR_RETURN_KEY)) {
    return a.key === FOR_RETURN_KEY ? -1 : 1;
  }

  if (a.rank !== b.rank) {
    return a.rank - b.rank;
  }

  if (a.isUtility !== b.isUtility) {
    return a.isUtility ? -1 : 1;
  }

  return a.title.localeCompare(b.title, undefined, { sensitivity: 'base' });
};

interface CategoryGroup {
  isUtility: boolean;
  label: string;
  rows: NodeRow[];
}

type ResultRow =
  | { group: CategoryGroup; id: string; isExpanded: boolean; kind: 'category' }
  | { id: string; kind: 'node'; level: 1 | 2; row: NodeRow };

const toResultRows = (
  groups: CategoryGroup[],
  isSearching: boolean,
  groupByCategory: boolean,
  expandedCategories: ReadonlySet<string>
): ResultRow[] => {
  const rows: ResultRow[] = [];

  if (!groupByCategory) {
    return (groups[0]?.rows ?? []).map((row) => ({ id: row.key, kind: 'node', level: 1, row }));
  }

  for (const group of groups) {
    const isExpanded = isSearching || expandedCategories.has(group.label);
    rows.push({ group, id: `category:${group.label}`, isExpanded, kind: 'category' });

    if (isExpanded) {
      for (const row of group.rows) {
        rows.push({ id: row.key, kind: 'node', level: 2, row });
      }
    }
  }

  return rows;
};

/** While searching, category labels are passed over, so Enter adds the best match. */
const getNavigableIndexes = (resultRows: ResultRow[], isSearching: boolean): number[] =>
  resultRows.flatMap((row, index) => (isSearching && row.kind === 'category' ? [] : [index]));

const getEffectiveActiveIndex = (navigableIndexes: number[], activeIndex: number | null): number | null =>
  activeIndex !== null && navigableIndexes.includes(activeIndex) ? activeIndex : (navigableIndexes[0] ?? null);

const getResultRowId = (index: number): string => `${RESULT_LIST_ID}-${index}`;

const NodeResultRow = ({
  id,
  isActive,
  isIndented,
  level,
  onActive,
  row,
}: {
  id: string;
  isActive: boolean;
  /** Under a category row, the name lines up with the category's. */
  isIndented: boolean;
  level: 1 | 2;
  onActive: () => void;
  row: NodeRow;
}) => {
  const { t } = useTranslation();

  return (
    <HStack
      id={id}
      as="button"
      aria-level={level}
      aria-selected={isActive}
      bg={isActive ? 'bg.hover' : undefined}
      gap="3"
      pe="2"
      ps={isIndented ? `${NODE_INDENT_PX}px` : '2'}
      py="1.5"
      role="treeitem"
      rounded="sm"
      tabIndex={-1}
      textAlign="start"
      w="full"
      onClick={row.onAdd}
      onPointerMove={onActive}
    >
      <Stack flex="1" gap="0" minW="0">
        <HStack gap="1.5" minW="0">
          <MiddleTruncate fontSize="md" fontWeight="500" text={row.title} />
          {row.isBeta ? (
            <Tooltip content={t('widgets.workflow.addNodeDialog.betaNode')}>
              <Icon
                as={HammerIcon}
                aria-label={t('widgets.workflow.addNodeDialog.betaNode')}
                boxSize="3"
                color="fg.subtle"
                flexShrink={0}
                role="img"
              />
            </Tooltip>
          ) : null}
        </HStack>
        {row.description ? (
          <Text color="fg.subtle" fontSize="xs" lineClamp={2} lineHeight="shorter">
            {row.description}
          </Text>
        ) : null}
      </Stack>
      {row.nodePack === CORE_NODE_PACK ? null : (
        <Text color="fg.subtle" flexShrink={0} fontSize="xs" maxW="35%" truncate>
          {row.nodePack}
        </Text>
      )}
    </HStack>
  );
};

const CategoryHeaderRow = ({
  group,
  id,
  isActive,
  isExpanded,
  onActive,
  onToggle,
}: {
  group: CategoryGroup;
  id: string;
  isActive: boolean;
  isExpanded: boolean;
  onActive: () => void;
  onToggle: (label: string) => void;
}) => {
  const toggle = useCallback(() => onToggle(group.label), [group.label, onToggle]);

  return (
    <HStack
      id={id}
      as="button"
      aria-expanded={isExpanded}
      aria-level={1}
      aria-selected={isActive}
      bg={isActive ? 'bg.hover' : undefined}
      gap="2.5"
      h={`${CATEGORY_ROW_HEIGHT_PX}px`}
      px="2"
      role="treeitem"
      rounded="sm"
      tabIndex={-1}
      textAlign="start"
      w="full"
      onClick={toggle}
      onPointerMove={onActive}
    >
      <Icon
        as={ChevronDownIcon}
        boxSize="4"
        color="fg.subtle"
        flexShrink={0}
        p="0.5"
        transform={isExpanded ? 'rotate(0deg)' : 'rotate(-90deg)'}
        transition="transform var(--wb-motion-duration-fast) ease-out"
      />
      <Text flex="1" fontSize="md" fontWeight="600" truncate>
        {group.label}
      </Text>
      <Text color="fg.subtle" fontSize="sm" fontVariantNumeric="tabular-nums">
        {group.rows.length}
      </Text>
    </HStack>
  );
};

/** While searching, every group is open and its header is a plain label the arrow keys pass over. */
const SearchGroupLabel = ({ id, label }: { id: string; label: string }) => (
  <Text
    css={dropdownGroupLabel}
    id={id}
    aria-expanded
    aria-level={1}
    aria-selected={false}
    pb="1"
    pt="2"
    px="2"
    role="treeitem"
    truncate
  >
    {label}
  </Text>
);

export const AddNodeDialog = ({
  connectionFilter,
  isOpen,
  onAddCurrentImage,
  onAddConnector,
  onAddNode,
  onAddNote,
  onOpenChange,
}: {
  connectionFilter: AddNodeConnectionFilter | null;
  isOpen: boolean;
  onAddCurrentImage: () => void;
  onAddConnector: () => void;
  onAddNode: (template: InvocationTemplate) => void;
  onAddNote: () => void;
  onOpenChange: (isOpen: boolean) => void;
}) => {
  // The content stays mounted through the exit animation; a fresh mount per open resets search and expansion.
  const content = useExitPresence(isOpen);
  // The store clears the connection on close; keep filtering by it while the dialog animates out.
  const [shownConnectionFilter, setShownConnectionFilter] = useState(connectionFilter);

  if (isOpen && shownConnectionFilter !== connectionFilter) {
    setShownConnectionFilter(connectionFilter);
  }

  const onDialogOpenChange = useCallback(
    (event: { open: boolean }) => {
      if (!event.open) {
        onOpenChange(false);
      }
    },
    [onOpenChange]
  );

  return (
    <Dialog.Root
      lazyMount
      open={isOpen}
      scrollBehavior="inside"
      size="md"
      unmountOnExit
      onExitComplete={content.release}
      onOpenChange={onDialogOpenChange}
    >
      {content.isMounted ? (
        <AddNodeDialogContent
          key={content.generation}
          connectionFilter={shownConnectionFilter}
          onAddCurrentImage={onAddCurrentImage}
          onAddConnector={onAddConnector}
          onAddNode={onAddNode}
          onAddNote={onAddNote}
          onOpenChange={onOpenChange}
        />
      ) : null}
    </Dialog.Root>
  );
};

const AddNodeDialogContent = ({
  connectionFilter,
  onAddCurrentImage,
  onAddConnector,
  onAddNode,
  onAddNote,
  onOpenChange,
}: {
  connectionFilter: AddNodeConnectionFilter | null;
  onAddCurrentImage: () => void;
  onAddConnector: () => void;
  onAddNode: (template: InvocationTemplate) => void;
  onAddNote: () => void;
  onOpenChange: (isOpen: boolean) => void;
}) => {
  const { t } = useTranslation();
  const { getProjectGraph } = useWorkflowUi();
  const error = useInvocationTemplatesSelector((snapshot) => snapshot.error);
  const status = useInvocationTemplatesSelector((snapshot) => snapshot.status);
  const templates = useInvocationTemplatesSelector((snapshot) => snapshot.templates);
  const [searchTerm, setSearchTerm] = useState('');
  const [expandedCategories, setExpandedCategories] = useState<Set<string>>(() => new Set());
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const [scrollElement, setScrollElement] = useState<HTMLDivElement | null>(null);
  const [isRetryRequested, setIsRetryRequested] = useState(false);
  const searchRef = useRef<HTMLInputElement>(null);
  const retryButtonRef = useRef<HTMLButtonElement | null>(null);
  const groupByCategory = useWorkflowPreferencesSelector((preferences) => preferences.workflowGroupNodesByCategory);
  // Results follow typing at transition priority, so a keystroke paints before every template is ranked again.
  const deferredSearchTerm = useDeferredValue(searchTerm);
  const isSearching = deferredSearchTerm.trim().length > 0;

  // Each open mounts fresh content, so the search needs no reset here; clearing it would reflow the closing list.
  const close = useCallback(() => onOpenChange(false), [onOpenChange]);

  const buildGroups = useCallback(
    (term: string): CategoryGroup[] => {
      const query = parseSearchQuery(term);
      const projectGraph = getProjectGraph();
      const shouldPromoteForReturn = isForIterationOutputConnection(
        connectionFilter,
        projectGraph.nodes,
        projectGraph.edges,
        templates
      );
      const utilityRows: NodeRow[] = [
        {
          description: t('widgets.workflow.addNodeDialog.connectorDescription'),
          isBeta: false,
          key: 'utility:connector',
          nodePack: CORE_NODE_PACK,
          onAdd: () => {
            onAddConnector();
            close();
          },
          title: t('widgets.workflow.addNodeDialog.connectorTitle'),
        },
        ...(connectionFilter
          ? []
          : [
              {
                description: t('widgets.workflow.addNodeDialog.notesDescription'),
                isBeta: false,
                key: 'utility:notes',
                nodePack: CORE_NODE_PACK,
                onAdd: () => {
                  onAddNote();
                  close();
                },
                title: t('widgets.workflow.addNodeDialog.notesTitle'),
              },
              {
                description: t('widgets.workflow.addNodeDialog.currentImageDescription'),
                isBeta: false,
                key: 'utility:current_image',
                nodePack: CORE_NODE_PACK,
                onAdd: () => {
                  onAddCurrentImage();
                  close();
                },
                title: t('widgets.workflow.addNodeDialog.currentImageTitle'),
              },
            ]),
      ].flatMap((row) => {
        const rank = getSearchRank(query, row.title, '');

        return rank === null ? [] : [{ ...row, isUtility: true, rank }];
      });

      const byCategory = new Map<string, NodeRow[]>();

      for (const template of Object.values(templates)) {
        if (template.classification === 'internal' || !isCompatibleConnectionTemplate(template, connectionFilter)) {
          continue;
        }

        const rank = getTemplateSearchRank(template, query);

        if (rank === null) {
          continue;
        }

        const label = toCategoryLabel(template.category || 'other');
        const row: NodeRow = {
          description: template.description,
          isBeta: template.classification === 'beta',
          isUtility: false,
          key: `template:${template.type}`,
          nodePack: template.nodePack,
          onAdd: () => {
            onAddNode(template);
            close();
          },
          rank,
          title: template.title,
        };

        const categoryRows = byCategory.get(label);

        if (categoryRows) {
          categoryRows.push(row);
        } else {
          byCategory.set(label, [row]);
        }
      }

      const groupsByLabel = [...byCategory.entries()].map(([label, rows]) => ({
        isUtility: false,
        label,
        rows: rows.sort((a, b) => compareRows(a, b, shouldPromoteForReturn)),
      }));
      const allGroups =
        utilityRows.length > 0
          ? [
              { isUtility: true, label: t('widgets.workflow.addNodeDialog.utilityCategory'), rows: utilityRows },
              ...groupsByLabel,
            ]
          : groupsByLabel;

      if (!groupByCategory) {
        const rows = allGroups.flatMap((group) => group.rows).sort((a, b) => compareRows(a, b, shouldPromoteForReturn));

        return rows.length > 0 ? [{ isUtility: false, label: '', rows }] : [];
      }

      // Rows are sorted, so each group lists by its best row; Utility leads among equals.
      return allGroups.sort((a, b) => {
        const bestA = a.rows[0]!;
        const bestB = b.rows[0]!;

        if (shouldPromoteForReturn && (bestA.key === FOR_RETURN_KEY) !== (bestB.key === FOR_RETURN_KEY)) {
          return bestA.key === FOR_RETURN_KEY ? -1 : 1;
        }

        if (bestA.rank !== bestB.rank) {
          return bestA.rank - bestB.rank;
        }

        if (a.isUtility !== b.isUtility) {
          return a.isUtility ? -1 : 1;
        }

        return a.label.localeCompare(b.label);
      });
    },
    [
      close,
      connectionFilter,
      getProjectGraph,
      groupByCategory,
      onAddConnector,
      onAddCurrentImage,
      onAddNode,
      onAddNote,
      t,
      templates,
    ]
  );
  const groups = useMemo(() => buildGroups(deferredSearchTerm), [buildGroups, deferredSearchTerm]);

  const totalCount = groups.reduce((sum, group) => sum + group.rows.length, 0);
  const isAllExpanded = groups.length > 0 && groups.every((group) => expandedCategories.has(group.label));

  const resultRows = useMemo(
    () => toResultRows(groups, isSearching, groupByCategory, expandedCategories),
    [expandedCategories, groupByCategory, groups, isSearching]
  );
  const navigableIndexes = useMemo(() => getNavigableIndexes(resultRows, isSearching), [isSearching, resultRows]);
  const effectiveActiveIndex = getEffectiveActiveIndex(navigableIndexes, activeIndex);
  const estimateVirtualRowSize = useCallback(
    (index: number) =>
      resultRows[index]?.kind !== 'category'
        ? NODE_ROW_HEIGHT_PX
        : isSearching
          ? GROUP_LABEL_HEIGHT_PX
          : CATEGORY_ROW_HEIGHT_PX,
    [isSearching, resultRows]
  );
  const getVirtualItemKey = useCallback((index: number) => resultRows[index]?.id ?? index, [resultRows]);
  const getVirtualScrollElement = useCallback(() => scrollElement, [scrollElement]);

  const virtualizer = useVirtualizer({
    count: resultRows.length,
    estimateSize: estimateVirtualRowSize,
    getItemKey: getVirtualItemKey,
    getScrollElement: getVirtualScrollElement,
    initialRect: VIRTUALIZER_INITIAL_RECT,
    overscan: 8,
  });
  const toggleCategory = useCallback((label: string) => {
    setExpandedCategories((prev) => {
      const next = new Set(prev);

      if (next.has(label)) {
        next.delete(label);
      } else {
        next.add(label);
      }

      return next;
    });
  }, []);

  const toggleAllCategories = useCallback(() => {
    setActiveIndex(null);
    startTransition(() => {
      setExpandedCategories((prev) => {
        const shouldCollapse = groups.length > 0 && groups.every((group) => prev.has(group.label));

        return shouldCollapse ? new Set() : new Set(groups.map((group) => group.label));
      });
    });
  }, [groups]);

  const activateResultRow = useCallback(
    (row: ResultRow | undefined) => {
      if (!row) {
        return;
      }

      if (row.kind === 'category') {
        toggleCategory(row.group.label);
        return;
      }

      row.row.onAdd();
    },
    [toggleCategory]
  );

  const onSearchKeyDown = useCallback(
    (event: KeyboardEvent<HTMLInputElement>) => {
      const direction = event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0;

      if (isImeComposing(event.nativeEvent) || (direction === 0 && event.key !== 'Enter')) {
        return;
      }

      event.preventDefault();

      let rows = resultRows;
      let indexes = navigableIndexes;

      // Results not yet caught up with the typed text: the keys act on that text's rows, not on stale ones.
      if (searchTerm !== deferredSearchTerm) {
        const isTermSearching = searchTerm.trim().length > 0;
        rows = toResultRows(buildGroups(searchTerm), isTermSearching, groupByCategory, expandedCategories);
        indexes = getNavigableIndexes(rows, isTermSearching);
      }

      const index = getEffectiveActiveIndex(indexes, activeIndex);

      if (index === null) {
        return;
      }

      if (direction === 0) {
        activateResultRow(rows[index]);
        return;
      }

      const nextIndex = indexes.at((indexes.indexOf(index) + direction) % indexes.length) ?? index;

      setActiveIndex(nextIndex);
      // The first result brings its group label into view with it.
      virtualizer.scrollToIndex(nextIndex === indexes[0] ? 0 : nextIndex, { align: 'auto' });
    },
    [
      activateResultRow,
      activeIndex,
      buildGroups,
      deferredSearchTerm,
      expandedCategories,
      groupByCategory,
      navigableIndexes,
      resultRows,
      searchTerm,
      virtualizer,
    ]
  );
  const search = useCallback(
    (value: string) => {
      setSearchTerm(value);
      setActiveIndex(null);
      scrollElement?.scrollTo({ top: 0 });
    },
    [scrollElement]
  );
  const onSearchChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => search(event.currentTarget.value),
    [search]
  );
  const clearSearch = useCallback(() => search(''), [search]);

  // The failure stays on screen, with its Retry busy, until the retried load settles; a later reload started elsewhere
  // shows as plain loading.
  if (isRetryRequested && status !== 'loading') {
    setIsRetryRequested(false);
  }

  const isRetrying = isRetryRequested && status === 'loading';
  const onRetryClick = useCallback(() => {
    if (isRetrying) {
      return;
    }

    setIsRetryRequested(true);
    ensureInvocationTemplatesLoaded();
  }, [isRetrying]);
  // A successful retry unmounts the focused Retry; the search, where adding a node starts, takes focus instead.
  const attachRetryButton = useCallback((node: HTMLButtonElement | null) => {
    const previous = retryButtonRef.current;

    retryButtonRef.current = node;

    if (node || !previous?.contains(document.activeElement)) {
      return;
    }

    queueMicrotask(() => {
      if (document.activeElement === null || document.activeElement === document.body) {
        searchRef.current?.focus();
      }
    });
  }, []);

  const connectionType = connectionFilter ? getConnectionFilterType(connectionFilter) : null;
  const connectionTypeLabel = connectionType ? getFieldTypeLabel(connectionType) : null;
  // Status messages sit beside the result tree rather than inside it: a tree may only own tree items.
  let statusMessage: ReactNode = null;
  let body: ReactNode = null;

  if (status === 'error' || isRetrying) {
    statusMessage = (
      <Stack alignItems="start" aria-busy={isRetrying || undefined} gap="2" px="2" py="4" role="alert">
        <Text color="fg.error" fontSize="md">
          {t('widgets.workflow.addNodeDialog.loadFailed')}
        </Text>
        {error ? (
          <Text color="fg.subtle" fontSize="xs">
            {error}
          </Text>
        ) : null}
        {/* aria-disabled rather than disabled while busy, so the Retry keeps focus. */}
        <Button
          ref={attachRetryButton}
          aria-busy={isRetrying || undefined}
          aria-disabled={isRetrying || undefined}
          size="sm"
          variant="outline"
          onClick={onRetryClick}
        >
          {isRetrying ? <Spinner boxSize="3" /> : null}
          {t('common.retry')}
        </Button>
      </Stack>
    );
  } else if (status !== 'loaded') {
    statusMessage = (
      <Text color="fg.subtle" fontSize="md" px="2" py="10" textAlign="center">
        {t('widgets.workflow.addNodeDialog.loading')}
      </Text>
    );
  } else if (totalCount === 0) {
    statusMessage = (
      <Text color="fg.subtle" fontSize="md" px="10" py="10" textAlign="center" textWrap="balance">
        {!connectionFilter
          ? t('widgets.workflow.addNodeDialog.noMatches')
          : connectionTypeLabel === null
            ? t('widgets.workflow.addNodeDialog.noCompatibleMatchesAnyType')
            : t('widgets.workflow.addNodeDialog.noCompatibleMatches', { type: connectionTypeLabel })}
      </Text>
    );
  } else {
    body = (
      <Box h={`${virtualizer.totalSize}px`} position="relative" w="full">
        {virtualizer.virtualItems.map((virtualRow) => (
          <VirtualResultRow
            key={virtualRow.key}
            activeIndex={effectiveActiveIndex}
            isSearching={isSearching}
            measureElement={virtualizer.measureElement}
            resultRows={resultRows}
            virtualIndex={virtualRow.index}
            virtualStart={virtualRow.start}
            onActiveIndexChange={setActiveIndex}
            onToggleCategory={toggleCategory}
          />
        ))}
      </Box>
    );
  }

  return (
    <Portal>
      <Dialog.Backdrop bg="blackAlpha.300" />
      <Dialog.Positioner alignItems="flex-start" pt="15vh">
        <Dialog.Content h="min(512px, calc(85dvh - 2rem))" maxW="none" my="0" w="min(640px, calc(100vw - 32px))">
          <Dialog.Title srOnly>{t('widgets.workflow.addNode')}</Dialog.Title>
          <Dialog.Body display="flex" minH="0" p="0">
            <Stack gap="0" flex="1" minH="0" minW="0">
              <HStack borderBottomWidth="1px" borderColor="border.subtle" flexShrink={0} gap="2.5" h="12" px="3">
                <Icon as={SearchIcon} boxSize="4" color="fg.muted" flexShrink={0} />
                {connectionType ? (
                  <HStack
                    bg="bg.emphasized"
                    flexShrink={0}
                    fontSize="md"
                    fontWeight="500"
                    gap="1.5"
                    id={CONNECTION_TYPE_ID}
                    maxW="45%"
                    px="2"
                    py="0.5"
                    rounded="sm"
                  >
                    <Box bg={getFieldTypeColor(connectionType)} boxSize="2" flexShrink={0} rounded="full" />
                    <Text truncate>{connectionTypeLabel}</Text>
                  </HStack>
                ) : null}
                <chakra.input
                  ref={searchRef}
                  autoFocus
                  aria-activedescendant={
                    effectiveActiveIndex === null ? undefined : getResultRowId(effectiveActiveIndex)
                  }
                  aria-controls={RESULT_LIST_ID}
                  aria-describedby={connectionType ? CONNECTION_TYPE_ID : undefined}
                  aria-expanded="true"
                  aria-label={t('widgets.workflow.addNodeDialog.search')}
                  autoComplete="off"
                  bg="transparent"
                  color="fg"
                  flex="1"
                  fontSize="lg"
                  minW="0"
                  outline="none"
                  placeholder={
                    connectionFilter
                      ? t('widgets.workflow.addNodeDialog.searchCompatiblePlaceholder')
                      : t('widgets.workflow.addNodeDialog.searchPlaceholder')
                  }
                  role="combobox"
                  value={searchTerm}
                  _placeholder={PLACEHOLDER_PROPS}
                  onChange={onSearchChange}
                  onKeyDown={onSearchKeyDown}
                />
                {/* Outdented to sit as far from the side as from the top and bottom. */}
                {searchTerm ? (
                  <CloseButton
                    aria-label={t('common.clearSearch')}
                    me="-0.5"
                    onClick={clearSearch}
                    onMouseDown={keepSearchFocus}
                  />
                ) : groupByCategory && groups.length > 0 ? (
                  <Tooltip
                    content={
                      isAllExpanded
                        ? t('widgets.workflow.addNodeDialog.collapseAll')
                        : t('widgets.workflow.addNodeDialog.expandAll')
                    }
                  >
                    <IconButton
                      aria-label={
                        isAllExpanded
                          ? t('widgets.workflow.addNodeDialog.collapseAllCategories')
                          : t('widgets.workflow.addNodeDialog.expandAllCategories')
                      }
                      me="-0.5"
                      variant="ghost"
                      onClick={toggleAllCategories}
                      onMouseDown={keepSearchFocus}
                    >
                      <Icon as={isAllExpanded ? ChevronsDownUpIcon : ChevronsUpDownIcon} boxSize="3.5" />
                    </IconButton>
                  </Tooltip>
                ) : null}
              </HStack>
              <ScrollArea.Root flex="1" minH="0" variant="hover" w="full">
                <ScrollArea.Viewport ref={setScrollElement} h="full" w="full">
                  <ScrollArea.Content p="1" w="full">
                    {statusMessage}
                    <Box
                      id={RESULT_LIST_ID}
                      aria-label={t('widgets.workflow.addNodeDialog.results')}
                      role="tree"
                      w="full"
                      onMouseDown={keepSearchFocus}
                    >
                      {body}
                    </Box>
                  </ScrollArea.Content>
                </ScrollArea.Viewport>
                <ScrollArea.Scrollbar>
                  <ScrollArea.Thumb />
                </ScrollArea.Scrollbar>
              </ScrollArea.Root>
            </Stack>
          </Dialog.Body>
        </Dialog.Content>
      </Dialog.Positioner>
    </Portal>
  );
};

const VirtualResultRow = ({
  activeIndex,
  isSearching,
  measureElement,
  resultRows,
  virtualIndex,
  virtualStart,
  onActiveIndexChange,
  onToggleCategory,
}: {
  activeIndex: number | null;
  isSearching: boolean;
  measureElement: (node: Element | null) => void;
  resultRows: ResultRow[];
  virtualIndex: number;
  virtualStart: number;
  onActiveIndexChange: (index: number) => void;
  onToggleCategory: (label: string) => void;
}) => {
  const row = resultRows[virtualIndex];
  const onActive = useCallback(() => onActiveIndexChange(virtualIndex), [onActiveIndexChange, virtualIndex]);
  const rowStyle = useMemo(() => ({ transform: `translateY(${virtualStart}px)` }), [virtualStart]);

  if (!row) {
    return null;
  }

  const isActive = virtualIndex === activeIndex;
  const id = getResultRowId(virtualIndex);

  return (
    <Box
      ref={measureElement}
      data-index={virtualIndex}
      left="0"
      position="absolute"
      // Inline, so scrolling the results generates no class per row offset.
      style={rowStyle}
      top="0"
      w="full"
    >
      {row.kind === 'category' && isSearching ? (
        <SearchGroupLabel id={id} label={row.group.label} />
      ) : row.kind === 'category' ? (
        <CategoryHeaderRow
          id={id}
          group={row.group}
          isActive={isActive}
          isExpanded={row.isExpanded}
          onActive={onActive}
          onToggle={onToggleCategory}
        />
      ) : (
        <NodeResultRow
          id={id}
          isActive={isActive}
          isIndented={row.level === 2 && !isSearching}
          level={row.level}
          onActive={onActive}
          row={row.row}
        />
      )}
    </Box>
  );
};
