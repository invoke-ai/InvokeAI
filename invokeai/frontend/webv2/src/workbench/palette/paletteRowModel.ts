import type { DateTokenKey } from '@platform/search/dateTokens';
import type { TFunction } from 'i18next';

import { completeTrailingDateToken, matchTrailingDateToken } from '@platform/search/dateTokens';

import type {
  PaletteArgumentCommand,
  PaletteArgumentMatch,
  PaletteEntry,
  PaletteRow,
  PaletteSearchProvider,
  PaletteStage,
  ProviderResultSection,
} from './entries';
import type { PaletteQueryModel } from './paletteQueryModel';

import { getPaletteContributionKey } from './contributionKey';
import {
  buildActionEntries,
  buildProviderSectionRows,
  buildScopeRows,
  buildStageEntries,
  matchArgumentCommand,
  PROVIDER_MIN_QUERY_LENGTH,
  SEARCH_SCOPE_GROUP,
  searchPaletteRows,
} from './entries';

const STAGE_EMPTY_ENTRY_ID = 'stage-empty';

type StageRowGroup = Pick<PaletteEntry, 'group' | 'groupLabel'> & { labelId: string };

/** A stage without options says why in a disabled row, or retries a failed load, whatever the query. */
const buildStageEmptyRows = (stage: PaletteStage, group: StageRowGroup): PaletteRow[] => {
  const label: PaletteRow = { id: group.labelId, kind: 'label', label: group.groupLabel ?? group.group };
  const message = stage.emptyMessage ?? '';

  if (stage.retryEmpty) {
    return [label, { id: STAGE_EMPTY_ENTRY_ID, kind: 'retry', label: message, retry: stage.retryEmpty }];
  }

  const entry: PaletteEntry = {
    group: group.group,
    groupLabel: group.groupLabel,
    disabled: true,
    id: STAGE_EMPTY_ENTRY_ID,
    isPersistentRecent: false,
    run: () => undefined,
    title: message,
  };

  return [label, { entry, id: entry.id, kind: 'entry' }];
};

/**
 * Stage row construction; `t` is optional for the synchronous preview path. `group` lists the options under another
 * header than the stage title.
 */
export const buildStageRows = (
  stage: PaletteStage,
  onStageApplied: () => void,
  query: string,
  t?: TFunction,
  group: StageRowGroup = { group: stage.title, labelId: `label:${stage.title}` }
): PaletteRow[] => {
  if (stage.options.length === 0 && stage.emptyMessage) {
    return buildStageEmptyRows(stage, group);
  }

  const entries = buildStageEntries(stage, onStageApplied, t).map((entry) => ({
    ...entry,
    group: group.group,
    groupLabel: group.groupLabel,
  }));

  return searchPaletteRows(entries, query, [], { showAllOnEmpty: true });
};

/**
 * A typed argument command's rows: the one row its value resolves to, or its picker's options filtered by it. They
 * carry their own label id, so the `>` search results listed after them can show the same group.
 */
export const buildArgumentCommandRows = (
  { argument, command }: PaletteArgumentMatch,
  onStageApplied: () => void,
  t: TFunction
): PaletteRow[] => {
  const group: StageRowGroup = {
    group: command.group,
    groupLabel: command.groupLabel,
    labelId: `label:command:${command.id}`,
  };

  if (command.stage) {
    const rows = buildStageRows(command.stage, onStageApplied, argument, t, group);

    // Stage search labels its rows by group; the command's label id keeps them apart from the results after them.
    return rows.map((row) => (row.kind === 'label' ? { ...row, id: group.labelId } : row));
  }

  const entry = { ...command.resolve(argument), group: command.group, groupLabel: command.groupLabel };

  return [
    { id: group.labelId, kind: 'label', label: command.groupLabel ?? command.group },
    { entry, id: entry.id, kind: 'entry' },
  ];
};

/** The action list filters with the root palette's matcher and lists every action before the user types. */
export const buildActionRows = (entry: PaletteEntry, query: string, t: TFunction): PaletteRow[] =>
  searchPaletteRows(buildActionEntries(entry, t), query, [], { showAllOnEmpty: true });

const DATE_TOKEN_SUGGESTIONS: Record<DateTokenKey, ReadonlyArray<{ labelKey: string; value: string }>> = {
  date: [
    { labelKey: 'commandPalette.date.today', value: 'today' },
    { labelKey: 'commandPalette.date.yesterday', value: 'yesterday' },
    { labelKey: 'commandPalette.date.aWeekAgo', value: '7d' },
  ],
  from: [
    { labelKey: 'commandPalette.date.today', value: 'today' },
    { labelKey: 'commandPalette.date.yesterday', value: 'yesterday' },
    { labelKey: 'commandPalette.date.pastWeek', value: '7d' },
  ],
  to: [
    { labelKey: 'commandPalette.date.today', value: 'today' },
    { labelKey: 'commandPalette.date.yesterday', value: 'yesterday' },
  ],
};

const buildDateSuggestionRows = ({
  onCompleteDateSuggestion,
  queryModel,
  t,
}: {
  onCompleteDateSuggestion: (query: string) => void;
  queryModel: PaletteQueryModel;
  t: TFunction;
}): PaletteRow[] => {
  if (!queryModel.datesEnabled) {
    return [];
  }

  const trailing = matchTrailingDateToken(queryModel.query);

  if (!trailing) {
    return [];
  }

  const partial = trailing.partialValue.toLowerCase();
  const options = DATE_TOKEN_SUGGESTIONS[trailing.key].filter((option) => option.value.startsWith(partial));
  const rows: PaletteRow[] = [{ id: 'label:date-suggestions', kind: 'label', label: t('commandPalette.date.date') }];

  for (const option of options) {
    const id = `date-suggestion:${trailing.key}:${option.value}`;

    rows.push({
      entry: {
        group: 'Date',
        groupLabel: t('commandPalette.groups.date'),
        id,
        isPersistentRecent: false,
        keepOpen: true,
        run: () => onCompleteDateSuggestion(completeTrailingDateToken(queryModel.query, option.value)),
        subtitle: `${trailing.key}:${option.value}`,
        title: t(option.labelKey),
      },
      id,
      kind: 'entry',
    });
  }

  rows.push({ id: 'label:date-format-hint', kind: 'label', label: t('commandPalette.date.formatHint') });

  return rows;
};

const buildScopeCommandEntries = ({
  enterScope,
  providers,
  t,
}: {
  enterScope: (providerKey: string, options?: { resetQuery?: boolean }) => void;
  providers: PaletteSearchProvider[];
  t: TFunction;
}): PaletteEntry[] =>
  providers.map((provider) => ({
    group: SEARCH_SCOPE_GROUP,
    groupLabel: t('commandPalette.search.in'),
    id: getPaletteContributionKey('scope-command', provider.providerKey),
    isPersistentRecent: true,
    keepOpen: true,
    keywords: `search find browse ${provider.label.toLowerCase()}`,
    run: () => enterScope(provider.providerKey, { resetQuery: true }),
    showInEmptyState: true,
    title: t('commandPalette.search.provider', { label: provider.label.toLowerCase() }),
  }));

/** Drops a label left without rows under it. */
const dropOrphanLabels = (rows: PaletteRow[]): PaletteRow[] =>
  rows.filter(
    (row, index) => row.kind !== 'label' || (rows[index + 1] !== undefined && rows[index + 1]?.kind !== 'label')
  );

export const buildCommandPaletteRows = ({
  argumentCommands = [],
  enterScope,
  entries,
  onCompleteDateSuggestion,
  onStageApplied,
  providers,
  providerSections,
  queryModel,
  recentIds,
  t,
}: {
  enterScope: (providerKey: string, options?: { resetQuery?: boolean }) => void;
  entries: PaletteEntry[];
  onCompleteDateSuggestion: (query: string) => void;
  onStageApplied: () => void;
  providers: PaletteSearchProvider[];
  providerSections: ProviderResultSection[];
  queryModel: PaletteQueryModel;
  recentIds: readonly string[];
  t: TFunction;
  /** Typed `>` commands; their own entries are already in `entries`. */
  argumentCommands?: readonly PaletteArgumentCommand[];
}): PaletteRow[] => {
  const {
    actionTarget,
    dateParse,
    isCommandsScope,
    isPureDateQuery,
    localQuery,
    query,
    scopeProvider,
    stage,
    trimmedQuery,
  } = queryModel;

  if (actionTarget) {
    return buildActionRows(actionTarget, query, t);
  }

  if (stage) {
    return buildStageRows(stage, onStageApplied, query, t);
  }

  if (scopeProvider) {
    return buildProviderSectionRows(providerSections, null, t);
  }

  const argumentMatch = isCommandsScope ? matchArgumentCommand(argumentCommands, localQuery) : null;
  const scopeCommandEntries = buildScopeCommandEntries({ enterScope, providers, t });
  const allEntries = [...entries, ...scopeCommandEntries];
  const dateSuggestionRows = buildDateSuggestionRows({ onCompleteDateSuggestion, queryModel, t });
  const matchText = dateParse === null ? localQuery : dateParse.text;
  const hasLiveRange = dateParse?.range !== undefined;
  const localRows = isPureDateQuery
    ? []
    : searchPaletteRows(allEntries, matchText, recentIds, {
        commandsOnly: isCommandsScope,
        recentLabel: t('commandPalette.groups.recent'),
        showAllOnEmpty: isCommandsScope && trimmedQuery.length === 0,
      });

  if (argumentMatch) {
    const { command } = argumentMatch;

    // The typed command first; other commands the text also matches follow, without the command's own entry again.
    return [
      ...buildArgumentCommandRows(argumentMatch, onStageApplied, t),
      ...dropOrphanLabels(localRows.filter((row) => row.kind !== 'entry' || row.entry.id !== command.id)),
    ];
  }

  if (isCommandsScope) {
    return localRows;
  }

  if (trimmedQuery.length === 0) {
    const hasDates = providers.some((provider) => provider.supportsCreatedAtRange);
    const syntaxHint =
      argumentCommands.length > 0
        ? hasDates
          ? t('commandPalette.syntax.typedCommandsAndDates')
          : t('commandPalette.syntax.typedCommands')
        : hasDates
          ? t('commandPalette.syntax.commandsAndDates')
          : t('commandPalette.syntax.commands');

    return [...localRows, { id: 'label:syntax-hint', kind: 'label', label: syntaxHint }];
  }

  const scopeProviders = isPureDateQuery ? providers.filter((provider) => provider.supportsCreatedAtRange) : providers;

  return [
    ...dateSuggestionRows,
    ...localRows,
    ...(matchText.trim().length >= PROVIDER_MIN_QUERY_LENGTH || hasLiveRange
      ? buildProviderSectionRows(providerSections, undefined, t)
      : []),
    ...buildScopeRows(scopeProviders, isPureDateQuery ? '' : matchText.trim(), t),
  ];
};
