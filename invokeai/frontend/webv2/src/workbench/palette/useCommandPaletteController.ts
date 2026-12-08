import type { ListCollection } from '@chakra-ui/react';
import type { KeyboardEvent } from 'react';

import { useMountEffect } from '@platform/react/useMountEffect';
import { describeDateRange, findInvalidDateToken, formatIsoDate } from '@platform/search/dateTokens';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import type {
  NavigablePaletteRow,
  PaletteArgumentCommand,
  PaletteEntry,
  PaletteRow,
  PaletteSearchProvider,
  PaletteStage,
  ProviderResultSection,
} from './entries';

import { buildArgumentCommandEntries, hasPaletteActions, matchArgumentCommand, STAGE_ENTRY_ID_PREFIX } from './entries';
import { PaletteDebouncer } from './paletteDebouncer';
import { derivePaletteQueryModel } from './paletteQueryModel';
import { buildCommandPaletteRows, buildStageRows } from './paletteRowModel';
import {
  commitPaletteQuery,
  createInitialPaletteState,
  enterPaletteActions,
  enterPaletteCommandStage,
  enterPaletteScope,
  leavePaletteOverlay,
  replacePaletteQuery,
  returnPaletteToRoot,
} from './paletteState';
import { getRecentEntryIds } from './recents';
import { usePaletteNavigation } from './usePaletteNavigation';
import { usePaletteProviderSections } from './usePaletteProviderSections';

const PROVIDER_DEBOUNCE_MS = 200;
const NO_SECTIONS: ProviderResultSection[] = [];
const NO_ARGUMENT_COMMANDS: PaletteArgumentCommand[] = [];
export const COMMAND_PALETTE_INPUT_ID = 'command-palette-query';

export interface CommandPaletteController {
  /** The result whose action list is open. */
  actionTarget: PaletteEntry | null;
  /** The highlighted result, when Tab would open its action list. */
  actionsHintTarget: PaletteEntry | null;
  activeRow: PaletteRow | undefined;
  activeRowId: string | null;
  chipLabel: string | null;
  /** The navigable rows, in order, as the combobox's items. */
  collection: ListCollection<NavigablePaletteRow>;
  /** Inline feedback for an unparseable date token value, or null. */
  dateInvalidHint: string | null;
  /** Formatted label of the applied date range, or null. */
  dateSummary: string | null;
  hasScopeRows: boolean;
  isOverlayOpen: boolean;
  onContentKeyDown: (event: KeyboardEvent<HTMLDivElement>) => void;
  /** The input's accessible name, which names the result while its action list is open. */
  inputLabel: string;
  /** Opens the highlighted result's action list (footer hint). */
  onOpenActions: () => void;
  /** Opens a row's action list (context menu); false when it has none. */
  onOpenRowActions: (rowId: string) => boolean;
  /** Step back one level: an action list to its results, a scope or stage to the root palette (chip dismiss). */
  onPopOverlay: () => void;
  onQueryChange: (query: string) => void;
  onRetry: () => void;
  onRowActive: (rowId: string) => void;
  onSearchKeyDown: (event: KeyboardEvent<HTMLInputElement>) => void;
  onSelectRow: (rowId: string) => void;
  placeholder: string;
  query: string;
  rows: PaletteRow[];
  scopeErrorMessage: string | null;
  scopeIsError: boolean;
  scopeIsFetching: boolean;
  scopeLabel: string | null;
  secondaryHint: string | undefined;
  stage: PaletteStage | null;
  trimmedQuery: string;
  statusMessage: string;
  isBusy: boolean;
}

export const useCommandPaletteController = ({
  argumentCommands = NO_ARGUMENT_COMMANDS,
  entries: hostEntries,
  onClose,
  providers,
}: {
  argumentCommands?: readonly PaletteArgumentCommand[];
  entries: PaletteEntry[];
  onClose: () => void;
  providers: PaletteSearchProvider[];
}): CommandPaletteController => {
  const { i18n, t } = useTranslation();
  const [paletteState, setPaletteState] = useState(createInitialPaletteState);
  const [recentIds] = useState(getRecentEntryIds);
  const [debouncer] = useState(
    () =>
      new PaletteDebouncer(PROVIDER_DEBOUNCE_MS, (value) => {
        setPaletteState((current) => commitPaletteQuery(current, value));
      })
  );

  useMountEffect(() => debouncer.cancel);

  const focusInput = useCallback(() => {
    window.requestAnimationFrame(() => document.getElementById(COMMAND_PALETTE_INPUT_ID)?.focus());
  }, []);
  const clearDebounce = debouncer.cancel;
  const { activeRowId, debouncedQuery, mode, query } = paletteState;
  const queryModel = useMemo(
    () => derivePaletteQueryModel({ argumentCommands, providers, state: { debouncedQuery, mode, query } }),
    [argumentCommands, debouncedQuery, mode, providers, query]
  );
  // An action list keeps the searches of the results it came from observed, so they return from the cache unchanged.
  const listQueryModel = useMemo(
    () =>
      mode.kind === 'actions'
        ? derivePaletteQueryModel({ argumentCommands, providers, state: mode.previous })
        : queryModel,
    [argumentCommands, mode, providers, queryModel]
  );
  const {
    actionTarget,
    dateParse,
    isWaitingForDebounce,
    localQuery,
    resolvedMode,
    scopeProvider,
    scopeProviderKey,
    stage,
    trimmedQuery,
  } = queryModel;
  const { results: providerResults, sections: listProviderSections } = usePaletteProviderSections({
    enabled: listQueryModel.shouldSearchProviders && !listQueryModel.isWaitingForDebounce,
    isWaitingForDebounce: listQueryModel.shouldSearchProviders && listQueryModel.isWaitingForDebounce,
    providerQuery: listQueryModel.providerQuery,
    providers: listQueryModel.activeProviders,
  });
  const providerSections = actionTarget ? NO_SECTIONS : listProviderSections;
  const scopedQueryResult = scopeProvider ? providerResults[0] : undefined;

  const resetOverlayState = useCallback(() => {
    clearDebounce();
    setPaletteState(returnPaletteToRoot());
  }, [clearDebounce]);
  const popOverlay = useCallback(() => {
    clearDebounce();
    setPaletteState(leavePaletteOverlay);
    focusInput();
  }, [clearDebounce, focusInput]);
  const onStageApplied = resetOverlayState;

  const previewRow = useCallback(
    (row: PaletteRow | undefined) => {
      if (!stage?.preview) {
        return;
      }

      if (row?.kind !== 'entry' || !row.entry.id.startsWith(STAGE_ENTRY_ID_PREFIX)) {
        stage.clearPreview?.();
        return;
      }

      stage.preview(row.entry.id.slice(STAGE_ENTRY_ID_PREFIX.length));
    },
    [stage]
  );

  const replaceQuery = useCallback(
    (nextQuery: string, { immediate = false }: { immediate?: boolean } = {}) => {
      const isCommandsQuery = !stage && !actionTarget && !scopeProvider && nextQuery.startsWith('>');
      const nextLocalQuery = isCommandsQuery ? nextQuery.slice(1) : nextQuery;
      const nextTrimmedQuery = nextLocalQuery.trim();

      setPaletteState((current) => replacePaletteQuery(current, nextQuery));
      clearDebounce();

      if (isCommandsQuery) {
        matchArgumentCommand(argumentCommands, nextLocalQuery)?.command.onReach?.();
      }

      if (stage) {
        // Stage preview needs the next synchronous row set while typing; labels are not rendered here, so the optional
        // translator is omitted.
        const nextRows = buildStageRows(stage, onStageApplied, nextQuery);
        previewRow(nextRows.find((row) => row.kind !== 'label'));
      }

      if (immediate) {
        debouncer.commit(nextTrimmedQuery);
        return;
      }

      debouncer.schedule(nextTrimmedQuery);
    },
    [actionTarget, argumentCommands, clearDebounce, debouncer, onStageApplied, previewRow, scopeProvider, stage]
  );

  const openCommandStage = useCallback(
    (commandId: string) => {
      const command = argumentCommands.find((candidate) => candidate.id === commandId);
      const currentOption = command?.stage?.options.find((option) => option.isCurrent);

      if (!command?.stage) {
        return;
      }

      command.onReach?.();
      clearDebounce();
      setPaletteState(
        enterPaletteCommandStage(commandId, currentOption ? `${STAGE_ENTRY_ID_PREFIX}${currentOption.id}` : null)
      );
    },
    [argumentCommands, clearDebounce]
  );

  const enterScope = useCallback(
    (providerKey: string, { resetQuery = false }: { resetQuery?: boolean } = {}) => {
      const target = providers.find((provider) => provider.providerKey === providerKey);
      const keptQuery = !target?.supportsCreatedAtRange && dateParse !== null ? dateParse.text.trim() : trimmedQuery;

      clearDebounce();
      setPaletteState(enterPaletteScope(providerKey, resetQuery ? '' : keptQuery));
      focusInput();
    },
    [clearDebounce, dateParse, focusInput, providers, trimmedQuery]
  );

  const openActions = useCallback(
    (entry: PaletteEntry, rowId: string) => {
      clearDebounce();
      setPaletteState((current) =>
        enterPaletteActions(current, entry, { activeRowId: rowId, debouncedQuery: trimmedQuery })
      );
      focusInput();
    },
    [clearDebounce, focusInput, trimmedQuery]
  );

  const entries = useMemo(
    () => [
      ...hostEntries,
      ...buildArgumentCommandEntries(argumentCommands, {
        openStage: openCommandStage,
        replaceQuery: (nextQuery) => replaceQuery(nextQuery, { immediate: true }),
      }),
    ],
    [argumentCommands, hostEntries, openCommandStage, replaceQuery]
  );

  const rows = useMemo(
    () =>
      buildCommandPaletteRows({
        argumentCommands,
        enterScope,
        entries,
        onCompleteDateSuggestion: (nextQuery) => replaceQuery(nextQuery, { immediate: true }),
        onStageApplied,
        providers,
        providerSections,
        queryModel,
        recentIds,
        t,
      }),
    [
      argumentCommands,
      enterScope,
      entries,
      onStageApplied,
      providerSections,
      providers,
      queryModel,
      recentIds,
      replaceQuery,
      t,
    ]
  );

  const navigation = usePaletteNavigation({
    actionTarget,
    activeRowId,
    clearDebounce,
    enterScope,
    focusInput,
    onClose,
    openActions,
    popOverlay,
    previewRow,
    query,
    rows,
    scopeProviderKey,
    setPaletteState,
    stage,
  });

  const onRetry = useCallback(() => {
    scopedQueryResult?.retry();
    focusInput();
  }, [focusInput, scopedQueryResult]);

  const dateInvalidHint = useMemo(() => {
    const invalid = dateParse === null ? undefined : findInvalidDateToken(localQuery, dateParse);

    return invalid ? t('commandPalette.states.invalidDate', { value: invalid.raw }) : null;
  }, [dateParse, localQuery, t]);
  const dateShape = dateParse?.range && dateInvalidHint === null ? describeDateRange(dateParse.range) : null;
  const dateSummary =
    dateShape === null
      ? null
      : dateShape.kind === 'day'
        ? t('commandPalette.date.day', { date: formatIsoDate(dateShape.date, i18n.resolvedLanguage) })
        : dateShape.kind === 'range'
          ? t('commandPalette.date.range', {
              from: formatIsoDate(dateShape.from, i18n.resolvedLanguage),
              to: formatIsoDate(dateShape.to, i18n.resolvedLanguage),
            })
          : dateShape.kind === 'from'
            ? t('commandPalette.date.from', { date: formatIsoDate(dateShape.date, i18n.resolvedLanguage) })
            : t('commandPalette.date.through', { date: formatIsoDate(dateShape.date, i18n.resolvedLanguage) });

  const isBusy = providerSections.some((section) => section.isFetching || section.isWaitingForDebounce);
  const failedProviderCount = providerSections.filter((section) => section.isError).length;
  const providerResultCount = providerSections.reduce((count, section) => count + section.entries.length, 0);
  const statusMessage = actionTarget
    ? t('commandPalette.states.actionCount', {
        count: rows.filter((row) => row.kind === 'entry').length,
        title: actionTarget.title,
      })
    : isBusy
      ? t('commandPalette.states.searching')
      : failedProviderCount > 0
        ? t('commandPalette.states.partialFailure', { count: providerResultCount, failed: failedProviderCount })
        : t('commandPalette.states.resultCount', { count: providerResultCount });
  const { activeRow, openRowActions } = navigation;
  const actionsHintTarget = activeRow?.kind === 'entry' && hasPaletteActions(activeRow.entry) ? activeRow.entry : null;
  const onOpenActions = useCallback(() => {
    if (activeRow) {
      openRowActions(activeRow.id);
    }
  }, [activeRow, openRowActions]);

  return {
    actionTarget,
    actionsHintTarget,
    activeRow,
    activeRowId: navigation.activeRowId,
    chipLabel: actionTarget ? actionTarget.title : stage ? stage.title : (scopeProvider?.label ?? null),
    collection: navigation.collection,
    dateInvalidHint,
    dateSummary,
    hasScopeRows: rows.some((row) => row.kind === 'scope'),
    inputLabel: actionTarget
      ? t('commandPalette.actionList.inputLabel', { title: actionTarget.title })
      : t('commandPalette.inputLabel'),
    isBusy,
    isOverlayOpen: resolvedMode.kind !== 'root',
    onContentKeyDown: navigation.onContentKeyDown,
    onOpenActions,
    onOpenRowActions: openRowActions,
    onPopOverlay: popOverlay,
    onQueryChange: replaceQuery,
    onRetry,
    onRowActive: navigation.onRowActive,
    onSearchKeyDown: navigation.onSearchKeyDown,
    onSelectRow: navigation.onSelectRow,
    placeholder: actionTarget
      ? t('commandPalette.placeholders.actions')
      : stage
        ? t('commandPalette.placeholders.stage')
        : scopeProvider
          ? t('commandPalette.placeholders.scope', { label: scopeProvider.label.toLowerCase() })
          : t('commandPalette.placeholders.root'),
    query,
    rows,
    scopeErrorMessage: scopedQueryResult?.errorMessage ?? null,
    scopeIsError: Boolean(scopeProvider && scopedQueryResult?.isError),
    scopeIsFetching: Boolean(scopeProvider && (scopedQueryResult?.isFetching || isWaitingForDebounce)),
    scopeLabel: scopeProvider?.label.toLowerCase() ?? null,
    secondaryHint: navigation.secondaryHint,
    stage,
    statusMessage,
    trimmedQuery,
  };
};
