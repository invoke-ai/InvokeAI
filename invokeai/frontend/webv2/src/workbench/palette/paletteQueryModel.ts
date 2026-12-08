import type { DateTokenParse } from '@platform/search/dateTokens';

import { parseDateTokens } from '@platform/search/dateTokens';

import type {
  PaletteArgumentCommand,
  PaletteEntry,
  PaletteProviderQuery,
  PaletteSearchProvider,
  PaletteStage,
} from './entries';
import type { PaletteMode, PaletteState } from './paletteState';

import { PROVIDER_MIN_QUERY_LENGTH } from './entries';

const NO_PROVIDERS: PaletteSearchProvider[] = [];

export interface PaletteQueryModel {
  /** The result whose action list is open. */
  actionTarget: PaletteEntry | null;
  activeProviders: PaletteSearchProvider[];
  dateParse: DateTokenParse | null;
  datesEnabled: boolean;
  isCommandsScope: boolean;
  isPureDateQuery: boolean;
  isWaitingForDebounce: boolean;
  liveProviderQuery: PaletteProviderQuery;
  localQuery: string;
  providerQuery: PaletteProviderQuery;
  query: string;
  resolvedMode: PaletteMode;
  scopeProvider: PaletteSearchProvider | null;
  scopeProviderKey: string | null;
  shouldSearchProviders: boolean;
  stage: PaletteStage | null;
  trimmedQuery: string;
}

const ROOT_MODE: PaletteMode = { kind: 'root' };

/** A scope whose provider left, or a command picker whose command did, falls back to the root. */
export const derivePaletteQueryModel = ({
  argumentCommands = [],
  providers,
  state,
}: {
  argumentCommands?: readonly PaletteArgumentCommand[];
  providers: PaletteSearchProvider[];
  state: Pick<PaletteState, 'debouncedQuery' | 'mode' | 'query'>;
}): PaletteQueryModel => {
  const { mode } = state;
  const scopeProvider =
    mode.kind === 'scoped' ? (providers.find((provider) => provider.providerKey === mode.providerKey) ?? null) : null;
  const commandStage =
    mode.kind === 'commandStage'
      ? (argumentCommands.find((command) => command.id === mode.commandId)?.stage ?? null)
      : null;
  const resolvedMode =
    (mode.kind === 'scoped' && scopeProvider === null) || (mode.kind === 'commandStage' && commandStage === null)
      ? ROOT_MODE
      : mode;
  const stage = resolvedMode.kind === 'stage' ? resolvedMode.stage : commandStage;
  const actionTarget = resolvedMode.kind === 'actions' ? resolvedMode.entry : null;
  // Stages and action lists filter their own rows; no provider, date or command syntax applies.
  const isLocalList = stage !== null || actionTarget !== null;
  const scopeProviderKey = resolvedMode.kind === 'scoped' ? resolvedMode.providerKey : null;
  const isCommandsScope = !isLocalList && !scopeProvider && state.query.startsWith('>');
  const localQuery = isCommandsScope ? state.query.slice(1) : state.query;
  const trimmedQuery = localQuery.trim();
  const datesEnabled =
    !isLocalList &&
    !isCommandsScope &&
    (scopeProvider
      ? Boolean(scopeProvider.supportsCreatedAtRange)
      : providers.some((provider) => provider.supportsCreatedAtRange));
  const dateParse = datesEnabled ? parseDateTokens(localQuery) : null;
  const debouncedParse = datesEnabled ? parseDateTokens(state.debouncedQuery) : null;
  const providerQuery: PaletteProviderQuery = {
    range: debouncedParse?.range,
    text: (debouncedParse === null ? state.debouncedQuery : debouncedParse.text).trim(),
  };
  const liveProviderQuery: PaletteProviderQuery = {
    range: dateParse?.range,
    text: (dateParse === null ? localQuery : dateParse.text).trim(),
  };
  const isWaitingForDebounce =
    providerQuery.text !== liveProviderQuery.text ||
    providerQuery.range?.from !== liveProviderQuery.range?.from ||
    providerQuery.range?.to !== liveProviderQuery.range?.to;
  const shouldSearchProviders =
    (scopeProvider !== null ||
      liveProviderQuery.text.length >= PROVIDER_MIN_QUERY_LENGTH ||
      liveProviderQuery.range !== undefined) &&
    !isLocalList &&
    !isCommandsScope;
  const isPureDateQuery = liveProviderQuery.range !== undefined && liveProviderQuery.text.length === 0;
  const baseProviders = scopeProvider ? [scopeProvider] : providers.filter((provider) => !provider.scopedOnly);
  const activeProviders =
    isLocalList || isCommandsScope
      ? NO_PROVIDERS
      : isPureDateQuery
        ? baseProviders.filter((provider) => provider.supportsCreatedAtRange)
        : baseProviders;

  return {
    actionTarget,
    activeProviders,
    dateParse,
    datesEnabled,
    isCommandsScope,
    isPureDateQuery,
    isWaitingForDebounce,
    liveProviderQuery,
    localQuery,
    providerQuery,
    query: state.query,
    resolvedMode,
    scopeProvider,
    scopeProviderKey,
    shouldSearchProviders,
    stage,
    trimmedQuery,
  };
};
