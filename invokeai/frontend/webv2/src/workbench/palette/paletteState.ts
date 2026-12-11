import type { PaletteEntry, PaletteStage } from './entries';

export type PaletteMode =
  | { kind: 'root' }
  | { kind: 'scoped'; providerKey: string }
  | { kind: 'stage'; stage: PaletteStage }
  /** A typed command's picker, read from the command on each render so its options stay current. */
  | { kind: 'commandStage'; commandId: string }
  /** A result's action list; leaving it restores `previous` as it was. */
  | { kind: 'actions'; entry: PaletteEntry; previous: PaletteState };

export interface PaletteState {
  mode: PaletteMode;
  query: string;
  debouncedQuery: string;
  activeRowId: string | null;
}

export const createInitialPaletteState = (): PaletteState => ({
  activeRowId: null,
  debouncedQuery: '',
  mode: { kind: 'root' },
  query: '',
});

export const replacePaletteQuery = (state: PaletteState, query: string): PaletteState => ({
  ...state,
  activeRowId: null,
  query,
});

export const commitPaletteQuery = (state: PaletteState, debouncedQuery: string): PaletteState => ({
  ...state,
  debouncedQuery,
});

export const enterPaletteScope = (providerKey: string, query: string): PaletteState => ({
  activeRowId: null,
  debouncedQuery: query,
  mode: { kind: 'scoped', providerKey },
  query,
});

export const enterPaletteStage = (stage: PaletteStage, activeRowId: string | null): PaletteState => ({
  activeRowId,
  debouncedQuery: '',
  mode: { kind: 'stage', stage },
  query: '',
});

export const enterPaletteCommandStage = (commandId: string, activeRowId: string | null): PaletteState => ({
  activeRowId,
  debouncedQuery: '',
  mode: { commandId, kind: 'commandStage' },
  query: '',
});

/**
 * `previous` keeps the highlighted row and the query as committed: a pending debounce is cancelled on the way in, so
 * the returning list searches what it showed.
 */
export const enterPaletteActions = (
  state: PaletteState,
  entry: PaletteEntry,
  previous: Pick<PaletteState, 'activeRowId' | 'debouncedQuery'>
): PaletteState => ({
  activeRowId: null,
  debouncedQuery: '',
  mode: { entry, kind: 'actions', previous: { ...state, ...previous } },
  query: '',
});

/** Steps back one level: an action list to the results it came from, anything else to the root. */
export const leavePaletteOverlay = (state: PaletteState): PaletteState =>
  state.mode.kind === 'actions' ? state.mode.previous : createInitialPaletteState();

export const returnPaletteToRoot = (): PaletteState => createInitialPaletteState();

export const changePaletteSelection = (state: PaletteState, activeRowId: string | null): PaletteState =>
  state.activeRowId === activeRowId ? state : { ...state, activeRowId };
