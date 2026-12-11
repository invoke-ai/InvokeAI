import type { TFunction } from 'i18next';

import { describe, expect, it, vi } from 'vitest';

import type { PaletteArgumentCommand, PaletteEntry, PaletteSearchProvider, ProviderResultSection } from './entries';

import { derivePaletteQueryModel } from './paletteQueryModel';
import { buildCommandPaletteRows, buildStageRows } from './paletteRowModel';
import { createInitialPaletteState, enterPaletteActions, enterPaletteStage, type PaletteState } from './paletteState';

const t = ((key: string, options?: Record<string, unknown>) =>
  typeof options?.label === 'string' ? `${key}:${options.label}` : key) as TFunction;
const entry = (id: string, showInEmptyState = true): PaletteEntry => ({
  group: 'Commands',
  id,
  isPersistentRecent: true,
  run: vi.fn(),
  showInEmptyState,
  title: id,
});
const provider = (supportsCreatedAtRange = false): PaletteSearchProvider => ({
  contextKey: 'images',
  label: 'Images',
  providerKey: 'images',
  search: vi.fn(() => []),
  supportsCreatedAtRange,
});
const queriedState = (query: string): PaletteState => ({
  ...createInitialPaletteState(),
  debouncedQuery: query,
  query,
});
const build = ({
  argumentCommands,
  entries = [],
  providers = [],
  providerSections = [],
  state = createInitialPaletteState(),
}: {
  argumentCommands?: PaletteArgumentCommand[];
  entries?: PaletteEntry[];
  providers?: PaletteSearchProvider[];
  providerSections?: ProviderResultSection[];
  state?: PaletteState;
}) => {
  const queryModel = derivePaletteQueryModel({ providers, state });

  return buildCommandPaletteRows({
    argumentCommands,
    enterScope: vi.fn(),
    entries,
    onCompleteDateSuggestion: vi.fn(),
    onStageApplied: vi.fn(),
    providers,
    providerSections,
    queryModel,
    recentIds: entries.map((candidate) => candidate.id),
    t,
  });
};

describe('buildCommandPaletteRows', () => {
  it('suppresses recents for pure-date queries and renders only date-capable provider paths', () => {
    const images = provider(true);
    const providerEntry = entry('dated-image', false);
    const providerSections: ProviderResultSection[] = [
      {
        entries: [providerEntry],
        isError: false,
        isFetching: false,
        isWaitingForDebounce: false,
        provider: images,
        retry: vi.fn(),
      },
    ];

    const rows = build({
      entries: [entry('recent-command')],
      providers: [images, { ...provider(), label: 'Workflows', providerKey: 'workflows' }],
      providerSections,
      state: queriedState('from:2026-07-14'),
    });

    expect(rows.some((row) => row.id.includes('recent-command'))).toBe(false);
    expect(rows.some((row) => row.kind === 'entry' && row.entry.id === providerEntry.id)).toBe(true);
    expect(rows.filter((row) => row.kind === 'scope').map((row) => row.providerKey)).toEqual(['images']);
  });

  it('renders date suggestions before other root results', () => {
    const rows = build({ providers: [provider(true)], state: queriedState('from:') });

    expect(rows[0]).toMatchObject({ id: 'label:date-suggestions', kind: 'label' });
    expect(rows.some((row) => row.id === 'date-suggestion:from:today')).toBe(true);
  });

  it('keeps stage rows isolated from root entries and providers', () => {
    const stage = {
      options: [{ apply: vi.fn(), id: 'dark', isCurrent: true, label: 'Dark' }],
      title: 'Theme',
    };
    const rows = build({
      entries: [entry('root-command')],
      providers: [provider()],
      state: enterPaletteStage(stage, null),
    });

    expect(rows.some((row) => row.id.includes('root-command'))).toBe(false);
    expect(rows.some((row) => row.id === 'stage:dark')).toBe(true);
  });

  it("lists only the target's actions, primary first, filtered by the query", () => {
    const target: PaletteEntry = {
      ...entry('image'),
      actions: [
        { id: 'reveal', label: 'Reveal in Gallery', run: vi.fn() },
        { id: 'canvas', keywords: 'send', label: 'Edit on Canvas', run: vi.fn() },
      ],
      runLabel: 'Open in Preview',
    };
    const opened = enterPaletteActions(createInitialPaletteState(), target, { activeRowId: null, debouncedQuery: '' });
    const titles = (state: PaletteState) =>
      build({ entries: [entry('root-command')], providers: [provider()], state }).flatMap((row) =>
        row.kind === 'entry' ? [row.entry.title] : []
      );

    expect(titles(opened)).toEqual(['Open in Preview', 'Reveal in Gallery', 'Edit on Canvas']);
    expect(titles({ ...opened, debouncedQuery: 'canvas', query: 'canvas' })).toEqual(['Edit on Canvas']);
    expect(titles({ ...opened, debouncedQuery: 'send', query: 'send' })).toEqual(['Edit on Canvas']);
  });

  it('leads with a typed command in > mode, then the other matches, and stays fuzzy otherwise', () => {
    const steps: PaletteArgumentCommand = {
      aliases: ['steps'],
      group: 'Generation',
      groupLabel: 'Generation',
      id: 'generation.steps',
      resolve: (argument) => ({ ...entry('generation.steps:value'), title: `Set steps to ${argument}` }),
      title: 'Set steps…',
    };
    const lora: PaletteArgumentCommand = {
      aliases: ['add lora'],
      group: 'Generation',
      id: 'generation.addLora',
      stage: {
        options: ['Detail', 'Film grain'].map((label) => ({ apply: vi.fn(), id: label, isCurrent: false, label })),
        title: 'Add LoRA',
      },
      title: 'Add LoRA…',
    };
    const titles = (query: string, commands = [steps, lora]) =>
      build({
        argumentCommands: commands,
        entries: [entry('steps-help'), { ...entry('generation.steps'), title: 'Set steps…' }],
        state: queriedState(query),
      }).map((row) => (row.kind === 'entry' ? row.entry.title : row.kind === 'label' ? `[${row.label}]` : row.id));

    expect(titles('>steps')).toEqual(['[Generation]', 'Set steps to ', '[Commands]', 'steps-help']);
    expect(titles('>add lora film')).toEqual(['[Generation]', 'Film grain']);
    expect(titles('>add lora')).toEqual(['[Generation]', 'Detail', 'Film grain']);
    expect(titles('>step')).toContain('Set steps…');
    expect(titles('steps 30')).not.toContain('Set steps to 30');

    const emptyLora = { ...lora, stage: { ...lora.stage!, emptyMessage: 'No LoRAs', options: [] } };
    const [label, empty] = build({ argumentCommands: [emptyLora], state: queriedState('>add lora x') });

    expect(label).toMatchObject({ kind: 'label' });
    expect(empty).toMatchObject({ entry: { disabled: true, title: 'No LoRAs' }, kind: 'entry' });

    const retry = vi.fn();
    const failedLora = {
      ...emptyLora,
      stage: { ...emptyLora.stage, emptyMessage: 'Models failed', retryEmpty: retry },
    };

    expect(build({ argumentCommands: [failedLora], state: queriedState('>add lora') })[1]).toEqual({
      id: 'stage-empty',
      kind: 'retry',
      label: 'Models failed',
      retry,
    });
  });

  it('adds the host-appropriate syntax hint to the empty launcher', () => {
    const commandsOnly = build({ entries: [entry('command')] });
    const withDates = build({ entries: [entry('command')], providers: [provider(true)] });

    expect(commandsOnly.at(-1)).toMatchObject({ label: 'commandPalette.syntax.commands' });
    expect(withDates.at(-1)).toMatchObject({ label: 'commandPalette.syntax.commandsAndDates' });
  });
});

describe('buildStageRows', () => {
  const stage = {
    options: [
      { apply: vi.fn(), id: 'dark', isCurrent: true, label: 'Dark' },
      { apply: vi.fn(), id: 'light', isCurrent: false, label: 'Light' },
    ],
    title: 'Theme',
  };

  it('shows every option for an empty query', () => {
    const rows = buildStageRows(stage, vi.fn(), '');

    expect(rows.filter((row) => row.kind === 'entry').map((row) => row.id)).toEqual(['stage:dark', 'stage:light']);
  });

  it('filters options for a non-empty query', () => {
    const rows = buildStageRows(stage, vi.fn(), 'li');

    expect(rows.filter((row) => row.kind === 'entry').map((row) => row.id)).toEqual(['stage:light']);
  });

  it('marks the current option with the localized subtitle when a translator is supplied', () => {
    const rows = buildStageRows(stage, vi.fn(), '', t);
    const current = rows.find((row) => row.id === 'stage:dark');

    expect(current?.kind === 'entry' && current.entry.subtitle).toBe('commandPalette.settings.current');
  });
});
