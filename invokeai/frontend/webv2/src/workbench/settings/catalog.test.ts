import type { SettingDefinition, SettingsContribution } from '@platform/ui/settings/contracts';
import type { WidgetManifest } from '@workbench/widgetContracts';

import { createInstance } from 'i18next';
import { EyeIcon } from 'lucide-react';
import { describe, expect, it, vi } from 'vitest';

import { buildSettingsCatalog, getAvailableSettings, searchSettings, settingsCatalog } from './catalog';

const field = (id: string, overrides: Partial<SettingDefinition> = {}): SettingDefinition =>
  ({ id, kind: 'boolean', label: id, scope: 'preference', ...overrides }) as SettingDefinition;
const contribution = (id: string, fields: readonly SettingDefinition[]): SettingsContribution => ({
  fields,
  id,
  label: id,
  load: vi.fn(() => Promise.resolve({ Field: () => null })),
});
const widget = (settings: SettingsContribution): WidgetManifest => ({
  allowMultiple: false,
  allowedRegions: ['right'],
  failurePolicy: { isolateRenderFailure: true, onRegistrationFailure: 'disable' },
  icon: EyeIcon,
  id: 'preview',
  label: 'Preview widget',
  load: vi.fn(() => Promise.resolve({ view: () => null })),
  settings,
  version: 1,
});

const i18n = createInstance();
await i18n.init({
  lng: 'fr',
  resources: {
    fr: {
      translation: {
        section: 'Aperçu',
        label: 'Arrière-plan',
        description: 'Afficher les zones transparentes',
        group: 'Visibilité',
        option: 'Damier',
      },
    },
  },
});

describe('settings catalog composition', () => {
  it('builds and searches metadata without loading editors or widget implementations', () => {
    const application = contribution('appearance', [field('motion')]);
    const previewSettings = contribution('preview', [field('filmstrip')]);
    const preview = widget(previewSettings);
    const sections = buildSettingsCatalog([application], [preview]);

    expect(searchSettings(sections, 'filmstrip', i18n.t).map((section) => section.id)).toEqual(['preview']);
    expect(application.load).not.toHaveBeenCalled();
    expect(previewSettings.load).not.toHaveBeenCalled();
    expect(preview.load).not.toHaveBeenCalled();
  });

  it('merges application fields with their widget section while retaining field bindings and widget identity', async () => {
    const previewSettings = contribution('preview', [field('filmstrip', { scope: 'project' })]);
    previewSettings.label = 'Preview preferences';
    const projectSettings = contribution('preview', [field('antialias')]);
    const preview = widget(previewSettings);
    const sections = buildSettingsCatalog([projectSettings], [preview]);

    expect(sections).toHaveLength(1);
    const section = sections[0]!;
    expect(section).toMatchObject({
      group: 'widgets',
      icon: EyeIcon,
      id: 'preview',
      label: 'Preview preferences',
      widgetId: 'preview',
    });
    expect(section.entries.map((entry) => entry.field)).toEqual([previewSettings.fields[0], projectSettings.fields[0]]);
    const [widgetEntry, applicationEntry] = section.entries;
    await widgetEntry!.resource.load();
    expect(previewSettings.load).toHaveBeenCalledOnce();
    expect(projectSettings.load).not.toHaveBeenCalled();
    await applicationEntry!.resource.load();
    expect(projectSettings.load).toHaveBeenCalledOnce();
  });

  it('rejects duplicate entry IDs inside a contribution and across a merged section', () => {
    expect(() => buildSettingsCatalog([contribution('appearance', [field('motion'), field('motion')])], [])).toThrow(
      'Duplicate or empty setting appearance.motion'
    );
    expect(() =>
      buildSettingsCatalog(
        [contribution('preview', [field('filmstrip')])],
        [widget(contribution('preview', [field('filmstrip')]))]
      )
    ).toThrow('Duplicate or empty setting preview.filmstrip');
  });

  it('rejects empty entry IDs and quick placements that do not belong to the contribution', () => {
    expect(() => buildSettingsCatalog([contribution('appearance', [field('')])], [])).toThrow(
      'Duplicate or empty setting appearance.'
    );
    const previewSettings = contribution('preview', [field('filmstrip')]);
    previewSettings.quick = ['antialias'];
    expect(() =>
      buildSettingsCatalog([contribution('preview', [field('antialias')])], [widget(previewSettings)])
    ).toThrow('Unknown quick setting preview.antialias');
  });
});

describe('settings search', () => {
  const display = field('display', {
    description: (t) => t('description'),
    group: (t) => t('group'),
    keywords: 'checkerboard alpha',
    kind: 'select',
    label: (t) => t('label'),
    options: [{ label: (t) => t('option'), value: 'checker' }],
  });
  const previewSettings = contribution('preview', [
    display,
    field('vocabulary', { kind: 'custom', label: 'Vocabulary editor', keywords: 'semantic categories' }),
  ]);
  previewSettings.label = (t) => t('section');
  const sections = buildSettingsCatalog([], [widget(previewSettings)]);
  const resultIds = (query: string) =>
    searchSettings(sections, query, i18n.t).flatMap((section) => section.entries.map((entry) => entry.field.id));

  it.each(['ARRIERE', 'transparentes', 'visibilite', 'damier', 'checkerboard', 'alpha'])(
    'finds localized metadata and explicit aliases: %s',
    (query) => {
      expect(resultIds(query)).toEqual(['display']);
    }
  );

  it('requires every word across section, label, description, group, options, and aliases', () => {
    expect(resultIds(' APERCU   arriere transparentes VISIBILITE damier ALPHA ')).toEqual(['display']);
    expect(resultIds('arriere missing')).toEqual([]);
  });

  it('keeps custom editors searchable destinations and preserves catalog order', () => {
    expect(resultIds('semantic editor')).toEqual(['vocabulary']);
    expect(resultIds('apercu')).toEqual(['display', 'vocabulary']);
    expect(resultIds('   ')).toEqual(['display', 'vocabulary']);
    expect(searchSettings(sections, 'categories', i18n.t)[0]!.entries[0]!.field.kind).toBe('custom');
    expect(previewSettings.load).not.toHaveBeenCalled();
  });
});

describe('settings availability', () => {
  const sections = buildSettingsCatalog(
    [
      contribution('appearance', [field('motion')]),
      contribution('behavior', [field('autoSwitch')]),
      contribution('preview', [field('antialias')]),
      contribution('server', [field('devices', { scope: 'server' })]),
    ],
    [widget(contribution('preview', [field('filmstrip', { scope: 'project' })]))]
  );
  const shown = (canManageAppConfig: boolean) =>
    getAvailableSettings(sections, { canManageAppConfig, canViewEveryonesQueue: canManageAppConfig }).map((section) => [
      section.id,
      section.entries.map((entry) => entry.field.id),
    ]);

  it('keeps per-project and widget settings everywhere: they edit a pin in a project and a default outside one', () => {
    expect(shown(true)).toEqual([
      ['appearance', ['motion']],
      ['behavior', ['autoSwitch']],
      ['preview', ['filmstrip', 'antialias']],
      ['server', ['devices']],
    ]);
  });

  it('shows the server section only to accounts that can manage the app configuration', () => {
    expect(shown(false).map(([id]) => id)).toEqual(['appearance', 'behavior', 'preview']);
  });

  it("offers the queue's Everyone scope to administrators alone", () => {
    const scopes = (canViewEveryonesQueue: boolean) =>
      getAvailableSettings(settingsCatalog, { canManageAppConfig: false, canViewEveryonesQueue })
        .flatMap((section) => section.entries)
        .flatMap(({ field }) => (field.id === 'queueJobsScope' && field.kind === 'select' ? field.options : []))
        .map((option) => option.value);

    expect(scopes(true)).toEqual(['active-project', 'mine', 'everyone']);
    expect(scopes(false)).toEqual(['active-project', 'mine']);
  });
});

describe('the shipped catalog', () => {
  it("lists the project's generation flags under Widgets, as the Generate widget's section", () => {
    const generate = settingsCatalog.find((section) => section.id === 'generate')!;

    expect(generate).toMatchObject({ group: 'widgets', widgetId: 'generate' });
    expect(generate.entries.map((entry) => entry.field.id)).toEqual(['useCpuNoise', 'useNsfwChecker', 'useWatermark']);
    expect(settingsCatalog.some((section) => section.id === 'generation')).toBe(false);
  });
});
