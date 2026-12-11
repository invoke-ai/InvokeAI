import { THEMES } from '@theme/themes';
import { describe, expect, it } from 'vitest';

import { WORKBENCH_LANGUAGES, type WorkbenchLanguage } from './languages';

const catalogModules = import.meta.glob<string>('../../../public/locales/*.json', {
  eager: true,
  import: 'default',
  query: '?raw',
});
const sourceModules = import.meta.glob('../../**/*.{ts,tsx}', {
  eager: true,
  import: 'default',
  query: '?raw',
});

/** Dynamic prefixes are exempt only with readable defaultValue; command titles use their definition title. */
export const DYNAMIC_KEY_PREFIXES = ['commandPalette.commands.'];

const isTestModule = (path: string): boolean => /\.test\.|\.type-test\.|\.testing\./.test(path);

const readCatalog = (language: WorkbenchLanguage): Record<string, unknown> => {
  const contents = catalogModules[`../../../public/locales/${language}.json`];
  if (contents === undefined) {
    throw new Error(`Missing locale catalog: ${language}.json`);
  }
  return JSON.parse(contents);
};

const flattenCatalog = (value: unknown, prefix = '', entries = new Map<string, unknown>()): Map<string, unknown> => {
  if (typeof value === 'object' && value !== null) {
    // A returnObjects caller can read an array at its own key.
    if (Array.isArray(value)) {
      entries.set(prefix, value);
    }
    for (const [segment, child] of Object.entries(value)) {
      flattenCatalog(child, prefix ? `${prefix}.${segment}` : segment, entries);
    }
  } else {
    entries.set(prefix, value);
  }
  return entries;
};

const englishCatalog = readCatalog('en');
const en = flattenCatalog(englishCatalog);
const catalogs = WORKBENCH_LANGUAGES.map(
  (language) => [language, language === 'en' ? en : flattenCatalog(readCatalog(language))] as const
);
// Top-level namespaces keep the source scan from matching arbitrary dotted strings.
const NAMESPACES = Object.keys(englishCatalog);
const PLURAL_SUFFIX = /_(?:zero|one|two|few|many|other)$/u;
const catalogKeys = new Set<string>();
const pluralStems = new Set<string>();
for (const key of en.keys()) {
  catalogKeys.add(key);
  if (PLURAL_SUFFIX.test(key)) {
    const stem = key.replace(PLURAL_SUFFIX, '');
    pluralStems.add(stem);
    catalogKeys.add(stem);
  }
}

const ENGLISH_UNSUFFIXED_ONE = 'commandPalette.providers.boardSubtitle';
const ENGLISH_PLURAL_ONLY = 'widgets.layers.control.modelCaption.ambiguous';
const LITERAL_SINGULAR_COUNTS = new Set([
  'projects.file.missingBoardItems_one',
  'projects.file.unplacedBoards_one',
  'projects.file.missingReferences_one',
  'projects.file.unstarredItems_one',
]);

const englishPluralKey = (stem: string, category: Intl.LDMLPluralRule): string => {
  const key = `${stem}_${category}`;
  if (category === 'one' && stem === ENGLISH_UNSUFFIXED_ONE) {
    return stem;
  }
  if (en.has(key) || (category === 'one' && stem !== ENGLISH_PLURAL_ONLY)) {
    return key;
  }
  return `${stem}_other`;
};

const expectedMessages = (language: WorkbenchLanguage) => {
  // Keep the source keys, including any explicit _zero message. Then add the runtime plural forms for the locale.
  const expected = new Map(en);
  const rules = new Intl.PluralRules(language);
  const categories = rules.resolvedOptions().pluralCategories;
  // French and Portuguese group zero into `one`, while Russian and Ukrainian group integers ending in 1.
  const oneIncludesMultipleCounts = [0, 21].some((count) => rules.select(count) === 'one');

  for (const stem of pluralStems) {
    for (const category of categories) {
      const sourceKey = englishPluralKey(stem, category);
      const localizedKey = language === 'en' ? sourceKey : `${stem}_${category}`;
      const source = en.get(sourceKey);
      const useCount =
        oneIncludesMultipleCounts && LITERAL_SINGULAR_COUNTS.has(sourceKey) && typeof source === 'string';
      expected.set(localizedKey, useCount ? source.replace(/^1\b/u, '{{count}}') : source);
    }
  }
  return expected;
};

// Match complete nesting calls before interpolation so their keys, arguments and placeholders travel together.
const messageSyntax = (value: string): string =>
  JSON.stringify((value.match(/\$t\([^)]*\)|\{\{[^{}]+\}\}|<[^<>]+>|\$t\(|\{\{|\}\}/gu) ?? []).sort());

const KEY_PATTERN = '[A-Za-z0-9_]+(?:\\.[A-Za-z0-9_]+)+';
// `t('a.b')` — the translator call itself.
const T_CALL = new RegExp(String.raw`\bt\(\s*['"](${KEY_PATTERN})['"]`, 'g');
// `i18nKey="a.b"` — the <Trans> form.
const I18N_KEY_PROP = new RegExp(String.raw`\bi18nKey\s*=\s*['"](${KEY_PATTERN})['"]`, 'g');
// `labelKey: 'a.b'` / `titleKey: 'a.b'` — keys held in const maps and passed to `t()` indirectly.
const KEY_PROPERTY = new RegExp(String.raw`\b\w*[Kk]ey\s*:\s*['"](${KEY_PATTERN})['"]`, 'g');

// `t('a.b')` with no options: nothing can fill the value's `{{placeholders}}`.
const BARE_T_CALL = new RegExp(String.raw`\bt\(\s*['"](${KEY_PATTERN})['"]\s*\)`, 'g');

const readCatalogString = (key: string, catalog = en): string | undefined => {
  const value = catalog.get(key);
  return typeof value === 'string' ? value : undefined;
};

const collectKeys = (source: string): string[] => {
  const found: string[] = [];

  for (const pattern of [T_CALL, I18N_KEY_PROP, KEY_PROPERTY]) {
    pattern.lastIndex = 0;

    for (const match of source.matchAll(pattern)) {
      const key = match[1];

      if (key && NAMESPACES.includes(key.split('.')[0] ?? '')) {
        found.push(key);
      }
    }
  }

  return found;
};

const usages = Object.entries(sourceModules)
  .filter(([path]) => !isTestModule(path))
  .flatMap(([path, source]) => collectKeys(source as string).map((key) => ({ key, path })));

describe('translation keys', () => {
  it('resolves every static key against the English catalog', () => {
    // A broken glob would make every assertion here vacuously pass.
    expect(usages.length).toBeGreaterThan(500);
    const missing = usages
      .filter(({ key }) => !catalogKeys.has(key))
      .filter(({ key }) => !DYNAMIC_KEY_PREFIXES.some((prefix) => key.startsWith(prefix)))
      .map(({ key, path }) => `${key} (${path.replace('../../', 'src/')})`);

    for (const { id } of THEMES) {
      const key = `settings.catalog.themeId.descriptions.${id}`;
      if (!catalogKeys.has(key)) {
        missing.push(`${key} (src/workbench/settings/CustomSettingsEditors.tsx)`);
      }
    }
    expect([...new Set(missing)].sort()).toEqual([]);
  });

  it('passes options wherever the English value interpolates', () => {
    // A key shared by an interpolating caller and a bare one renders the literal `{{name}}` at the bare call.
    const unfilled = Object.entries(sourceModules)
      .filter(([path]) => !isTestModule(path))
      .flatMap(([path, source]) =>
        [...(source as string).matchAll(BARE_T_CALL)].flatMap(([, key]) =>
          key && readCatalogString(key)?.includes('{{') ? [`${key} (${path.replace('../../', 'src/')})`] : []
        )
      );

    expect([...new Set(unfilled)].sort()).toEqual([]);
  });

  it('declares each shipped locale ready in the build metadata', () => {
    const availability = JSON.parse(import.meta.env.LOCALE_AVAILABILITY) as Record<string, { ready?: boolean }>;
    const ready = Object.keys(availability).filter((language) => availability[language]?.ready === true);
    expect(ready.sort()).toEqual([...WORKBENCH_LANGUAGES].sort());
  });

  it.each(catalogs)('validates the %s catalog and its message syntax', (language, catalog) => {
    const problems: string[] = [];
    for (const [key, source] of expectedMessages(language)) {
      const value = catalog.get(key);
      if (Array.isArray(source)) {
        if (!Array.isArray(value) || value.length !== source.length) {
          problems.push(`${key}: expected an array of length ${source.length}`);
        }
        continue;
      }
      if (typeof source !== 'string' || !source.trim()) {
        problems.push(`${key}: missing or blank English source message`);
      } else if (typeof value !== 'string' || !value.trim()) {
        problems.push(`${key}: missing or blank message`);
      } else if (key === 'app.name' && value !== source) {
        problems.push(`${key}: expected product name ${JSON.stringify(source)}`);
      } else {
        const expected = messageSyntax(source);
        const actual = messageSyntax(value);
        if (actual !== expected) {
          problems.push(`${key}: expected syntax ${expected}, found ${actual}`);
        }
      }
    }
    expect(problems.slice(0, 20), `${language}.json has ${problems.length} catalog issues`).toEqual([]);
  });

  it('preserves accepted input syntax in localized instructions', () => {
    const literalPatterns = new Map<string, RegExp>([
      ['models.previewDecoderHint', /\btiny_autoencoder_previews\b/g],
      ['users.singleUserWork.returnLater', /invoke-usermod --email <your email> --return-to-single-user/g],
      ['widgets.generate.dynamicPrompts.deleteWildcardBody', /__\{\{name\}\}__/g],
      ['widgets.generate.dynamicPrompts.disabledHelp', /__wildcards__|#/g],
      ['widgets.generate.dynamicPrompts.enabledHelp', /\{a\|b\}|__wildcards__|#/g],
      ['widgets.generate.promptTemplates.importHelp', /\b(?:name|prompt|negative_prompt)\b/g],
      ['widgets.gallery.searchHelpRelative', /\([dwm]\)/g],
      ['widgets.gallery.exportProjectFromBoard', /\.invk\b/g],
      ['whatsNew.highlights.projects.description', /\.invk\b/g],
    ]);
    for (const key of catalogKeys) {
      if (readCatalogString(key)?.includes('{prompt}')) {
        literalPatterns.set(key, /(?<!\{)\{prompt\}(?!\})/g);
      }
    }

    const contracts = [...literalPatterns].map(([key, pattern]) => {
      const expected = readCatalogString(key)?.match(pattern)?.sort();
      expect(expected?.length, key).toBeGreaterThan(0);
      return { key, pattern, expected };
    });
    for (const [language, catalog] of catalogs) {
      if (language === 'en') {
        continue;
      }
      for (const { key, pattern, expected } of contracts) {
        const localized = readCatalogString(key, catalog);
        if (localized !== undefined) {
          expect.soft(localized.match(pattern)?.sort(), `${language}.json: ${key}`).toEqual(expected);
        }
      }
    }
  });
});
