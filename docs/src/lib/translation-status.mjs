// Which translations are up to date with their English source. `translation-status.json` records, per locale and
// English file, the English text its translation was last brought up to date with, as that text's Git blob id. A
// translation is stale when its English file has changed since (or it has no record): the docs still build, and
// `pnpm check-translations` reports it. README.md, "Translations", has the workflow.

import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

import { translatedLocales } from '../config/locales.mjs';
import { DOCS, ENGLISH_MESSAGES, I18N, missingTranslations, translatedPages } from './translation-checks.mjs';

export const STATUS_FILE = 'translation-status.json';

/**
 * The Git blob id of an English file's text, so `git diff <recorded id> <current id>` shows what changed in English
 * since a translation was marked. Line endings are normalized as Git stores these files.
 * @param {string} text
 */
export const blobId = (text) => {
  const content = Buffer.from(text.replace(/\r\n/g, '\n'), 'utf8');
  return createHash('sha1').update(`blob ${content.length}\0`).update(content).digest('hex');
};

/**
 * The English files each locale translates, from the docs package directory, with their translations' paths.
 * @param {string} root
 * @param {string} locale
 * @returns {{ source: string, file: string }[]}
 */
const translatedSources = (root, locale) => [
  ...translatedPages(root).map((page) => ({ source: `${DOCS}/${page}`, file: `${DOCS}/${locale}/${page}` })),
  { source: ENGLISH_MESSAGES, file: `${I18N}/${locale}.json` },
];

/**
 * The English file a translation, or English file, path names, and the locale of a translation. `undefined` when the
 * path is neither.
 * @param {string} file a path from the docs package directory
 * @returns {{ source: string, locale?: string } | undefined}
 */
const sourceOf = (file) => {
  const page = new RegExp(`^${DOCS}/([^/]+)/(.+)$`).exec(file);
  if (page && translatedLocales.includes(page[1])) return { source: `${DOCS}/${page[2]}`, locale: page[1] };
  const messages = new RegExp(`^${I18N}/([^/]+)\\.json$`).exec(file);
  if (messages && translatedLocales.includes(messages[1])) return { source: ENGLISH_MESSAGES, locale: messages[1] };
  return file.startsWith(`${DOCS}/`) || file === ENGLISH_MESSAGES ? { source: file } : undefined;
};

/**
 * The record, by locale and English file. Throws when the file is missing or malformed.
 * @param {string} root
 * @returns {Record<string, Record<string, string>>}
 */
export const readStatus = (root) => {
  const status = JSON.parse(readFileSync(path.join(root, STATUS_FILE), 'utf8'));
  const isObject = (value) => typeof value === 'object' && value !== null && !Array.isArray(value);
  if (!isObject(status)) throw new Error(`${STATUS_FILE}: not a JSON object of locales.`);
  for (const [locale, records] of Object.entries(status)) {
    if (!translatedLocales.includes(locale)) throw new Error(`${STATUS_FILE}: "${locale}" is not a translated locale.`);
    if (!isObject(records)) throw new Error(`${STATUS_FILE}: "${locale}" is not an object of English files.`);
    for (const [source, id] of Object.entries(records)) {
      if (typeof id !== 'string' || !/^[0-9a-f]{40}$/.test(id)) {
        throw new Error(`${STATUS_FILE}: "${locale}" › "${source}" is not a Git blob id.`);
      }
    }
  }
  return status;
};

/**
 * Sorted, two-space JSON with a final newline, so marking a translation changes one line.
 * @param {Record<string, Record<string, string>>} status
 */
export const formatStatus = (status) => {
  const sorted = (object) => Object.fromEntries(Object.keys(object).sort().map((key) => [key, object[key]]));
  const locales = Object.keys(status).sort();
  return `${JSON.stringify(Object.fromEntries(locales.map((locale) => [locale, sorted(status[locale])])), null, 2)}\n`;
};

/**
 * Records whose English file or translation no longer exists. They would claim a translation is current that is not
 * there, so `pnpm test` fails on them; `markTranslations` drops them.
 * @param {string} root
 * @param {Record<string, Record<string, string>>} status
 * @returns {{ locale: string, source: string, file: string }[]}
 */
const orphanedRecords = (root, status) =>
  Object.entries(status).flatMap(([locale, records]) => {
    const tracked = new Map(translatedSources(root, locale).map(({ source, file }) => [source, file]));
    return Object.keys(records)
      .filter((source) => !tracked.has(source) || !existsSync(path.join(root, tracked.get(source))))
      .map((source) => ({ locale, source, file: tracked.get(source) ?? source }));
  });

/**
 * Every translation's state: `missing` ones (from the translation checks), `stale` ones whose English file differs
 * from the record or that have no record, and `orphaned` records.
 * @param {string} root
 */
export const translationStatus = (root) => {
  const status = readStatus(root);
  const stale = translatedLocales.flatMap((locale) =>
    translatedSources(root, locale).flatMap(({ source, file }) => {
      if (!existsSync(path.join(root, file))) return [];
      const current = blobId(readFileSync(path.join(root, source), 'utf8'));
      const recorded = status[locale]?.[source];
      return recorded === current ? [] : [{ locale, source, file, recorded, current }];
    })
  );
  return { missing: missingTranslations(root), stale, orphaned: orphanedRecords(root, status) };
};

/**
 * Problems with the record that `pnpm test` fails on: a malformed file, and records for files that no longer exist.
 * A stale translation, or one without a record, is not a problem: English edits never wait for translations.
 * @param {string} root
 * @returns {string[]}
 */
export const statusProblems = (root) => {
  let status;
  try {
    status = readStatus(root);
  } catch (error) {
    return [error instanceof Error ? error.message : String(error)];
  }
  return orphanedRecords(root, status).map(
    ({ locale, source, file }) =>
      `${STATUS_FILE}: "${locale}" records ${source}, but ${existsSync(path.join(root, source)) ? file : source} ` +
      'no longer exists. Remove the entry; marking any translation (`pnpm check-translations --mark`) drops it too.'
  );
};

/**
 * Records the current English text for translations someone has brought up to date, and drops orphaned records.
 * `paths` name translations or English files, from the docs package directory; none marks every existing
 * translation of the locales.
 * @param {string} root
 * @param {string} target a translated locale, or `all`
 * @param {string[]} paths
 * @returns {{ marked: { locale: string, file: string }[], dropped: number }}
 */
export const markTranslations = (root, target, paths) => {
  if (target !== 'all' && !translatedLocales.includes(target)) {
    throw new Error(`"${target}" is not a translated locale or "all" (${translatedLocales.join(', ')}).`);
  }
  const targetLocales = target === 'all' ? translatedLocales : [target];
  const problems = [];
  /** @type {{ locale: string, source: string, file: string }[]} */
  const selected = [];
  for (const locale of targetLocales) {
    const sources = translatedSources(root, locale);
    if (paths.length === 0) {
      selected.push(...sources.filter(({ file }) => existsSync(path.join(root, file))).map((s) => ({ locale, ...s })));
      continue;
    }
    for (const filePath of paths) {
      const named = sourceOf(filePath);
      if (named?.locale && named.locale !== locale) {
        if (target !== 'all') problems.push(`${filePath} is not a ${target} translation.`);
        continue;
      }
      const entry = sources.find(({ source }) => source === named?.source);
      if (!entry) problems.push(`${filePath} is not a translation, or English file, that the locales translate.`);
      else if (!existsSync(path.join(root, entry.file))) problems.push(`${entry.file} does not exist yet.`);
      else selected.push({ locale, ...entry });
    }
  }
  if (problems.length > 0) throw new Error([...new Set(problems)].join('\n'));

  const status = readStatus(root);
  for (const { locale, source } of selected) {
    status[locale] ??= {};
    status[locale][source] = blobId(readFileSync(path.join(root, source), 'utf8'));
  }
  const orphaned = orphanedRecords(root, status);
  for (const { locale, source } of orphaned) delete status[locale][source];
  for (const locale of Object.keys(status)) if (Object.keys(status[locale]).length === 0) delete status[locale];
  writeFileSync(path.join(root, STATUS_FILE), formatStatus(status));
  return { marked: selected.map(({ locale, file }) => ({ locale, file })), dropped: orphaned.length };
};
