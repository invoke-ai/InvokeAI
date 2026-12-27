// Reports missing and stale translations, or with `--mark <locale|all> [paths…]` records that translations are up to
// date with their English files (src/lib/translation-status.mjs). A report only: `pnpm test` fails on missing
// translations and orphaned records, and a stale translation never fails anything. Exits non-zero only on a usage
// error or a malformed record.
import { appendFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { markTranslations, STATUS_FILE, translationStatus } from '../src/lib/translation-status.mjs';

const root = fileURLToPath(new URL('..', import.meta.url));
const args = process.argv.slice(2);

/** Groups `items` by locale and prints each group's lines under the locale. */
const printByLocale = (heading, items, line) => {
  if (items.length === 0) return;
  console.log(`\n${heading}`);
  for (const locale of [...new Set(items.map((item) => item.locale))]) {
    console.log(`  ${locale}`);
    for (const item of items.filter((entry) => entry.locale === locale)) console.log(`    ${line(item)}`);
  }
};

/** @param {string} value a workflow command's message, escaped as GitHub requires */
const escapeMessage = (value) => value.replace(/%/g, '%25').replace(/\r/g, '%0D').replace(/\n/g, '%0A');

if (args[0] === '--mark') {
  const [, target, ...paths] = args;
  if (!target) {
    console.error('Usage: pnpm check-translations --mark <locale|all> [translation or English file paths…]');
    process.exit(1);
  }
  // pnpm runs scripts in the package directory; paths are relative to where the command was typed.
  const cwd = process.env.INIT_CWD ?? process.cwd();
  const files = paths.map((file) => path.relative(root, path.resolve(cwd, file)).split(path.sep).join('/'));
  try {
    const { marked, dropped } = markTranslations(root, target, files);
    for (const { locale, file } of marked) console.log(`Marked ${locale}: ${file}`);
    if (dropped > 0) console.log(`Dropped ${dropped} record(s) for files that no longer exist.`);
    console.log(`Updated ${STATUS_FILE}.`);
  } catch (error) {
    console.error(error instanceof Error ? error.message : error);
    process.exit(1);
  }
  process.exit(0);
}

if (args.length > 0) {
  console.error('Usage: pnpm check-translations [--mark <locale|all> [paths…]]');
  process.exit(1);
}

let status;
try {
  status = translationStatus(root);
} catch (error) {
  console.error(error instanceof Error ? error.message : error);
  process.exit(1);
}
const { missing, stale, orphaned } = status;

printByLocale('Missing translations (translate them; the checks fail until they exist):', missing, (item) =>
  item.key ? `${item.file}: "${item.key}" (English: ${item.source})` : `${item.file} (English: ${item.source})`
);
printByLocale(
  'Stale translations (update them from English, then mark them; see README.md, "Translations"):',
  stale,
  ({ file, source, recorded, current }) =>
    recorded
      ? `${file} (English: ${source}; changes: git diff ${recorded.slice(0, 12)} ${current.slice(0, 12)})`
      : `${file} (English: ${source}; never marked)`
);
printByLocale(`Records in ${STATUS_FILE} for files that no longer exist (remove them):`, orphaned, (item) =>
  item.file === item.source ? item.source : `${item.source} (translation: ${item.file})`
);

const total = { missing: missing.length, stale: stale.length, orphaned: orphaned.length };
const summary = `${total.missing} missing, ${total.stale} stale, ${total.orphaned} orphaned record(s).`;
console.log(`\n${summary}`);

// GitHub shows only the first few annotations of a step, so a run gets one, and the job summary lists every stale
// translation.
if (process.env.GITHUB_ACTIONS === 'true' && stale.length > 0) {
  console.log(`::warning title=Stale translations::${escapeMessage(`${summary} See the job summary for the list.`)}`);
  if (process.env.GITHUB_STEP_SUMMARY) {
    const rows = stale.map(
      ({ locale, file, source, recorded }) =>
        `| ${locale} | \`${file}\` | \`${source}\` | ${recorded ? 'English changed since marked' : 'never marked'} |`
    );
    const table = ['| Locale | Translation | English | Why |', '| --- | --- | --- | --- |', ...rows];
    appendFileSync(process.env.GITHUB_STEP_SUMMARY, ['## Stale translations', '', ...table, ''].join('\n'));
  }
}
