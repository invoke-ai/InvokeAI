import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

import { blobId, markTranslations, statusProblems, translationStatus } from './translation-status.mjs';

const docsRoot = fileURLToPath(new URL('../../', import.meta.url));

const page = 'src/content/docs/Users Guide/gallery.mdx';
const home = 'src/content/docs/index.mdx';
const messages = 'src/content/i18n/en.json';

describe('translation status', () => {
  let root = '';

  /** @param {string} file a path from the docs package directory */
  const write = (file, content) => {
    mkdirSync(path.dirname(path.join(root, file)), { recursive: true });
    writeFileSync(path.join(root, file), content);
  };
  const read = (file) => readFileSync(path.join(root, file), 'utf8');
  const staleFiles = () => translationStatus(root).stale.map(({ file }) => file);

  beforeEach(() => {
    root = mkdtempSync(path.join(tmpdir(), 'translation-status-'));
    write(home, '---\ntitle: Home\n---\n');
    write(page, '---\ntitle: Gallery\n---\n\n## Boards\n');
    write('src/content/docs/development/setup.mdx', '---\ntitle: Setup\n---\n');
    write(messages, '{ "nav.siteNavLabel": "Main" }');
    for (const locale of ['de', 'es', 'hi']) {
      write(`src/content/docs/${locale}/index.mdx`, read(home));
      write(`src/content/docs/${locale}/Users Guide/gallery.mdx`, read(page));
      write(`src/content/i18n/${locale}.json`, read(messages));
    }
    write('translation-status.json', '{}\n');
  });

  afterEach(() => rmSync(root, { recursive: true, force: true }));

  it("passes the docs' record as it is", () => {
    assert.deepEqual(statusProblems(docsRoot), []);
  });

  it("identifies English text by its Git blob id, whatever the checkout's line endings", () => {
    // `printf 'hello\n' | git hash-object --stdin`
    assert.equal(blobId('hello\n'), 'ce013625030ba8dba906f756967f9e9ca394464a');
    assert.equal(blobId('hello\r\n'), 'ce013625030ba8dba906f756967f9e9ca394464a');
  });

  it('reports every translation without a record as stale, and nothing as missing', () => {
    const { missing, stale, orphaned } = translationStatus(root);
    assert.deepEqual({ missing, orphaned }, { missing: [], orphaned: [] });
    assert.equal(stale.length, 9);
    assert.deepEqual(stale[0], {
      locale: 'de',
      source: page,
      file: 'src/content/docs/de/Users Guide/gallery.mdx',
      recorded: undefined,
      current: blobId(read(page)),
    });
  });

  it("marks a locale's translations, in a sorted record that changes one line per file", () => {
    const { marked } = markTranslations(root, 'de', []);
    assert.equal(marked.length, 3);
    assert.equal(
      read('translation-status.json'),
      `{
  "de": {
    "src/content/docs/Users Guide/gallery.mdx": "${blobId(read(page))}",
    "src/content/docs/index.mdx": "${blobId(read(home))}",
    "src/content/i18n/en.json": "${blobId(read(messages))}"
  }
}
`
    );
    assert.ok(staleFiles().every((file) => !file.includes('/de/') && !file.endsWith('de.json')));
  });

  it('reports a marked translation as stale once its English file changes, until it is marked again', () => {
    markTranslations(root, 'all', []);
    assert.deepEqual(staleFiles(), []);
    const before = blobId(read(page));
    write(page, '---\ntitle: Gallery\n---\n\n## Boards and folders\n');

    const { stale } = translationStatus(root);
    assert.deepEqual(
      stale.map(({ file, recorded, current }) => ({ file, recorded, current })),
      ['de', 'es', 'hi'].map((locale) => ({
        file: `src/content/docs/${locale}/Users Guide/gallery.mdx`,
        recorded: before,
        current: blobId(read(page)),
      }))
    );

    // A translation's path marks that translation; an English file's path marks it in every target locale.
    markTranslations(root, 'de', ['src/content/docs/de/Users Guide/gallery.mdx']);
    assert.deepEqual(staleFiles(), [
      'src/content/docs/es/Users Guide/gallery.mdx',
      'src/content/docs/hi/Users Guide/gallery.mdx',
    ]);
    markTranslations(root, 'all', [page]);
    assert.deepEqual(staleFiles(), []);
  });

  it('marks UI strings by either file', () => {
    markTranslations(root, 'es', ['src/content/i18n/es.json']);
    markTranslations(root, 'hi', [messages]);
    assert.deepEqual(Object.keys(JSON.parse(read('translation-status.json'))), ['es', 'hi']);
  });

  it('refuses to mark what is not an existing translation of the locale, and writes nothing', () => {
    rmSync(path.join(root, 'src/content/docs/hi/index.mdx'));
    const attempts = [
      ['fr', [], /"fr" is not a translated locale or "all"/],
      ['de', ['src/content/docs/es/index.mdx'], /src\/content\/docs\/es\/index\.mdx is not a de translation/],
      ['de', ['src/content/docs/development/setup.mdx'], /is not a translation, or English file, that the locales/],
      ['all', [home], /src\/content\/docs\/hi\/index\.mdx does not exist yet/],
    ];
    for (const [target, paths, message] of attempts) {
      assert.throws(() => markTranslations(root, target, paths), message);
    }
    assert.equal(read('translation-status.json'), '{}\n');
  });

  it('fails records for files that no longer exist, which marking drops', () => {
    markTranslations(root, 'all', []);
    rmSync(path.join(root, page));
    rmSync(path.join(root, 'src/content/docs/es/index.mdx'));
    assert.deepEqual(statusProblems(root), [
      `translation-status.json: "de" records ${page}, but ${page} no longer exists. Remove the entry; marking any ` +
        'translation (`pnpm check-translations --mark`) drops it too.',
      `translation-status.json: "es" records ${page}, but ${page} no longer exists. Remove the entry; marking any ` +
        'translation (`pnpm check-translations --mark`) drops it too.',
      `translation-status.json: "es" records ${home}, but src/content/docs/es/index.mdx no longer exists. Remove the ` +
        'entry; marking any translation (`pnpm check-translations --mark`) drops it too.',
      `translation-status.json: "hi" records ${page}, but ${page} no longer exists. Remove the entry; marking any ` +
        'translation (`pnpm check-translations --mark`) drops it too.',
    ]);
    assert.equal(translationStatus(root).orphaned.length, 4);

    assert.equal(markTranslations(root, 'de', [home]).dropped, 4);
    assert.deepEqual(statusProblems(root), []);
  });

  it('fails a malformed record', () => {
    write('translation-status.json', '{ "fr": {} }');
    assert.deepEqual(statusProblems(root), ['translation-status.json: "fr" is not a translated locale.']);
    write('translation-status.json', `{ "de": { "${home}": "abc" } }`);
    assert.deepEqual(statusProblems(root), [`translation-status.json: "de" › "${home}" is not a Git blob id.`]);
  });
});
