import { readFile } from 'node:fs/promises';
import path from 'node:path';

import { parseFrontmatter } from '@astrojs/markdown-remark';

import { translatedLocales } from '../src/config/locales.mjs';

/**
 * Gives a translated page's headings the ids of its English page's headings, by position: a translation keeps the
 * English page's headings in the same order and depth (`src/lib/translation-checks.mjs` enforces it). English
 * `#fragment` links then work on every locale's route, which `src/lib/locale-links.mjs` moves them to, and
 * starlight-links-validator, which checks a link's fragment against the ids of the page it points to, accepts them.
 *
 * The English ids are the ones the build gives the English page: its source runs through this same processor, once per
 * build and source text, and Astro's `rehypeHeadingIds` records them in `file.data.astro.headings`. That run repeats
 * the English page's side effects with the same data, such as starlight-links-validator recording its ids and links.
 * This plugin must run before Starlight's and Astro's `rehypeHeadingIds`, which keep an id that is already set, and
 * before starlight-links-validator collects ids; all three come after the site's own rehype plugins.
 *
 * @param {{ docsDir: string }} options
 */
export function rehypeEnglishHeadingIds({ docsDir }) {
  const processor = this;
  /**
   * English headings by source path, recomputed when its text has changed. The dev server does not re-render a
   * translation when only its English page changes, so a translation shows new English ids after a restart.
   */
  const englishHeadings = new Map();

  /** @param {string} sourcePath */
  const headingsOf = async (sourcePath) => {
    const text = await readFile(sourcePath, 'utf8').catch(() => undefined);
    if (text === undefined) return undefined;
    const cached = englishHeadings.get(sourcePath);
    if (cached?.text === text) return cached.headings;
    const headings = collectHeadings(processor, sourcePath, text);
    englishHeadings.set(sourcePath, { text, headings });
    return headings;
  };

  return async (tree, file) => {
    const filePath = file.history[0];
    if (!filePath) return;
    const [locale, ...sourceSegments] = path.relative(docsDir, filePath).split(path.sep);
    if (!translatedLocales.includes(locale) || sourceSegments.length === 0) return;

    const sourcePath = path.join(docsDir, ...sourceSegments);
    const english = await headingsOf(sourcePath);
    const shown = (pagePath) => path.relative(process.cwd(), pagePath);
    if (!english) throw new Error(`${shown(filePath)} has no English page at ${shown(sourcePath)}.`);

    const headings = [];
    walk(tree, (node) => {
      const depth = headingDepth(node);
      if (depth !== undefined) headings.push({ node, depth });
    });
    const outline = (list) => list.map(({ depth }) => `h${depth}`).join(' ') || 'none';
    if (headings.length !== english.length || headings.some(({ depth }, index) => depth !== english[index].depth)) {
      throw new Error(
        `${shown(filePath)} has the headings ${outline(headings)}, but its English page ${shown(sourcePath)} has ` +
          `${outline(english)}. A translation keeps the English page's headings in the same order and depth, so ` +
          'they get its heading ids.'
      );
    }
    headings.forEach(({ node }, index) => {
      node.properties = { ...node.properties, id: english[index].slug };
    });
  };
}

/**
 * The headings the build gives the English page at `sourcePath`, from Astro's `rehypeHeadingIds`, which runs last.
 * Astro passes the processor the page without its frontmatter, and the frontmatter as data.
 * @param {import('unified').Processor} processor
 * @param {string} sourcePath
 * @param {string} text
 * @returns {Promise<{ depth: number, slug: string }[]>}
 */
const collectHeadings = (processor, sourcePath, text) => {
  const { frontmatter, content } = parseFrontmatter(text, { frontmatter: 'empty-with-spaces' });
  const source = { value: content, path: sourcePath, data: { astro: { frontmatter } } };
  return new Promise((resolve, reject) => {
    processor.run(processor.parse(source), source, (error, _tree, file) =>
      error ? reject(error) : resolve(file?.data.astro?.headings ?? [])
    );
  });
};

/**
 * A heading element's depth, as Astro's `rehypeHeadingIds` reads it from the tag name.
 * @param {any} node
 */
const headingDepth = (node) => {
  if (node.type !== 'element' || node.tagName[0] !== 'h') return undefined;
  const level = /h([0-6])/.exec(node.tagName)?.[1];
  return level === undefined ? undefined : Number(level);
};

/**
 * Visits every node in document order, as `rehypeHeadingIds` does.
 * @param {{ children?: unknown[] }} node
 * @param {(node: any) => void} visit
 */
function walk(node, visit) {
  visit(node);
  for (const child of node.children ?? []) walk(child, visit);
}
