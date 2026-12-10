// Checks on the translations: pages under `src/content/docs/<locale>/` and UI strings in
// `src/content/i18n/<locale>.json`. Every locale translates every English page in `TRANSLATED_DOCS`
// (`src/config/locales.mjs`) and every string in `en.json`. Translated MDX is compiled into the site like any page,
// Markdown pages pass raw HTML through, and Starlight renders the hero and card titles as HTML, so a translation may
// change words but not code, markup or destinations. Pages are parsed as the build parses them and compared with their
// English source. README.md explains what a reviewer still has to read.

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { isDeepStrictEqual } from 'node:util';

import { parseFrontmatter } from '@astrojs/markdown-remark';
import { createProcessor } from '@mdx-js/mdx';

import { locales, TRANSLATED_DOCS, translatedLocales } from '../config/locales.mjs';
import { PLACEHOLDER, PLURAL_SUFFIX, parseTags } from './i18n.mjs';

/**
 * A remark plugin from the copy `owner` (a package the build uses) depends on, so these checks parse with the plugins
 * the build parses with.
 * @param {string} name
 * @param {string} owner
 */
const loadBuildPlugin = async (name, owner) => {
  try {
    return (await import(pathToFileURL(createRequire(import.meta.resolve(owner)).resolve(name)).href)).default;
  } catch (error) {
    throw new Error(`translation-checks.mjs parses pages with ${owner}'s ${name}, which it could not load.`, {
      cause: error,
    });
  }
};

// The syntax extensions of the build's Markdown and MDX pipelines, in its order: Astro's GitHub Flavored Markdown
// (autolinked URLs, footnotes, tables), then Starlight's directives (`:::note` asides). The build's other remark
// plugins, ours included, only transform the tree.
const remarkPlugins = [
  await loadBuildPlugin('remark-gfm', '@astrojs/markdown-remark'),
  await loadBuildPlugin('remark-directive', '@astrojs/starlight/schema'),
];
const processors = {
  md: createProcessor({ format: 'md', remarkPlugins }),
  mdx: createProcessor({ format: 'mdx', remarkPlugins }),
};

export const DOCS = 'src/content/docs';
export const I18N = 'src/content/i18n';
export const ENGLISH_MESSAGES = `${I18N}/en.json`;

/**
 * The English directories in `src/content/docs/`. Anything else there must be a configured locale, so a locale
 * directory that `locales.mjs` lacks fails here rather than becoming English pages under its prefix. A new docs tree
 * goes here, and into `TRANSLATED_DOCS` in `src/config/locales.mjs` too if it is translated.
 */
const ENGLISH_TREES = [
  'assets',
  'configuration',
  'contributing',
  'development',
  'start-here',
  'troubleshooting',
  'Users Guide',
];

/** The page extensions Starlight's docs loader reads. */
const PAGE_EXTENSION = /\.(md|mdx|markdown|mdown|mkdn|mkd|mdwn)$/;

/** Component attributes that hold prose, which translations may change. Starlight renders card titles as HTML. */
const PROSE_ATTRIBUTES = new Set(['alt', 'aria-label', 'description', 'label', 'title']);

/**
 * Frontmatter that holds prose. `lastUpdated` is the page's own date, so a translation's typo fix can update it alone.
 * Every other value is copied from English; the hero renders as HTML.
 */
const PROSE_FRONTMATTER = /^(title|description|hero\.title|hero\.tagline|sidebar\.label|hero\.actions\.\d+\.text)$/;

/** What UI strings never contain. They render as text, but a tag such as `<link>` wraps a real link. */
const UNSAFE_MESSAGE_PATTERNS = [
  { label: '<script>', pattern: /<script\b/i },
  { label: 'an on… event handler attribute', pattern: /\bon[a-z]+\s*=/i },
  { label: 'a javascript: URL', pattern: /javascript\s*:/i },
];

/**
 * Every problem with the translations under `root`, a docs package directory, as messages that name the file (and
 * the key, element or value) to fix. Empty when every translation exists and is safe to build.
 * @param {string} root
 * @returns {string[]}
 */
export const checkTranslations = (root) => [
  ...checkLocaleDirectories(root),
  ...translatedLocales.flatMap((locale) => checkPages(root, locale)),
  ...translatedLocales.flatMap((locale) => checkMessages(root, locale)),
  ...missingTranslations(root).map(({ file, source, key }) =>
    key
      ? `${file}: "${key}" is missing. Translate it from ${source} (README.md, "Translations").`
      : `${file}: missing. Translate ${source} into it (README.md, "Translations").`
  ),
];

/**
 * The English pages every locale translates, as paths relative to `src/content/docs/`, sorted.
 * @param {string} root
 * @returns {string[]}
 */
export const translatedPages = (root) =>
  TRANSLATED_DOCS.flatMap((entry) => {
    const entryPath = path.join(root, DOCS, entry);
    if (!existsSync(entryPath)) return [];
    if (!statSync(entryPath).isDirectory()) return [entry];
    return readdirSync(entryPath, { recursive: true, withFileTypes: true })
      // Starlight's docs loader skips `_`-prefixed files, such as partials.
      .filter((file) => file.isFile() && PAGE_EXTENSION.test(file.name) && !file.name.startsWith('_'))
      .map((file) => toPosix(path.relative(path.join(root, DOCS), path.join(file.parentPath, file.name))));
  }).sort();

/** @param {string} page a path relative to `src/content/docs/` */
const isTranslatedPage = (page) => TRANSLATED_DOCS.some((entry) => page === entry || page.startsWith(`${entry}/`));

/** @param {string} filePath */
const toPosix = (filePath) => filePath.split(path.sep).join('/');

/**
 * The translations each locale lacks: pages, its UI strings file, and strings in that file. `file` is the
 * translation's path from the docs package directory, `source` the English file's, and `key` a missing string's key.
 * @param {string} root
 * @returns {{ locale: string, file: string, source: string, key?: string }[]}
 */
export const missingTranslations = (root) => {
  const pages = translatedPages(root);
  return translatedLocales.flatMap((locale) => [
    ...pages
      .filter((page) => !existsSync(path.join(root, DOCS, locale, page)))
      .map((page) => ({ locale, file: `${DOCS}/${locale}/${page}`, source: `${DOCS}/${page}` })),
    ...missingMessages(root, locale),
  ]);
};

/**
 * @param {string} root
 * @param {string} locale
 */
const missingMessages = (root, locale) => {
  const file = `${I18N}/${locale}.json`;
  /** @param {string} [key] */
  const missing = (key) => ({ locale, file, source: ENGLISH_MESSAGES, ...(key && { key }) });
  if (!existsSync(path.join(root, file))) return [missing()];
  const messages = readMessages(root, file);
  if (typeof messages === 'string') return [];
  const english = JSON.parse(readFileSync(path.join(root, ENGLISH_MESSAGES), 'utf8'));
  // A message that is plural in English needs every plural form the locale's language uses, which may differ from
  // English's (Spanish adds `_many`), so that no count falls back to English.
  const categories = new Intl.PluralRules(locales[locale].lang).resolvedOptions().pluralCategories;
  const keys = new Set(
    Object.keys(english).flatMap((key) =>
      PLURAL_SUFFIX.test(key) ? categories.map((category) => key.replace(PLURAL_SUFFIX, `_${category}`)) : [key]
    )
  );
  return [...keys].filter((key) => !Object.hasOwn(messages, key)).map((key) => missing(key));
};

/**
 * A locale's UI strings, or what is wrong with its file.
 * @param {string} root
 * @param {string} file
 * @returns {Record<string, unknown> | string}
 */
const readMessages = (root, file) => {
  let messages;
  try {
    messages = JSON.parse(readFileSync(path.join(root, file), 'utf8'));
  } catch (error) {
    return `not valid JSON (${firstLine(error)}).`;
  }
  return typeof messages === 'object' && messages !== null && !Array.isArray(messages)
    ? messages
    : 'not a JSON object of messages.';
};

/** @param {string} root */
const checkLocaleDirectories = (root) => {
  const problems = [];
  for (const entry of readdirSync(path.join(root, DOCS), { withFileTypes: true })) {
    if (!entry.isDirectory() || ENGLISH_TREES.includes(entry.name) || translatedLocales.includes(entry.name)) continue;
    problems.push(
      `${DOCS}/${entry.name}/: neither a configured locale nor an English docs tree. For a new locale, add it to ` +
        `src/config/locales.mjs (README.md, "Adding a locale"). For a new English tree, add it to ENGLISH_TREES in ` +
        `src/lib/translation-checks.mjs, and to TRANSLATED_DOCS in src/config/locales.mjs if it is translated.`
    );
  }
  const messageFiles = ['en.json', ...translatedLocales.map((locale) => `${locale}.json`)];
  for (const name of readdirSync(path.join(root, I18N))) {
    if (!messageFiles.includes(name)) {
      problems.push(`${I18N}/${name}: not en.json or a configured locale's file (${messageFiles.join(', ')}).`);
    }
  }
  return problems;
};

/**
 * @param {string} root
 * @param {string} locale
 */
const checkPages = (root, locale) => {
  const localeDirectory = path.join(root, DOCS, locale);
  if (!existsSync(localeDirectory)) return [];
  return readdirSync(localeDirectory, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile())
    .flatMap((entry) => {
      const filePath = path.join(entry.parentPath, entry.name);
      const relative = toPosix(path.relative(localeDirectory, filePath));
      const file = `${DOCS}/${locale}/${relative}`;
      // A translated page's relative imports and images fall back to the English page's files unless the locale
      // ships its own (plugins/remark-localize-assets.mjs), so any other file here would replace an English one.
      if (!PAGE_EXTENSION.test(entry.name)) return [`${file}: not a page. Only translated pages go here.`];
      const sourcePath = path.join(root, DOCS, relative);
      if (!existsSync(sourcePath)) return [`${file}: no English page at ${DOCS}/${relative}.`];
      if (!isTranslatedPage(relative)) {
        return [
          `${file}: ${DOCS}/${relative} stays English (TRANSLATED_DOCS in src/config/locales.mjs). Remove the file.`,
        ];
      }
      const format = relative.endsWith('.mdx') ? 'mdx' : 'md';
      return comparePage(readFileSync(sourcePath, 'utf8'), readFileSync(filePath, 'utf8'), format).map(
        (problem) => `${file}: ${problem}`
      );
    });
};

/**
 * What a translated page adds beyond its English source.
 * @param {string} english
 * @param {string} translated
 * @param {'md' | 'mdx'} format
 * @returns {string[]}
 */
const comparePage = (english, translated, format) => {
  let source;
  let page;
  try {
    source = inventory(english, format);
  } catch (error) {
    return [`its English page cannot be parsed: ${firstLine(error)}`];
  }
  try {
    page = inventory(translated, format);
  } catch (error) {
    return [`cannot be parsed: ${firstLine(error)}`];
  }

  const problems = [...frontmatterProblems(source.frontmatter, page.frontmatter, [])];
  if (page.headings.join(' ') !== source.headings.join(' ')) {
    problems.push(
      `has the headings ${page.headings.join(' ') || '(none)'}, but the English page has ` +
        `${source.headings.join(' ') || '(none)'}. Keep the English page's headings in the same order and depth, ` +
        'since they keep its heading ids (plugins/rehype-english-heading-ids.mjs).'
    );
  }
  for (const value of extra(page.esm, source.esm)) {
    problems.push(`adds the import or export code ${show(value)}. Keep import and export lines as in English.`);
  }
  for (const value of extra(source.esm, page.esm)) {
    problems.push(`lacks the English page's ${show(value)}. Keep import and export lines as in English.`);
  }
  for (const value of extra(page.expressions, source.expressions)) {
    problems.push(`adds the expression ${show(value)}, which the English page does not have.`);
  }
  for (const name of page.elements) {
    if (!source.elements.has(name)) problems.push(`adds ${show(name)}, which the English page does not use.`);
  }
  for (const value of page.attributes) {
    if (!source.attributes.has(value)) problems.push(`adds ${show(value)}, which the English page does not have.`);
  }
  for (const { attribute, value } of page.proseAttributes) {
    if (!source.attributes.has(attribute)) {
      problems.push(`adds ${show(attribute)}, which the English page does not have.`);
    } else if (value.includes('<')) {
      problems.push(`${show(attribute)} contains "<". Attributes take no markup, and card titles render as HTML.`);
    }
  }
  for (const url of page.urls) {
    if (!source.urls.has(url)) problems.push(`links to ${show(url)}, which the English page does not.`);
  }
  for (const html of page.html) {
    if (!source.html.has(html)) problems.push(`adds the HTML ${show(html)}, which the English page does not have.`);
  }
  return [...new Set(problems)];
};

/**
 * The code, markup and destinations of a page, from the syntax tree the build parses: frontmatter, ESM, expressions
 * (comments aside), JSX elements and container directives with their attributes, link and image URLs, raw HTML, and
 * the depths of its Markdown headings.
 * @param {string} text
 * @param {'md' | 'mdx'} format
 */
const inventory = (text, format) => {
  const { frontmatter, content } = parseFrontmatter(text.replace(/\r\n?/g, '\n'), {
    frontmatter: 'empty-with-spaces',
  });
  const result = {
    frontmatter,
    esm: [],
    expressions: [],
    elements: new Set(),
    /** Non-prose attributes, with their values: `<a href="/x/">`. */
    attributes: new Set(),
    /** @type {{ attribute: string, value: string }[]} */
    proseAttributes: [],
    urls: new Set(),
    html: new Set(),
    /** Each Markdown heading's depth, in order: `h2`. */
    headings: [],
  };
  let hasFootnotes = false;
  walk(processors[format].parse(content), (node) => {
    switch (node.type) {
      case 'mdxjsEsm':
        result.esm.push(...node.value.split('\n').flatMap((line) => line.trim() || []));
        break;
      case 'mdxFlowExpression':
      case 'mdxTextExpression':
        // `{/* … */}` compiles to nothing, so translators may translate comments.
        if (node.data?.estree?.body.length !== 0) result.expressions.push(`{${node.value}}`);
        break;
      case 'mdxJsxFlowElement':
      case 'mdxJsxTextElement': {
        const element = node.name ?? '';
        result.elements.add(`<${element}>`);
        for (const attribute of node.attributes) {
          if (attribute.type === 'mdxJsxExpressionAttribute') {
            result.expressions.push(`<${element} {${attribute.value}}>`);
          } else if (typeof attribute.value === 'object' && attribute.value !== null) {
            result.expressions.push(`<${element} ${attribute.name}={${attribute.value.value}}>`);
          } else if (PROSE_ATTRIBUTES.has(attribute.name) && typeof attribute.value === 'string') {
            result.attributes.add(`<${element} ${attribute.name}>`);
            result.proseAttributes.push({ attribute: `<${element} ${attribute.name}>`, value: attribute.value });
          } else {
            result.attributes.add(`<${element} ${attribute.name}=${JSON.stringify(attribute.value)}>`);
          }
        }
        break;
      }
      case 'link':
      case 'image':
      case 'definition':
        result.urls.add(node.url);
        break;
      case 'heading':
        result.headings.push(`h${node.depth}`);
        break;
      case 'footnoteDefinition':
        hasFootnotes = true;
        break;
      case 'html':
        result.html.add(node.value);
        break;
      // Starlight turns `:::note`-style containers into asides and other containers into plain `<div>`s. It restores
      // text and leaf directives, which prose such as "10:30" makes, to plain text, so only containers count.
      case 'containerDirective':
        result.elements.add(`:::${node.name}`);
        for (const [name, value] of Object.entries(node.attributes ?? {})) {
          result.attributes.add(`:::${node.name}{${name}=${JSON.stringify(value)}}`);
        }
        break;
    }
  });
  // GitHub Flavored Markdown renders footnotes under an `<h2>` at the end, which the heading-id plugin counts too.
  if (hasFootnotes) result.headings.push('h2');
  return result;
};

/**
 * @param {{ type: string, children?: unknown[] }} node
 * @param {(node: any) => void} visit
 */
const walk = (node, visit) => {
  visit(node);
  for (const child of node.children ?? []) walk(child, visit);
};

/**
 * Where translated frontmatter departs from English: only prose may differ, and it takes no markup.
 * @param {unknown} english
 * @param {unknown} translated
 * @param {string[]} keyPath
 * @returns {string[]}
 */
const frontmatterProblems = (english, translated, keyPath) => {
  const key = keyPath.join('.');
  if (key === 'lastUpdated') return [];
  if (translated !== undefined && english === undefined) {
    return [`frontmatter \`${key}\` is not in the English page.`];
  }
  if (PROSE_FRONTMATTER.test(key)) {
    if (translated === undefined) return [];
    if (typeof translated !== 'string') return [`frontmatter \`${key}\` is not text.`];
    return translated.includes('<') ? [`frontmatter \`${key}\` contains "<". Frontmatter takes no markup.`] : [];
  }
  const isContainer = (value) => typeof value === 'object' && value !== null && !(value instanceof Date);
  if (isContainer(english) && isContainer(translated) && Array.isArray(english) === Array.isArray(translated)) {
    const keys = new Set([...Object.keys(english), ...Object.keys(translated)]);
    return [...keys].flatMap((child) => frontmatterProblems(english[child], translated[child], [...keyPath, child]));
  }
  return isDeepStrictEqual(english, translated)
    ? []
    : [`frontmatter \`${key}\` differs from the English page. Only titles, descriptions and labels are translated.`];
};

/** The items of `list` beyond their count in `allowed`. */
const extra = (list, allowed) => {
  const remaining = new Map();
  for (const item of allowed) remaining.set(item, (remaining.get(item) ?? 0) + 1);
  return list.filter((item) => {
    const count = remaining.get(item) ?? 0;
    remaining.set(item, count - 1);
    return count <= 0;
  });
};

/** @param {string} value */
const show = (value) => `\`${value.length > 100 ? `${value.slice(0, 99)}…` : value}\``;

/** @param {unknown} error */
const firstLine = (error) => String(error instanceof Error ? error.message : error).split('\n')[0];

/**
 * @param {string} root
 * @param {string} locale
 */
const checkMessages = (root, locale) => {
  const file = `${I18N}/${locale}.json`;
  if (!existsSync(path.join(root, file))) return [];
  const english = JSON.parse(readFileSync(path.join(root, ENGLISH_MESSAGES), 'utf8'));
  const messages = readMessages(root, file);
  if (typeof messages === 'string') return [`${file}: ${messages}`];
  return Object.entries(messages).flatMap(([key, message]) =>
    compareMessage(english, key, message).map((problem) => `${file}: "${key}" ${problem}`)
  );
};

/**
 * What is wrong with one translated message, given all of `en.json`.
 * @param {Record<string, string>} english
 * @param {string} key
 * @param {unknown} message
 * @returns {string[]}
 */
const compareMessage = (english, key, message) => {
  if (typeof message !== 'string') return ['is not a string.'];

  // A plural form may be one English lacks (`_few`, `_many`), and may leave out `{{count}}` or a tag, as in "one
  // result"; it may use only what some English form of the message does.
  const base = key.replace(PLURAL_SUFFIX, '');
  const pluralSources = PLURAL_SUFFIX.test(key)
    ? Object.keys(english)
        .filter((englishKey) => PLURAL_SUFFIX.test(englishKey) && englishKey.replace(PLURAL_SUFFIX, '') === base)
        .map((englishKey) => english[englishKey])
    : [];
  const isPluralForm = pluralSources.length > 0;
  const sources = isPluralForm ? pluralSources : Object.hasOwn(english, key) ? [english[key]] : [];
  if (sources.length === 0) return ['is not in en.json. Remove it, or add the English string first.'];

  const problems = [];
  for (const { label, pattern } of UNSAFE_MESSAGE_PATTERNS) {
    if (pattern.test(message)) problems.push(`contains ${label}.`);
  }

  const compare = (noun, translatedNames, englishNames) => {
    const added = [...translatedNames].filter((name) => !englishNames.has(name));
    const missing = isPluralForm ? [] : [...englishNames].filter((name) => !translatedNames.has(name));
    if (added.length > 0) problems.push(`has ${noun} English does not: ${added.join(', ')}.`);
    if (missing.length > 0) problems.push(`is missing ${noun}: ${missing.join(', ')}.`);
  };
  const placeholders = (text) => new Set([...text.matchAll(PLACEHOLDER)].map((match) => `{{${match[1]}}}`));
  const tags = (text) => new Set(parseTags(text).flatMap((part) => ('tag' in part ? [`<${part.tag}>`] : [])));
  compare('placeholders', placeholders(message), new Set(sources.flatMap((text) => [...placeholders(text)])));
  compare('tags', tags(message), new Set(sources.flatMap((text) => [...tags(text)])));
  return problems;
};
