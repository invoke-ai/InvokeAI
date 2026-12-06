import { existsSync, readdirSync, readFileSync } from 'node:fs';

import { translatedLocales } from '../src/config/locales.mjs';
import { createRedirects } from '../src/config/redirects.ts';

const deployTarget = process.env.DEPLOY_TARGET ?? 'custom';
const base = deployTarget === 'ghpages' ? '/InvokeAI' : '';
const site = deployTarget === 'ghpages' ? 'https://invoke-ai.github.io' : 'https://v7.invoke.ai';
const withBase = (path) => `${base}${path}`;

/** @param {string} file a path inside dist */
const readDist = (file) => readFileSync(new URL(`../dist/${file}`, import.meta.url), 'utf8');

const expectations = [
  {
    file: 'index.html',
    includes: [
      `href="${withBase('/_astro/')}`,
      `src="${withBase('/_astro/')}`,
      `href="${withBase('/start-here/installation/')}`,
      // Header links: logo and version menu, main navigation, download.
      `href="${withBase('/')}"`,
      `href="${withBase('/showcase/')}"`,
      `href="${withBase('/download/')}`,
    ],
    excludes: deployTarget === 'custom' ? ['href="/InvokeAI/', 'src="/InvokeAI/'] : ['href="/_astro/', 'src="/_astro/'],
  },
  {
    file: 'contributing/index.html',
    includes: [
      `href="${withBase('/contributing/new-contributor-guide/')}`,
      // The header's Docs link is current on every docs page.
      `href="${withBase('/start-here/installation/')}" aria-current="true"`,
    ],
    excludes: [
      deployTarget === 'custom'
        ? 'href="/InvokeAI/contributing/new-contributor-guide/"'
        : 'href="/contributing/new-contributor-guide/"',
      'newContributorChecklist.md',
    ],
  },
  {
    // A locale's fallback page: content and header links stay in the locale, except to root-only releases. Search
    // engines are pointed at the English page it shows.
    file: 'de/contributing/index.html',
    includes: [
      `href="${withBase('/de/contributing/new-contributor-guide/')}`,
      `href="${withBase('/de/start-here/installation/')}" aria-current="true"`,
      `href="${withBase('/releases/')}"`,
      `<link rel="canonical" href="${site}${withBase('/contributing/')}"/>`,
    ],
    excludes: [`href="${withBase('/contributing/new-contributor-guide/')}`],
  },
  {
    file: 'contributing/contribution_guides/newContributorChecklist/index.html',
    includes: [
      `Redirecting to: ${withBase('/contributing/new-contributor-guide')}`,
      `content="0;url=${withBase('/contributing/new-contributor-guide')}`,
      `href="${withBase('/contributing/new-contributor-guide')}`,
    ],
    excludes: deployTarget === 'custom'
      ? [
          'Redirecting to: /InvokeAI/contributing/new-contributor-guide',
          'content="0;url=/InvokeAI/contributing/new-contributor-guide',
          'href="/InvokeAI/contributing/new-contributor-guide',
        ]
      : [
          'Redirecting to: /contributing/new-contributor-guide',
          'content="0;url=/contributing/new-contributor-guide',
          'href="/contributing/new-contributor-guide',
        ],
  },
];

const errors = [];

for (const { file, includes = [], excludes = [] } of expectations) {
  const html = readDist(file);

  for (const expected of includes) {
    if (!html.includes(expected)) {
      errors.push(`${file} is missing ${expected}`);
    }
  }

  for (const unexpected of excludes) {
    if (html.includes(unexpected)) {
      errors.push(`${file} still contains ${unexpected}`);
    }
  }
}

// starlight-markdown serves each docs page's Markdown source, which the page's "Copy page" and "View as Markdown"
// actions point at.
const markdownPage = '/start-here/installation/';
const markdown = readDist(`${markdownPage.slice(1)}index.md`);
if (!markdown.startsWith('# ') || markdown.includes('<html')) {
  errors.push(`dist${markdownPage}index.md is not the page's Markdown source`);
}
// A translated page's actions use its own source. A locale's fallback page (contributing/ stays English) shows the
// English page, so its actions use the English source.
const fallbackPage = '/contributing/translations/';
for (const [page, source] of [
  [markdownPage, markdownPage],
  [`/de${markdownPage}`, `/de${markdownPage}`],
  [`/de${fallbackPage}`, fallbackPage],
]) {
  if (!readDist(`${page.slice(1)}index.html`).includes(`data-markdown-href="${withBase(`${source}index.md`)}"`)) {
    errors.push(`${page.slice(1)}index.html does not link its page actions to ${withBase(`${source}index.md`)}`);
  }
}

// starlight-changelogs builds release pages at the root only (`astro.config.mjs`).
if (existsSync(new URL('../dist/de/releases', import.meta.url))) {
  errors.push('dist/de/releases exists, but release pages are root-only');
}

/** @param {string} directory a directory inside dist */
const htmlFilesIn = (directory) =>
  readdirSync(new URL(`../dist/${directory}/`, import.meta.url), { recursive: true })
    .filter((file) => file.endsWith('.html'))
    .map((file) => `${directory}/${file}`);

// Language alternates list translations only, so pages that are never translated (the contributor docs stay English)
// and pages without locale routes list none.
const untranslatedFiles = [
  'contributing/index.html',
  'de/contributing/index.html',
  '404.html',
  'releases/index.html',
  'download/index.html',
  // The showcase, the weekly challenges' archive and each challenge's page.
  ...htmlFilesIn('showcase'),
];
for (const file of untranslatedFiles) {
  if (readDist(file).includes('<link rel="alternate" hreflang=')) {
    errors.push(`${file} lists language alternates, but has no translation`);
  }
}

// Every internal link on the hand-written pages, and on every page of a locale, leads to a built file. The links
// validator only checks Markdown links, and a locale's pages move links into the locale after rendering, where links
// to root-only pages must stay at the root.
/** @type {Map<string, boolean>} */
const builtFiles = new Map();
const isBuilt = (target) => {
  if (!builtFiles.has(target)) builtFiles.set(target, existsSync(new URL(`../dist${target}`, import.meta.url)));
  return builtFiles.get(target);
};
const linkCheckedFiles = [
  'index.html',
  'download/index.html',
  // The showcase, the weekly challenges' archive and each challenge's page.
  ...htmlFilesIn('showcase'),
  ...translatedLocales.flatMap(htmlFilesIn),
];
for (const file of linkCheckedFiles) {
  const pageUrl = new URL(`${base}/${file.replace(/index\.html$/, '')}`, 'https://site.invalid');
  for (const [, href] of readDist(file).matchAll(/\shref="([^"]*)"/g)) {
    const url = new URL(href.replaceAll('&amp;', '&'), pageUrl);
    if (url.origin !== pageUrl.origin || (url.pathname === pageUrl.pathname && url.hash)) continue;
    if (!url.pathname.startsWith(`${base}/`)) {
      errors.push(`${file} links to ${href}, outside the ${base || '/'} base path`);
      continue;
    }
    const path = decodeURIComponent(url.pathname.slice(base.length));
    const target = path.endsWith('/') ? `${path}index.html` : /\.[^/]+$/.test(path) ? path : `${path}/index.html`;
    if (!isBuilt(target)) {
      errors.push(`${file} links to ${href}, but dist has no ${target.slice(1)}`);
    }
  }
}

// Every legacy URL is still a page or a redirect, and every redirect leads to a built page and section. GitHub Pages
// matches paths case-sensitively, so pages and redirects are compared as strings rather than looked up on the file
// system, which is case-insensitive on macOS. For the same reason, redirects that differ only in case must share a
// target, and none may differ from a page only in case: they would overwrite each other in a build there.
const redirects = Object.entries(createRedirects(base));
const redirectSources = new Set(redirects.map(([from]) => from));
const builtPages = new Set(
  readdirSync(new URL('../dist/', import.meta.url), { recursive: true })
    .filter((file) => file.endsWith('index.html') && !readDist(file).includes('<meta http-equiv="refresh"'))
    .map((file) => `/${file.replace(/\/?index\.html$/, '')}`),
);
const asPage = (path) => path.replace(/(.)\/$/, '$1');

for (const line of readFileSync(new URL('./legacy-urls.txt', import.meta.url), 'utf8').split('\n')) {
  if (line && !line.startsWith('#') && !builtPages.has(line) && !redirectSources.has(line)) {
    errors.push(`legacy URL ${line} is neither a page nor a redirect in src/config/redirects.ts`);
  }
}

/** @type {Map<string, string>} */
const targetsByFoldedSource = new Map();
for (const [from, to] of redirects) {
  const folded = from.toLowerCase();
  if (builtPages.has(folded)) errors.push(`redirect ${from} differs from the page ${folded} only in case`);
  if ((targetsByFoldedSource.get(folded) ?? to) !== to) {
    errors.push(`redirect ${from} differs from another redirect only in case, but has another target`);
  }
  targetsByFoldedSource.set(folded, to);

  if (/^https?:\/\//.test(to)) continue;
  const [path, anchor] = to.slice(base.length).split('#');
  if (!builtPages.has(asPage(path))) {
    errors.push(`redirect ${from} leads to ${to}, which is not a built page`);
  } else if (anchor && !readDist(`${asPage(path).slice(1)}/index.html`).includes(` id="${anchor}"`)) {
    errors.push(`redirect ${from} leads to ${to}, but the page has no #${anchor}`);
  }
}

if (errors.length > 0) {
  throw new Error(`${deployTarget} output validation failed:\n- ${errors.join('\n- ')}`);
}

console.log(`${deployTarget} output links and assets look correct.`);
