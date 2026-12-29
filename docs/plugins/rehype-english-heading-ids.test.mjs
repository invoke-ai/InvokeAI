import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { after, describe, it } from 'node:test';

import { parseFrontmatter, unified } from '@astrojs/markdown-remark';

import { rehypeEnglishHeadingIds } from './rehype-english-heading-ids.mjs';

const docsDir = mkdtempSync(path.join(tmpdir(), 'rehype-english-heading-ids-'));
after(() => rmSync(docsDir, { recursive: true, force: true }));

/** @param {Record<string, string>} pages page paths, relative to the docs directory, and their text */
const writePages = (pages) => {
  for (const [file, text] of Object.entries(pages)) {
    mkdirSync(path.dirname(path.join(docsDir, file)), { recursive: true });
    writeFileSync(path.join(docsDir, file), text);
  }
};

// The build's processor, with Astro's own Markdown defaults (GitHub Flavored Markdown, smart punctuation).
const processor = unified({ rehypePlugins: [[rehypeEnglishHeadingIds, { docsDir }]] });
const shared = { syntaxHighlight: false, shikiConfig: {}, gfm: true, smartypants: true };
const renderers = {
  md: await processor.createRenderer(shared),
  mdx: await processor.createMdxRenderer(shared, { optimize: false }),
};

/**
 * The headings Astro reports for a page, ids included, rendered as the build renders it.
 * @param {string} file relative to the docs directory
 * @returns {Promise<{ depth: number, slug: string, text: string }[]>}
 */
const headings = async (file) => {
  const filePath = path.join(docsDir, file);
  const { frontmatter, content } = parseFrontmatter(readFileSync(filePath, 'utf8'), {
    frontmatter: 'empty-with-spaces',
  });
  if (file.endsWith('.md')) {
    return (await renderers.md.render(content, { frontmatter, fileURL: new URL(`file://${filePath}`) })).metadata
      .headings;
  }
  // MDX exports the headings as `getHeadings()`.
  const { code } = await renderers.mdx.process(content, filePath, frontmatter);
  return JSON.parse(/getHeadings\(\) \{\s*return (\[[\s\S]*?\]);\s*\}/.exec(code)[1]);
};

const slugs = (list) => list.map(({ slug }) => slug);

// Inline code, a component, a link, smart punctuation and a repeated heading all shape an English id.
writePages({
  'Users Guide/gallery.mdx': `---
title: Gallery
---
import { Badge } from '@astrojs/starlight/components';

## Install \`invokeai\` <Badge text="new" />

### Open [the gallery](/users-guide/gallery/) -- quickly

## Install \`invokeai\` <Badge text="new" />
`,
  'de/Users Guide/gallery.mdx': `---
title: Galerie
---
import { Badge } from '@astrojs/starlight/components';

## \`invokeai\` installieren <Badge text="neu" />

### Die [Galerie](/users-guide/gallery/) öffnen

## Noch einmal installieren
`,
  'start-here/tools.md': `---
title: Tools
---

## The \`invokeai.yaml\` file

#### See [models](/users-guide/models/)

Setext heading
--------------
`,
  'es/start-here/tools.md': `---
title: Herramientas
---

## El archivo \`invokeai.yaml\`

#### Ver [modelos](/users-guide/models/)

Encabezado setext
-----------------
`,
});

describe('rehypeEnglishHeadingIds', () => {
  for (const [name, english, translated] of [
    ['an MDX page', 'Users Guide/gallery.mdx', 'de/Users Guide/gallery.mdx'],
    ['a Markdown page', 'start-here/tools.md', 'es/start-here/tools.md'],
  ]) {
    it(`gives ${name}'s translation the ids its English page's headings get`, async () => {
      const [source, translation] = await Promise.all([headings(english), headings(translated)]);
      assert.equal(source.length, 3);
      assert.deepEqual(slugs(translation), slugs(source));
      assert.notDeepEqual(
        translation.map(({ text }) => text),
        source.map(({ text }) => text)
      );
    });
  }

  it('leaves English pages their own ids', async () => {
    assert.deepEqual(slugs(await headings('Users Guide/gallery.mdx')), [
      'install-invokeai-',
      'open-the-gallery--quickly',
      'install-invokeai--1',
    ]);
  });

  // MDX, as Astro logs Markdown pages that fail.
  it('fails a translation whose headings differ from the English page in number or depth', async () => {
    writePages({
      'es/Users Guide/gallery.mdx': '---\ntitle: Galería\n---\n\n## Instalar\n\n#### Abrir\n\n## Otra vez\n',
      'hi/Users Guide/gallery.mdx': '---\ntitle: गैलरी\n---\n\n## इंस्टॉल\n',
    });
    await assert.rejects(
      headings('es/Users Guide/gallery.mdx'),
      /es[\\/]Users Guide[\\/]gallery\.mdx has the headings h2 h4 h2, but its English page .*[\\/]gallery\.mdx has h2 h3 h2/
    );
    await assert.rejects(headings('hi/Users Guide/gallery.mdx'), /has the headings h2, but .* has h2 h3 h2/);
  });

  it('fails a translation without an English page', async () => {
    writePages({ 'de/start-here/removed.mdx': '---\ntitle: Entfernt\n---\n\n## Weg\n' });
    await assert.rejects(headings('de/start-here/removed.mdx'), /has no English page at .*start-here[\\/]removed\.mdx/);
  });
});
