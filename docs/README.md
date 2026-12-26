# Invoke AI Documentation

The docs site at [invoke.ai](https://invoke.ai), built with Astro Starlight. Paths below are relative to `docs/`.

Contributor guide: [Documentation](src/content/docs/development/Documentation/index.mdx) (dev server, adding pages, builds, tests).

Community content: [showcase artwork](src/content/showcase/README.md), [weekly challenge winners](src/content/challenges/README.md) and [community node packs](src/content/community-nodes/README.md).

Toolchain: Node 22.23.4 or newer (`engines` in `package.json`; Astro needs it) and pnpm 10, run from this directory.

## Translations

English is the source of truth. The translations live in this repository, and contributors or coding agents maintain them in pull requests like any other docs change.

The site builds the locales in `src/config/locales.mjs`: English at the root, and `de`, `es`, `hi` and `fr` under `/<locale>/`. `TRANSLATED_DOCS` in the same file lists what every locale translates: the home page (`src/content/docs/index.mdx`), `start-here/`, `Users Guide/`, `configuration/` and `troubleshooting/`. `development/` and `contributing/` stay English and show as fallbacks in every locale, with Starlight's "not translated yet" notice. Releases, download and showcase pages exist only at the root, in English.

- `src/content/docs/<locale>/`: each translated page, at its English page's path.
- `src/content/i18n/<locale>.json`: the translated UI strings of `src/content/i18n/en.json`.
- The files in `src/content/settings-reference/<locale>.json` translate the category labels and descriptions from `src/generated/settings.json`. Preserve setting names and code literals. The [settings reference](src/lib/components/SettingsDocs.astro) uses English for entries that are awaiting translation.
- [Workbench diagram copy](src/lib/components/workbench-layout-copy.ts) supplies the visible and spoken callouts. Wrap each translation to fit its tooltip.
- `translation-status.json`: which English text each translation is up to date with (see "Keeping translations current").

A translated page's edit link opens its own file on GitHub. It shares the English page's images: relative image paths and imports resolve to the English page's files unless the locale has its own (`plugins/remark-localize-assets.mjs`).

Translations are not marked `linguist-generated` in `.gitattributes`: translated MDX compiles into the site, so its diffs stay expanded for review.

### Heading ids

A translated page's headings keep the English page's heading ids, by position: `plugins/rehype-english-heading-ids.mjs` gives the n-th heading of a translation the id the build gives the n-th heading of its English page. English `#fragment` links therefore work in every locale, where `src/lib/locale-links.mjs` moves them, and links into a translation use the English ids. A translation must keep the English page's headings in the same order and depth; the build fails on a translation whose headings differ, and so do the checks below. The dev server does not re-render translations when their English page changes: after changing an English page's headings, restart it to see the new ids in the translations.

### What the checks enforce

`pnpm test` runs `src/lib/translation-checks.mjs`, which parses each translated page as the build does (Astro's frontmatter parser, then MDX or Markdown with the build's GitHub Flavored Markdown and Starlight directive plugins) and compares it with the English page at the same path. A translation may change prose, comments and code samples; anything else fails with the file and the offending key, element or value:

- an English page in `TRANSLATED_DOCS` without a translation in every locale, a missing `<locale>.json`, or a key of `en.json` that `<locale>.json` lacks. A message that is plural in English (`key_one`, `key_other`) needs every plural form the locale's language uses (`Intl.PluralRules`: Spanish and French have `_many`), and may add any of `_zero`, `_one`, `_two`, `_few`, `_many`, `_other`;
- a directory in `src/content/docs/` or a file in `src/content/i18n/` for a locale `locales.mjs` doesn't configure;
- a file in a locale directory that isn't a page, a page with no English page at the same path, or a translation of a page outside `TRANSLATED_DOCS`;
- a page that doesn't parse;
- headings that differ from the English page's in number, depth or order;
- `import`/`export` code that differs from English;
- a `{…}` expression, JSX element, aside or other container directive (`:::note`), attribute or attribute value the English page lacks. Prose attributes (`alt`, `aria-label`, `description`, `label`, `title`) may change but take no `<`, since Starlight renders card titles as HTML;
- a link, image or reference URL the English page lacks, autolinked URLs and `#fragment`s included, since heading ids stay English;
- raw HTML the English page lacks (in `.md` pages);
- frontmatter beyond `title`, `description`, `hero.title`, `hero.tagline`, `sidebar.label`, `hero.actions[].text` and the page's own `lastUpdated` that differs from English, such as `head`, `template` or a link, or any of those containing `<`;
- a string in `<locale>.json` with a key `en.json` lacks, different `{{placeholders}}` or tags, or `<script`, `on…=` or `javascript:`;
- a record in `translation-status.json` for a file that no longer exists (`src/lib/translation-status.mjs`).

The checks don't judge language, so a reviewer still reads a translation for meaning, tone and product names left in English (Invoke, node and model names), for edited commands and values in code samples and inline code, and for the rendering in a preview build (`pnpm build && pnpm preview`), especially Hindi.

### Keeping translations current

`translation-status.json` records, per locale and English file, the Git blob id of the English text the translation was last brought up to date with. A translation is stale when its English file has changed since, or when it has no record. Stale translations still build and pass `pnpm test`, so English edits never wait for translations.

- `pnpm check-translations` lists missing and stale translations by locale, with each English file, and for a stale one the command that shows what changed in English (`git diff <recorded> <current>`, once both versions are committed). It is a report: `pnpm test` is what fails on missing translations and on records of files that no longer exist, and it exits non-zero only on a usage error or a malformed record. Docs CI runs it after the tests; when anything is stale, the run gets one warning annotation and its job summary lists each stale translation.
- `pnpm check-translations --mark <locale|all> [paths…]` records the current English text for translations that are up to date. Paths name translations (`src/content/docs/de/start-here/upgrading.mdx`, `src/content/i18n/de.json`) or English files, which mark them in every given locale. Without paths it marks every existing translation of the locale, so use that only when all of them are current. Marking also drops records for files that no longer exist.

When you change an English page or string in a translated tree, update its translations in the same pull request if you can, then mark them, for example `pnpm check-translations --mark all "src/content/docs/Users Guide/06.Gallery/introduction.mdx"`. If you can't, leave them: they show up as stale for someone else to update. Either way a translation keeps the English page's headings, so adding, removing or moving an English heading means making the same change in each translation, in English if need be, in the same pull request. `pnpm test` fails on records whose files no longer exist, not on stale or unrecorded translations: a missing record never claims a translation is current, while a failing check for one would push contributors to mark everything at once, stale translations included.

### Adding pages and UI strings

- **Pages.** A new page in a `TRANSLATED_DOCS` tree needs a translation in every locale before `pnpm test` passes; mark the translations once they're written. Deleting or moving an English page means deleting or moving its translations too. A new top-level docs directory goes into `ENGLISH_TREES` in `src/lib/translation-checks.mjs`, and into `TRANSLATED_DOCS` in `src/config/locales.mjs` if it should be translated.
- **UI strings.** Add the English string to `src/content/i18n/en.json` and read it with `Astro.locals.t('key')`, or with the `Trans` component (`src/lib/components/Trans.astro`) when it contains markup such as `<link>…</link>`. Placeholders are i18next `{{name}}`. Plurals are `key_one`/`key_other`, read with `t('key', { count })`, or in a client script with `pluralForms` (`src/lib/i18n.mjs`). Add the string to every `<locale>.json` too, then mark them. `src/lib/i18n-keys.test.mjs` fails when code uses a key `en.json` lacks, or `en.json` has a key nothing uses. Give a short or ambiguous key a note below.

### Adding a locale

1. Add a lowercase key to `locales` in `src/config/locales.mjs`, with the language's own name as `label` and its BCP 47 tag as `lang` (for example `'zh-cn': { label: '简体中文', lang: 'zh-CN' }`).
2. Translate every page in `TRANSLATED_DOCS` into `src/content/docs/<locale>/` and `en.json` into `src/content/i18n/<locale>.json`, then mark them with `pnpm check-translations --mark <locale>`. Add the locale's settings reference and Workbench diagram copy as described above.

Nothing else changes: Starlight's routes, the language menu, `scripts/verify-deploy-output.mjs` and the translation checks all read `locales.mjs`. Check in a build that the site font covers the script (Inter has no Devanagari, for example).

### Notes for translating `en.json`

Notes for whoever translates the UI strings. Give a new short or ambiguous key a note here.

| Key | Note |
| --- | --- |
| `search.scopeChipsIntro` | "In", shown before the search scope chips. |
| `search.scopeChangeStatus` | Screen-reader announcement: `{{scope}}` is the scope's name, `{{results}}` the result count message. |
| `search.settingDefault` | Pill on a settings result: "default" and the setting's default value. |
| `search.settingsGroup` | Heading of settings results. Keep `invokeai.yaml`. |
| `keyboardHint.*` | One short verb each, shown after a key symbol. |
| `languageMenu.accessibleLabel` | `{{label}}` is "Select language", `{{code}}` the locale code, `{{language}}` the language's name. |
| `settingsReference.envVar` | "Env", short for environment variable. |
| `settingsReference.allowedValues` | A list of allowed values follows. |
| `topics.group.*` | One-word imperative group headings. |
| `pageActions.copyDone`, `pageActions.copyFailed` | Short button states. |
| `page.updated`, `setupPicker.summary`, `setupPicker.summaryNotes`, `footer.credit`, `pageFeedback.reportPrompt` | Keep the `<time>`, `<setup>` and `<link>` tags around the matching words. |
| `nav.siteNavLabel` | Landmark name for screen readers. |
| `sidebar.group.*` | Navigation section names. |
| `home.hero.announcement` | Keep "Invoke V7". |
| `home.*.eyebrow` | Short label above a home page section heading. |
| `home.directory.*.kicker` | One-word verbs. |
| `home.cta.platformsAndLicense` | Keep the OS names and "Apache 2.0". |
| `home.install.body` | Keep the three tags; their order may change. |
| `home.community.body` | Keep the `<link>` tag and the maintainers' names. |
| `home.challenge.*` | The home page's teaser for the latest weekly art challenge on Discord. `{{week}}` is the challenge's number; the places label the winners' thumbnails. |
| `whatsNew.*.body` | Keep node and model names. |
| `modelFamilies.licenseTag`, `modelFamilies.vramTag` | `<srOnly>` text is read only by screen readers. Keep "GB+". |
| `modelFamilies.format.singleFile` | A model file format, listed beside GGUF and int8: one checkpoint file. |
| `imageCompare.valueText` | A slider's spoken value: `{{before}}` and `{{after}}` are percentages, `{{beforeLabel}}` and `{{afterLabel}}` the two images' labels, such as "Before" and "After". |
| `workflowDemo.field` | `{{field}}` and `{{node}}` stay English mock names. |
| `workflowDemo.connected`, `workflowDemo.disconnected` | `{{source}}` and `{{target}}` are filled with the `workflowDemo.field` message. |
| `communityNodes.manualInstallNote` | Keep the `<code>` tags; `nodes` and `__init__.py` stay as they are. |
| `communityNodes.shown_*` | `{{shown}}` packs match the filters, of `{{count}}` in all; the plural form follows `{{count}}`, the total. |
| `communityNodes.copyDone`, `communityNodes.copyFailed` | Short button states. |
| `communityNodes.byAuthor` | `{{author}}` is a GitHub or GitLab user name. |
| `communityNodes.dependencies`, `communityNodes.manualInstall` | Short badge text on a node pack card. |
