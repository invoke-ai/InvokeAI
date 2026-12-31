---
title: Translations
---

The documentation is translated in the repository, with pull requests like any other change. The app is translated on [Weblate](https://hosted.weblate.org/engage/invokeai/), which is free to join and sends your work to the project in automated pull requests, so you don't need to touch the repository.

## Documentation

The docs are translated into German, Spanish and Hindi. The guides and reference pages are translated; the developer and contributor docs stay in English.

- Translated pages live in `docs/src/content/docs/de/`, `es/` and `hi/`, at the English page's path, and the interface strings in `docs/src/content/i18n/de.json`, `es.json` and `hi.json`.
- To fix or improve a translation, open a pull request that edits those files directly. Every translated page has an **Edit page** link with the page tools (in the right-hand column on wide screens, at the end of the page on small ones) that opens its file on GitHub.
- Keep the page's structure: change the words, not the components, links or code, and keep the English page's headings: the same number, at the same levels, in the same order. `pnpm test` in `docs/` checks this.
- When an English page changes, its translations are updated in the same pull request, or reported as out of date until someone updates them. Updating an out-of-date translation is a welcome contribution: the [docs README](https://github.com/invoke-ai/InvokeAI/blob/main/docs/README.md#translations) explains how to find them and mark them current.

To suggest a new language, ask on [Discord](https://discord.gg/ZmtBAhwWhy).

## App

The app's interface is translated in our [Weblate project](https://hosted.weblate.org/engage/invokeai/). [Weblate](https://weblate.org/) is a free and open-source translation service, provided at no cost to open-source projects like Invoke.

Sign in with your GitHub account (Google and several other accounts work too), select a language and then the Web UI component. From there you can browse and translate strings from English into your language; Zen mode offers a simpler translation view.

Your changes are attributed to you in the automated pull request; you don't need to do anything else.

## Help & Questions

See the [Weblate documentation](https://docs.weblate.org/en/latest/index.html), or ask in the [translation channel on Discord](https://discord.com/channels/1020123559063990373/1049495067846524939). For the app's translations, you can also ping @Harvestor there.

## Thanks

Thanks to the InvokeAI community for their efforts to translate the project!
