import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { describe, it } from 'node:test';

import { translatedLocales } from '../../config/locales.mjs';

const catalogs = translatedLocales.map((locale) => {
  const file = new URL(`../../content/settings-reference/${locale}.json`, import.meta.url);
  return { locale, copy: JSON.parse(readFileSync(file, 'utf8')) };
});
const sections = ['categories', 'descriptions'];

describe('settings reference translations', () => {
  for (const { locale, copy } of catalogs) {
    it(`covers the same translated entries as the other locales in ${locale}`, () => {
      assert.deepEqual(Object.keys(copy).sort(), sections);
      for (const section of sections) {
        // Generated settings can change before their translations are updated.
        assert.deepEqual(Object.keys(copy[section]).sort(), Object.keys(catalogs[0].copy[section]).sort());
        for (const [key, text] of Object.entries(copy[section])) {
          assert.ok(typeof text === 'string' && text.trim(), key);
        }
      }
    });
  }
});
