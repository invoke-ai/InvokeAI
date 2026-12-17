import type * as I18nextModule from 'i18next';

import { afterEach, expect, it, vi } from 'vitest';

vi.mock('i18next', async (importOriginal) => {
  const actual = await importOriginal<typeof I18nextModule>();
  return { ...actual, default: actual.createInstance() };
});
vi.mock('@platform/transport/deploymentBase', () => ({
  getDeploymentBaseUrl: () => 'https://invoke.example/studio',
}));

afterEach(() => {
  vi.unstubAllGlobals();
});

it('loads supported catalogs under the deployment prefix with language and namespace fallbacks', async () => {
  const resources: Record<string, unknown> = {
    'en.json': { common: { copy: 'Copy', cancel: 'Cancel', color: 'Color' } },
    'en-GB.json': { common: { color: 'Colour' } },
    'fr.json': { common: { copy: 'Copier' } },
    'pt.json': { common: { cancel: 'Cancelar' } },
    'pt-BR.json': { common: { copy: 'Copiar' } },
    'zh-CN.json': { common: { copy: '复制' } },
    'zh-Hant.json': { common: { copy: '複製' } },
    'en.metadata.json': { widgets: { preview: { metadataLabels: { control_layers: 'Control layers' } } } },
    'fr.metadata.json': {},
    'en.fonts.json': { fonts: { title: 'Fonts' } },
    'fr.fonts.json': {},
  };
  const request = vi.fn((input: RequestInfo | URL) => {
    const url = new URL(String(input));
    expect(url.origin).toBe('https://invoke.example');
    expect(url.pathname).toMatch(/^\/studio\/locales\//u);
    expect(url.searchParams.get('v')).toMatch(/^[a-f\d]{12}$/u);
    const value = resources[url.pathname.split('/').at(-1)!];
    return Promise.resolve(new Response(JSON.stringify(value), { status: value ? 200 : 404 }));
  });
  vi.stubGlobal('fetch', request);

  const { default: i18n } = await import('./client');
  await vi.waitFor(() => expect(i18n.isInitialized).toBe(true));
  await i18n.changeLanguage('fr');
  expect(request.mock.calls.map(([url]) => new URL(String(url)).pathname)).toEqual([
    '/studio/locales/en.json',
    '/studio/locales/fr.json',
  ]);

  request.mockClear();
  await i18n.changeLanguage('zh-Hant');
  expect(i18n.t('common.copy')).toBe('複製');
  expect(i18n.t('common.cancel')).toBe('Cancel');
  await i18n.changeLanguage('zh-CN');
  expect(i18n.t('common.copy')).toBe('复制');
  await i18n.changeLanguage('pt-BR');
  expect(i18n.t('common.copy')).toBe('Copiar');
  expect(i18n.t('common.cancel')).toBe('Cancelar');
  await i18n.changeLanguage('en-GB');
  expect(i18n.t('common.color')).toBe('Colour');
  expect(i18n.t('common.copy')).toBe('Copy');
  expect(request.mock.calls.map(([url]) => new URL(String(url)).pathname)).toEqual([
    '/studio/locales/zh-Hant.json',
    '/studio/locales/zh-CN.json',
    '/studio/locales/pt-BR.json',
    '/studio/locales/pt.json',
    '/studio/locales/en-GB.json',
  ]);

  request.mockClear();
  await i18n.changeLanguage('fr');
  await i18n.loadNamespaces('metadata');
  const t = i18n.getFixedT('fr', 'metadata');
  expect(t('widgets.preview.metadataLabels.control_layers')).toBe('Control layers');
  expect(t('common.copy')).toBe('Copier');
  expect(request.mock.calls.map(([url]) => new URL(String(url)).pathname)).toEqual([
    '/studio/locales/fr.metadata.json',
    '/studio/locales/en.metadata.json',
  ]);

  await i18n.loadNamespaces('fonts');
  expect(i18n.getFixedT('fr', 'fonts')('fonts.title')).toBe('Fonts');
  expect(request.mock.calls.slice(-2).map(([url]) => new URL(String(url)).pathname)).toEqual([
    '/studio/locales/fr.fonts.json',
    '/studio/locales/en.fonts.json',
  ]);
});
