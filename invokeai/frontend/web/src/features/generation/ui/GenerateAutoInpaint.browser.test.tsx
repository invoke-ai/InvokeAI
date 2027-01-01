/* oxlint-disable react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop */
import type { GenerationIssue } from '@features/generation/core/generationIssues';
import type { AutoInpaintRule, GenerateSettings, MainModelConfig } from '@features/generation/core/types';

import { ChakraProvider } from '@chakra-ui/react';
import { createAutoInpaintRule, getAutoInpaintIssues } from '@features/generation/core/autoInpaint';
import { getDefaultGenerateSettings } from '@features/generation/core/baseGenerationPolicies';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';
import { useExternalStoreSelector } from '@platform/state/selectors';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { GenerateAutoInpaint } from './GenerateAutoInpaint';
import { GenerateIssuesProvider } from './shared/GenerateIssues';

const detector = {
  base: 'any',
  hash: 'hash',
  key: 'yolo',
  labels: ['face', 'hand'],
  name: 'YOLO',
  type: 'object_detector',
};
const model: MainModelConfig = { base: 'sdxl', key: 'sdxl', name: 'SDXL', type: 'main' };
const ui = vi.hoisted(() => ({ source: 'generate' }));

vi.mock('./GenerationUiContext', () => ({
  GenerationModelSelect: () => null,
  useGenerationUi: () => ({ models: { catalog: [detector] }, project: { invocationSourceId: ui.source } }),
}));

const i18n = createInstance();
void i18n.use(initReactI18next).init({
  initAsync: false,
  lng: 'en',
  resources: {
    en: {
      translation: {
        widgets: {
          layers: { selectObject: { unknownClass: '{{name}}, not in this detector' } },
          generate: {
            autoInpaint: {
              addRule: 'Add rule',
              canvasNotice: 'Auto inpaint runs in Generate only so far.',
              delete: 'Delete rule {{number}}',
              moveDown: 'Move rule {{number}} down',
              moveUp: 'Move rule {{number}} up',
              promptInfo: 'Describe what should be there',
              promptInfoLabel: 'About the prompt',
            },
            issues: { autoInpaintNoClass: 'Auto inpaint rule {{rule}}: pick at least one class.' },
          },
        },
      },
    },
  },
});

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const settle = (action: () => unknown = () => undefined): Promise<void> =>
  act(async () => {
    await action();
    await new Promise<void>((resolve) => {
      globalThis.setTimeout(resolve, 60);
    });
  });

const render = async (values: Partial<GenerateSettings>) => {
  host = document.createElement('div');
  host.style.width = '288px';
  document.body.append(host);
  root = createRoot(host);
  const draft = createExternalStoreCore({ ...getDefaultGenerateSettings(model), ...values });
  const commit = (patch: Partial<GenerateSettings>) => draft.patchSnapshot(patch);
  const Form = () => {
    const issues: readonly GenerationIssue[] = useExternalStoreSelector(draft.subscribe, draft.getSnapshot, (current) =>
      getAutoInpaintIssues(model, current)
    );

    return (
      <GenerateIssuesProvider applyFix={() => undefined} issues={issues}>
        <GenerateAutoInpaint draft={draft} onCommit={commit} onCommitImmediate={commit} />
      </GenerateIssuesProvider>
    );
  };

  await settle(() =>
    root?.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <Form />
        </I18nextProvider>
      </ChakraProvider>
    )
  );

  return { draft };
};

const button = (name: string, scope: ParentNode = document): HTMLButtonElement => {
  const found = [...scope.querySelectorAll<HTMLButtonElement>('button')].find(
    (element) => (element.getAttribute('aria-label') ?? element.textContent) === name
  );

  if (!found) {
    throw new Error(`No button named ${name}`);
  }

  return found;
};

const press = async (name: string, scope?: ParentNode) => {
  await settle(() => userEvent.click(button(name, scope)));
};

const rule = (patch: Partial<AutoInpaintRule>): AutoInpaintRule => ({
  ...createAutoInpaintRule([detector]),
  ...patch,
});

afterEach(async () => {
  ui.source = 'generate';
  await settle(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

describe('GenerateAutoInpaint', () => {
  it('adds the first rule with the switch, then reorders and deletes with focus following', async () => {
    const { draft } = await render({});
    const classes = () => draft.getSnapshot().autoInpaintRules.map((entry) => entry.labels.join());

    await settle(() => userEvent.click(host!.querySelector('[data-scope="switch"][data-part="control"]')!));
    expect(classes()).toEqual(['face']);

    await press('Add rule');
    const second = document.querySelectorAll('[role="listitem"]')[1]!;
    await press('hand', second);
    await press('face', second);
    expect(classes()).toEqual(['face', 'hand']);
    expect(document.activeElement?.getAttribute('aria-pressed')).toBe('false');

    await press('Move rule 2 up');
    expect(classes()).toEqual(['hand', 'face']);
    // Up is spent at the top, so focus takes the way back.
    expect(document.activeElement).toBe(button('Move rule 1 down'));

    await press('Delete rule 1');
    expect(classes()).toEqual(['face']);
    expect(document.activeElement?.getAttribute('data-rule-action')).toBe('toggle');

    await press('Delete rule 1');
    expect(document.activeElement).toBe(button('Add rule'));
  });

  it('shows an issue at its control, and on the header while the rule is folded', async () => {
    const { draft } = await render({
      autoInpaintEnabled: true,
      autoInpaintRules: [rule({ labels: [] })],
    });
    const issueId = `autoInpaint:autoInpaintNoClass:${draft.getSnapshot().autoInpaintRules[0]!.id}`;

    expect(host!.querySelector(`[data-issue-id="${CSS.escape(issueId)}"]`)?.textContent).toBe(
      'Auto inpaint rule 1: pick at least one class.'
    );

    await settle(() => userEvent.click(host!.querySelector('[data-rule-action="toggle"]')!));

    expect(host!.querySelector(`[data-issue-ids~="${CSS.escape(issueId)}"]`)).not.toBeNull();
    expect(host!.scrollWidth).toBeLessThanOrEqual(288);
  });

  it('opens the prompt advice on focus and press, and closes it with Escape', async () => {
    await render({ autoInpaintEnabled: true, autoInpaintRules: [rule({})] });
    const tip = () => document.querySelector('[role="tooltip"], [data-scope="tooltip"][data-part="content"]');

    // Read while closed: the tip's own content exists only while open.
    await expect
      .element(page.elementLocator(button('About the prompt')))
      .toHaveAccessibleDescription('Describe what should be there');
    await press('About the prompt');
    expect(tip()?.textContent).toContain('Describe what should be there');

    // A scroll, as Tab bringing the icon into view makes one, leaves it open.
    await settle(() => {
      window.document.dispatchEvent(new Event('scroll'));
      host!.dispatchEvent(new Event('scroll'));
    });
    expect(document.querySelector('[data-scope="tooltip"][data-part="content"][data-state="open"]')).not.toBeNull();

    await settle(() => userEvent.keyboard('{Escape}'));
    expect(document.querySelector('[data-scope="tooltip"][data-part="content"][data-state="open"]')).toBeNull();
  });

  it('keeps a pick the detector does not have removable, and matches the others whatever their case', async () => {
    const { draft } = await render({
      autoInpaintEnabled: true,
      autoInpaintRules: [rule({ labels: ['person', 'Face'] })],
    });
    const picked = () => draft.getSnapshot().autoInpaintRules[0]!.labels;
    const unknown = () => button('person, not in this detector');

    expect(unknown().getAttribute('aria-pressed')).toBe('true');
    expect(button('face').getAttribute('aria-pressed')).toBe('true');

    await press('face');
    expect(picked()).toEqual(['person']);

    await press('person, not in this detector');
    expect(picked()).toEqual([]);
    expect(unknown().getAttribute('aria-pressed')).toBe('false');
    expect(document.activeElement).toBe(unknown());
  });

  it('only says where it runs while the Canvas is the source', async () => {
    ui.source = 'canvas';
    await render({ autoInpaintEnabled: true, autoInpaintRules: [rule({})] });

    expect(host!.textContent).toContain('Auto inpaint runs in Generate only so far.');
    expect(host!.querySelector('input, textarea, button')).toBeNull();
  });
});
