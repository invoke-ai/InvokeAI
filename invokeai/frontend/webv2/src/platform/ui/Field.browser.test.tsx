import { ChakraProvider, Checkbox, createListCollection, Input } from '@chakra-ui/react';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { Combobox } from './Combobox';
import { Field, useFieldLabelId } from './Field';
import { FeatureHintsProvider } from './hints';
import { getHintButton, getHintCard, openHintCard } from './hints/featureHint.testing';
import { ScrubberField } from './ScrubberField';
import { Select } from './Select';

const i18n = createInstance();
void i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  initAsync: false,
  lng: 'en',
  resources: {
    en: {
      translation: {
        common: { dontShowMeThese: "Don't show me these", learnMore: 'Learn more' },
        hints: {
          scheduler: { heading: 'Scheduler', paragraphs: ['How noise is removed.'] },
          steps: { heading: 'Steps', paragraphs: ['How many steps.'] },
        },
      },
    },
  },
});

const HINTS_ENABLED = { enabled: true, onDisable: null };
const DISMISSABLE_HINTS = { enabled: true, onDisable: vi.fn() };
const STEP_COLLECTION = createListCollection({ items: [{ label: '30', value: '30' }] });
const STEP_VALUE = ['30'];
const SCHEDULER_OPTIONS = [{ label: 'Euler', value: 'euler' }];
const LABEL_END_CHECKBOX = (
  <Checkbox.Root defaultChecked>
    <Checkbox.HiddenInput />
    <Checkbox.Label>Include frame</Checkbox.Label>
  </Checkbox.Root>
);
const noop = () => undefined;
const LabelIdProbe = () => <output>{useFieldLabelId() ?? 'none'}</output>;

/** Where a label's text begins, whatever padding its element carries. */
const textLeft = (element: Element): number => {
  const range = document.createRange();
  range.selectNodeContents(element);
  return range.getBoundingClientRect().left;
};

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

const render = async (hinted: boolean) => {
  host = document.createElement('div');
  host.style.cssText = 'width:120px;margin:120px 0 0 8px';
  document.body.append(host);
  root = createRoot(host);

  await act(() => {
    root?.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <FeatureHintsProvider adapter={HINTS_ENABLED}>
            <Field hint={hinted ? 'steps' : undefined} id="steps-field" label="Steps">
              <Input />
            </Field>
          </FeatureHintsProvider>
        </I18nextProvider>
      </ChakraProvider>
    );
  });

  return host;
};

describe('Field with a hint', () => {
  it('keeps the label id and the control named by the label text alone', async () => {
    const hinted = await render(true);

    expect(hinted.querySelector('label')?.id).toBe('steps-field-label');
    expect(getHintButton(hinted)?.closest('label')).not.toBeNull();
    await expect.element(page.getByRole('textbox', { exact: true, name: 'Steps' })).toBeInTheDocument();
  });
});

describe('Field with a control beside its label', () => {
  it('keeps the label and the ids of the two controls apart', async () => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    await act(() => {
      root?.render(
        <ChakraProvider value={system}>
          <Field label="Prompt" labelEnd={LABEL_END_CHECKBOX}>
            <Input />
          </Field>
        </ChakraProvider>
      );
    });

    const prompt = page.getByRole('textbox', { exact: true, name: 'Prompt' });
    const checkbox = page.getByRole('checkbox', { exact: true, name: 'Include frame' });
    await expect.element(checkbox).toBeChecked();
    expect(prompt.element().id).not.toBe(checkbox.element().id);
    expect(prompt.element().hasAttribute('checked')).toBe(false);
    await userEvent.click(page.getByText('Prompt'));
    expect(document.activeElement).toBe(prompt.element());
  });
});

describe('Field with its label inside the control', () => {
  /**
   * The card portals out of the control but stays inside it in the React tree, where its events would bubble to the
   * trigger: a press on the card opened the dropdown, and the trigger's keydown took Enter from the card's actions.
   */
  it.each(['select', 'combobox'] as const)(
    'keeps the %s closed while the hint inside its label is pressed and its card used',
    async (scope) => {
      const { onDisable } = DISMISSABLE_HINTS;
      onDisable.mockClear();
      host = document.createElement('div');
      host.style.cssText = 'width:200px;margin:120px 0 0 8px';
      document.body.append(host);
      root = createRoot(host);
      await act(() => {
        root?.render(
          <ChakraProvider value={system}>
            <I18nextProvider i18n={i18n}>
              <FeatureHintsProvider adapter={DISMISSABLE_HINTS}>
                <Field hint="scheduler" id="scheduler-field" label="Scheduler" labelPlacement="inside">
                  {scope === 'select' ? (
                    <Select collection={STEP_COLLECTION} value={STEP_VALUE} />
                  ) : (
                    <Combobox options={SCHEDULER_OPTIONS} value="euler" onValueChange={noop} />
                  )}
                </Field>
              </FeatureHintsProvider>
            </I18nextProvider>
          </ChakraProvider>
        );
      });
      const control = host.querySelector(`[data-scope="${scope}"][aria-expanded]`)!;
      await expect.element(page.getByRole('combobox', { exact: true, name: 'Scheduler' })).toBeInTheDocument();
      // The dropdown can open and close again within one press, so record every change rather than the end state.
      const expandedStates: (string | null)[] = [];
      const observer = new MutationObserver(() => expandedStates.push(control.getAttribute('aria-expanded')));
      observer.observe(control, { attributeFilter: ['aria-expanded'] });
      await openHintCard(getHintButton(host)!);
      const card = getHintCard()!;
      const dismiss = [...card.querySelectorAll('button')].find(
        (button) => button.textContent === "Don't show me these"
      )!;
      const learnMore = card.querySelector<HTMLAnchorElement>('a')!;
      // Count the link's activations without opening its page.
      const followed = vi.fn((event: MouseEvent) => event.preventDefault());
      learnMore.addEventListener('click', followed);

      await userEvent.click(dismiss);
      expect(onDisable).toHaveBeenCalledTimes(1);

      await act(() => dismiss.focus());
      await userEvent.keyboard('{Enter}');
      expect(onDisable).toHaveBeenCalledTimes(2);

      await act(() => learnMore.focus());
      await userEvent.keyboard('{Enter}');
      expect(followed).toHaveBeenCalledTimes(1);

      await new Promise((resolve) => {
        globalThis.setTimeout(resolve, 100);
      });
      observer.disconnect();
      expect(expandedStates).toEqual([]);
    }
  );

  it('keeps a ScrubberField at its value when a word in its hint card is double-clicked', async () => {
    const onChange = vi.fn();
    host = document.createElement('div');
    host.style.cssText = 'width:200px;margin:120px 0 0 8px';
    document.body.append(host);
    root = createRoot(host);
    await act(() => {
      root?.render(
        <ChakraProvider value={system}>
          <I18nextProvider i18n={i18n}>
            <FeatureHintsProvider adapter={HINTS_ENABLED}>
              <ScrubberField
                defaultValue={30}
                hint="steps"
                label="Steps"
                max={100}
                min={1}
                step={1}
                value={40}
                onChange={onChange}
              />
            </FeatureHintsProvider>
          </I18nextProvider>
        </ChakraProvider>
      );
    });
    await openHintCard(getHintButton(host)!);
    const heading = [...getHintCard()!.querySelectorAll('p')].find((paragraph) => paragraph.textContent === 'Steps')!;

    await userEvent.dblClick(heading);

    expect(onChange).not.toHaveBeenCalled();
  });

  it('starts its label where a stacked ScrubberField starts its own, in the same type', async () => {
    host = document.createElement('div');
    host.style.width = '240px';
    document.body.append(host);
    root = createRoot(host);
    await act(() => {
      root?.render(
        <ChakraProvider value={system}>
          <I18nextProvider i18n={i18n}>
            <ScrubberField label="Steps" max={100} min={1} step={1} value={30} onChange={noop} />
            <Field id="preset-field" label="Preset" labelPlacement="inside">
              <Select collection={STEP_COLLECTION} value={STEP_VALUE} />
            </Field>
            <Field id="scheduler-field" label="Scheduler" labelPlacement="inside">
              <Combobox options={SCHEDULER_OPTIONS} value="euler" onValueChange={noop} />
            </Field>
          </I18nextProvider>
        </ChakraProvider>
      );
    });

    const scrubberLabel = host.querySelector<HTMLElement>('[data-part="label"]')!;
    const insideLabels = [
      document.getElementById('preset-field-label')!,
      document.getElementById('scheduler-field-label')!,
    ];
    const scrubberStyle = getComputedStyle(scrubberLabel);
    for (const label of insideLabels) {
      expect(textLeft(label)).toBeCloseTo(textLeft(scrubberLabel), 0);
      const style = getComputedStyle(label);
      expect([style.fontSize, style.fontWeight, style.color, style.letterSpacing]).toEqual([
        scrubberStyle.fontSize,
        scrubberStyle.fontWeight,
        scrubberStyle.color,
        scrubberStyle.letterSpacing,
      ]);
    }
  });

  it('reports no rendered label id to a child that does not show the inside label', async () => {
    host = document.createElement('div');
    document.body.append(host);
    root = createRoot(host);
    await act(() => {
      root?.render(
        <ChakraProvider value={system}>
          <Field id="probe-field" label="Probe" labelPlacement="inside">
            <LabelIdProbe />
          </Field>
          <Field id="outside-field" label="Outside">
            <LabelIdProbe />
          </Field>
        </ChakraProvider>
      );
    });

    expect([...host.querySelectorAll('output')].map((output) => output.textContent)).toEqual([
      'none',
      'outside-field-label',
    ]);
  });
});
