import type { ReactNode } from 'react';

import { Box, ChakraProvider, HStack, Popover, Text } from '@chakra-ui/react';
import { system } from '@theme/system';
import { createInstance } from 'i18next';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, onTestFinished, vi } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import type { FeatureHintsAdapter } from './hintsContext';

import { FEATURE_HINT_FIELD_PROPS, FeatureHint } from './FeatureHint';
import { getHintButton, getHintCard, openHintCard, pressHintButton } from './featureHint.testing';
import { FeatureHintsProvider } from './hintsContext';

const i18n = createInstance();
void i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  initAsync: false,
  lng: 'en',
  resources: {
    en: {
      translation: {
        common: {
          aboutFeature: 'About {{feature}}',
          dontShowMeThese: "Don't show me these",
          learnMore: 'Learn more',
        },
        hints: {
          cfgScale: { heading: 'CFG Scale', paragraphs: ['How much the prompt counts.'] },
          clipSkip: {
            heading: 'CLIP Skip',
            paragraphs: ['How many layers of the CLIP model to skip.', 'Some models suit CLIP Skip better.'],
          },
        },
      },
    },
  },
});

const HINTS_ON: FeatureHintsAdapter = { enabled: true, onDisable: null };

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

const render = async (adapter: FeatureHintsAdapter, content: ReactNode) => {
  host = document.createElement('div');
  // A narrow scrolling panel on the left, like a docked widget body.
  host.style.cssText = 'position:fixed;left:8px;top:200px;width:120px;height:200px;overflow-y:auto';
  document.body.append(host);
  root = createRoot(host);

  await act(() => {
    root?.render(
      <ChakraProvider value={system}>
        <I18nextProvider i18n={i18n}>
          <FeatureHintsProvider adapter={adapter}>{content}</FeatureHintsProvider>
        </I18nextProvider>
      </ChakraProvider>
    );
  });

  return host;
};

const ONE_LABEL = ['CLIP skip'];
const TWO_LABELS = ['CLIP', 'Skip'];
const WRAPPING_LABEL = ['CLIP skip of the text encoder'];

const HintedField = ({ labels = ONE_LABEL }: { labels?: string[] }) => (
  <>
    {labels.map((label) => (
      <Box key={label} {...FEATURE_HINT_FIELD_PROPS}>
        <HStack gap="2">
          <Text fontSize="xs">
            <FeatureHint hint="clipSkip">{label}</FeatureHint>
          </Text>
          <Text fontSize="xs">end</Text>
        </HStack>
        <input aria-label={`${label} value`} style={{ width: '100%' }} />
      </Box>
    ))}
  </>
);

const closed = () => expect.poll(getHintCard, { timeout: 3000 }).toBeNull();

describe('FeatureHint', () => {
  it('adds a button that takes no layout space, even where the label wraps', async () => {
    const field = <HintedField labels={WRAPPING_LABEL} />;
    const boxes = (element: HTMLElement) =>
      [...element.querySelectorAll('p, input')].map((child) => child.getBoundingClientRect().toJSON());

    const plain = await render({ enabled: false, onDisable: null }, field);
    const plainBoxes = boxes(plain);

    expect(getHintButton(plain)).toBeNull();
    await act(() => root?.unmount());
    host?.remove();

    const hinted = await render(HINTS_ON, field);

    expect(getHintButton(hinted)).not.toBeNull();
    expect(boxes(hinted)).toEqual(plainBoxes);
  });

  it('opens on a press at its button and closes on Escape or an outside press', async () => {
    const panel = await render(HINTS_ON, <HintedField />);
    const button = getHintButton(panel)!;

    const card = await openHintCard(button);
    const anchor = button.getBoundingClientRect();

    expect(getHintCard()?.textContent).toContain('How many layers of the CLIP model to skip.');
    // Above its button and over the panel, rather than beside the panel.
    expect(card.bottom).toBeLessThanOrEqual(anchor.top);
    expect(anchor.top - card.bottom).toBeLessThan(24);
    expect(card.left).toBeLessThan(panel.getBoundingClientRect().right);

    await act(() => userEvent.keyboard('{Escape}'));
    await closed();

    await openHintCard(button);
    await act(() => userEvent.click(panel.querySelector('input')!));
    await closed();
  });

  it('keeps one card open: pressing another hint closes the first', async () => {
    const panel = await render(HINTS_ON, <HintedField labels={TWO_LABELS} />);
    const [first, second] = [...panel.querySelectorAll<HTMLElement>('[data-feature-hint-button]')];

    await openHintCard(first!);
    await openHintCard(second!);

    await expect.poll(() => document.querySelectorAll('[data-feature-hint-card]').length).toBe(1);
    expect(first!.getAttribute('data-state')).toBe('closed');
    expect(second!.getAttribute('data-state')).toBe('open');
  });

  it('leaves the control of the label it sits in, and focus, alone', async () => {
    const panel = await render(
      HINTS_ON,
      <Box {...FEATURE_HINT_FIELD_PROPS}>
        <label>
          <input type="checkbox" />
          <FeatureHint hint="clipSkip">CLIP skip</FeatureHint>
        </label>
      </Box>
    );

    panel.querySelector('input')!.focus();
    await pressHintButton(getHintButton(panel)!);

    await expect.poll(getHintCard).not.toBeNull();
    expect(panel.querySelector('input')!.checked).toBe(false);
    expect(document.activeElement).toBe(panel.querySelector('input'));
  });

  it('opens from the keyboard outside its enclosing control, and Escape closes only the card', async () => {
    const onPress = vi.fn();
    const onDisable = vi.fn();
    const panel = await render(
      { enabled: true, onDisable },
      <Popover.Root defaultOpen>
        <Popover.Content data-outer="">
          <Box {...FEATURE_HINT_FIELD_PROPS}>
            <button type="button" onClick={onPress} onKeyDown={onPress}>
              <FeatureHint hint="cfgScale">CFG scale</FeatureHint>
            </button>
          </Box>
        </Popover.Content>
      </Popover.Root>
    );
    const control = panel.querySelector<HTMLElement>('[data-outer] button')!;
    const windowKeys: string[] = [];
    const recordKey = (event: KeyboardEvent) => {
      windowKeys.push(event.ctrlKey ? `Control+${event.key}` : event.key);
      if (event.ctrlKey) {
        event.preventDefault();
      }
    };
    window.addEventListener('keydown', recordKey);
    onTestFinished(() => window.removeEventListener('keydown', recordKey));
    const about = page.getByRole('button', { name: 'About CFG Scale' }).element();

    expect(control.contains(about)).toBe(false);
    control.focus();
    await act(() => userEvent.keyboard('{Tab}'));
    onPress.mockClear();
    expect(document.activeElement).toBe(about);
    expect(getComputedStyle(getHintButton(panel)!).outlineStyle).toBe('solid');

    await act(() => userEvent.keyboard('{Control>}{Enter}{/Control}'));
    expect(windowKeys).toContain('Control+Enter');
    expect(getHintCard()).toBeNull();
    await act(() => userEvent.keyboard('{Enter}'));
    const link = page.getByRole('link', { name: 'Learn more' });
    await expect.poll(() => document.activeElement).toBe(link.query());
    await act(() => userEvent.keyboard('{Tab}'));
    expect(document.activeElement?.textContent).toBe("Don't show me these");

    await act(() => userEvent.keyboard('{Escape}'));
    await closed();
    await expect.poll(() => document.activeElement).toBe(about);
    expect(panel.querySelector('[data-outer]')?.getAttribute('data-state')).toBe('open');
    expect(windowKeys).not.toContain('Escape');
    expect(onPress).not.toHaveBeenCalled();
  });

  it('turns hints off from the card', async () => {
    const onDisable = vi.fn();
    const panel = await render({ enabled: true, onDisable }, <HintedField />);

    await openHintCard(getHintButton(panel)!);
    await act(() => userEvent.click(getHintCard()!.querySelector('button')!));

    expect(onDisable).toHaveBeenCalledTimes(1);
  });
});
