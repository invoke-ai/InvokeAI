import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import i18next from 'i18next';
import { act, useCallback, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it } from 'vitest';
import { page, userEvent } from 'vitest/browser';

import { RangeScrubberField, type RangeScrubberFieldProps, type ScrubberRange } from './RangeScrubberField';

const i18n = i18next.createInstance();
await i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  lng: 'en',
  resources: { en: { translation: { common: { scrubber: { editValue: 'Edit {{label}}: {{value}}' } } } } },
});
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const TRACK_INSET_PX = 6;
/** One track unit per pixel. */
const HOST_WIDTH_PX = 412;

let host: HTMLDivElement | null = null;
let root: Root | null = null;
let events: string[] = [];

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

const Controlled = ({ initial, ...props }: { initial: ScrubberRange } & Partial<RangeScrubberFieldProps>) => {
  const [value, setValue] = useState(initial);
  const handleChange = useCallback((next: ScrubberRange) => {
    events.push(next.join('-'));
    setValue(next);
  }, []);
  const handleEnd = useCallback((next: ScrubberRange) => events.push(`end:${next.join('-')}`), []);
  const handleCancel = useCallback((next: ScrubberRange) => events.push(`cancel:${next.join('-')}`), []);

  return (
    <RangeScrubberField
      endLabel="End"
      label="Trim"
      max={400}
      min={0}
      startLabel="Start"
      step={1}
      {...props}
      value={value}
      onChange={handleChange}
      onChangeCancel={handleCancel}
      onChangeEnd={handleEnd}
    />
  );
};

const mount = async (initial: ScrubberRange, props: Partial<RangeScrubberFieldProps> = {}) => {
  events = [];
  host = document.createElement('div');
  host.style.width = `${HOST_WIDTH_PX}px`;
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root?.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <Controlled initial={initial} {...props} />
        </ChakraProvider>
      </I18nextProvider>
    )
  );
};

const slider = (name: string) => page.getByRole('slider', { exact: true, name }).element() as HTMLElement;
const range = () => ['Start', 'End'].map((name) => Number(slider(name).getAttribute('aria-valuenow')));
const valueButton = (side: string) =>
  host!.querySelector<HTMLElement>(`button[data-part="value"][data-end="${side}"]`)!;

const pointer = (type: string, at: number, init: PointerEventInit = {}, target?: Element) => {
  const frame = host!.querySelector('[data-scope="scrubber"]')!;
  const clientX = frame.getBoundingClientRect().left + TRACK_INSET_PX + at;

  return act(() =>
    (type === 'pointerdown' ? (target ?? frame) : window).dispatchEvent(
      new PointerEvent(type, { bubbles: true, button: 0, clientX, ...init })
    )
  );
};
const drag = async (from: number, to: number, init?: PointerEventInit) => {
  await pointer('pointerdown', from, init);
  await pointer('pointermove', to, init);
  await pointer('pointerup', to, init);
};

describe('RangeScrubberField', () => {
  it('resizes from either end, stopping short of the other', async () => {
    await mount([100, 200], { minGap: 5 });

    await drag(100, 60);
    expect(range()).toEqual([60, 200]);
    await drag(202, 10);
    expect(range()).toEqual([60, 65]);
    expect(events).toEqual(['60-200', 'end:60-200', '60-65', 'end:60-65']);
  });

  it('moves the whole band from its middle, keeping its width up to the bounds', async () => {
    await mount([100, 200]);

    await drag(150, 180);
    expect(range()).toEqual([130, 230]);
    await drag(180, 900);
    expect(range()).toEqual([300, 400]);
    await drag(350, 250, { shiftKey: true });
    expect(range()).toEqual([290, 390]);
  });

  it('snaps an end, or whichever end of a moved band is closer, to the ticks while Alt is held', async () => {
    await mount([100, 230]);

    await drag(230, 290, { altKey: true });
    expect(range()).toEqual([100, 300]);
    await drag(100, 130, { altKey: true });
    await drag(300, 322);
    expect(range()).toEqual([150, 322]);
    await drag(240, 266, { altKey: true });
    expect(range()).toEqual([178, 350]);
  });

  it('keeps fractions free of floating-point noise at the gap and through typed percentages', async () => {
    await mount([0.05, 0.2], { inputScale: 100, max: 1, step: 0.05 });

    await drag(20, 300);
    expect(range()).toEqual([0.15, 0.2]);

    await act(() => valueButton('end').click());
    await act(() => userEvent.keyboard('28.7{Enter}'));
    expect(range()).toEqual([0.15, 0.287]);
    await act(() => valueButton('end').click());
    expect(host!.querySelector<HTMLInputElement>('input[data-part="value"]')!.value).toBe('28.7');
  });

  it('keeps a band narrower than the end grab zones movable', async () => {
    await mount([200, 202]);

    await drag(201, 251);
    expect(range()).toEqual([250, 252]);
    await drag(262, 272);
    expect(range()).toEqual([250, 262]);
  });

  it('moves the nearest end to a press outside the band, but a touch only once it is not a pan', async () => {
    await mount([100, 200]);

    await pointer('pointerdown', 300);
    expect(range()).toEqual([100, 300]);
    await pointer('pointerup', 300);

    await pointer('pointerdown', 40, { pointerType: 'touch' });
    await pointer('pointercancel', 40, { pointerType: 'touch' });
    expect(range()).toEqual([100, 300]);
    await pointer('pointerdown', 40, { pointerType: 'touch' });
    await pointer('pointerup', 40, { pointerType: 'touch' });
    expect(range()).toEqual([40, 300]);
  });

  it('restores the starting value on Escape without ending the gesture as an edit', async () => {
    await mount([100, 200]);

    await pointer('pointerdown', 150);
    await pointer('pointermove', 190);
    await act(() => userEvent.keyboard('{Escape}'));
    await pointer('pointermove', 220);
    await pointer('pointerup', 220);

    expect(events).toEqual(['140-240', '100-200', 'cancel:100-200']);
  });

  it('steps each end from the keyboard within the other, and both with Alt', async () => {
    await mount([100, 103]);

    await act(async () => {
      slider('Start').focus();
      await userEvent.keyboard('{Shift>}{ArrowRight}{/Shift}');
    });
    expect(range()).toEqual([102, 103]);
    expect(slider('Start').getAttribute('aria-valuemax')).toBe('102');

    events = [];
    await act(() => userEvent.keyboard('{Alt>}{ArrowLeft>2/}{/Alt}'));
    expect(events).toEqual(['101-102', '100-101', 'end:100-101']);
  });

  it('types an end in its displayed unit, and lets a drag start on the value text', async () => {
    await mount([0, 1], { inputScale: 100, max: 1, step: 0.05 });

    await act(() => userEvent.click(valueButton('end')));
    await act(() => userEvent.keyboard('75{Enter}'));
    expect(range()).toEqual([0, 0.75]);
    expect(document.activeElement).toBe(slider('End'));

    await pointer('pointerdown', 380, {}, valueButton('end'));
    await pointer('pointermove', 360);
    await pointer('pointerup', 360);
    expect(range()).toEqual([0, 0.9]);
  });

  it('restores the default from a double-click on the band only', async () => {
    await mount([100, 200], { defaultValue: [0, 400] });
    const doubleClick = async (at: number) => {
      await drag(at, at);
      await drag(at, at);
      await act(() =>
        host!.querySelector('[data-scope="scrubber"]')!.dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))
      );
    };

    await doubleClick(300);
    expect(range()).toEqual([100, 300]);
    await doubleClick(200);
    expect(range()).toEqual([0, 400]);
  });
});
