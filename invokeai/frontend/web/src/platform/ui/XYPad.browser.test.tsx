import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import i18next from 'i18next';
import { act, useCallback, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { I18nextProvider, initReactI18next } from 'react-i18next';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';

import { XYPad, type XYPadValue } from './XYPad';

const i18n = i18next.createInstance();
await i18n.use(initReactI18next).init({
  fallbackLng: 'en',
  lng: 'en',
  resources: {
    en: { translation: { common: { xyPad: { label: '{{x}} and {{y}}', valueAtPoint: '{{value}}, {{point}}' } } } },
  },
});

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const PAD_PX = 220;
const INSET_PX = 9;
const X_AXIS = { label: 'Creativity', max: 10, min: -10, step: 1 };
const Y_AXIS = { label: 'Structure', max: 10, min: -10, step: 1 };
const DEFAULT_VALUE = { x: 0, y: 0 };
const POINTS = [{ id: 'creative', label: 'Creative', x: 5, y: -2 }];

let host: HTMLDivElement | null = null;
let root: Root | null = null;

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

const mount = async (initial: XYPadValue) => {
  const onChange = vi.fn<(value: XYPadValue) => void>();
  const onChangeEnd = vi.fn<(value: XYPadValue) => void>();
  const ControlledPad = () => {
    const [value, setValue] = useState(initial);
    const handleChange = useCallback((next: XYPadValue) => {
      setValue(next);
      onChange(next);
    }, []);

    return (
      <XYPad
        defaultValue={DEFAULT_VALUE}
        points={POINTS}
        value={value}
        w={`${PAD_PX}px`}
        x={X_AXIS}
        y={Y_AXIS}
        onChange={handleChange}
        onChangeEnd={onChangeEnd}
      />
    );
  };

  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root?.render(
      <I18nextProvider i18n={i18n}>
        <ChakraProvider value={system}>
          <ControlledPad />
        </ChakraProvider>
      </I18nextProvider>
    )
  );

  const pad = host.querySelector<HTMLElement>('[role="group"]')!;
  const slider = (name: string) => host!.querySelector<HTMLElement>(`[role="slider"][aria-label="${name}"]`)!;

  return { onChange, onChangeEnd, pad, slider };
};

/** `x` and `y` are values on the axes; `offset` moves the pointer off them in px. */
const pointer = (
  pad: HTMLElement,
  type: 'pointerdown' | 'pointermove' | 'pointerup',
  { x, y }: XYPadValue,
  { offset = 0, ...init }: PointerEventInit & { offset?: number } = {}
) => {
  const rect = pad.getBoundingClientRect();
  const track = rect.width - INSET_PX * 2;

  return act(() =>
    pad.dispatchEvent(
      new PointerEvent(type, {
        bubbles: true,
        button: 0,
        clientX: rect.left + INSET_PX + ((x + 10) / 20) * track + offset,
        clientY: rect.top + INSET_PX + ((10 - y) / 20) * track,
        pointerId: 1,
        ...init,
      })
    )
  );
};

describe('XYPad pointer', () => {
  it('moves to the press, follows the pointer up and right, locks an axis under Shift and reports the end once', async () => {
    const { onChange, onChangeEnd, pad } = await mount({ x: 0, y: 0 });

    await pointer(pad, 'pointerdown', { x: -6, y: 4 });
    expect(onChange).toHaveBeenLastCalledWith({ x: -6, y: 4 });

    await pointer(pad, 'pointermove', { x: 2, y: 8 });
    expect(onChange).toHaveBeenLastCalledWith({ x: 2, y: 8 });

    await pointer(pad, 'pointermove', { x: 7, y: 6 }, { shiftKey: true });
    expect(onChange).toHaveBeenLastCalledWith({ x: 7, y: 8 });
    await pointer(pad, 'pointermove', { x: 3, y: -9 }, { shiftKey: true });
    expect(onChange).toHaveBeenLastCalledWith({ x: 2, y: -9 });

    await pointer(pad, 'pointermove', { x: 99, y: 99 });
    expect(onChange).toHaveBeenLastCalledWith({ x: 10, y: 10 });
    expect(onChangeEnd).not.toHaveBeenCalled();

    await pointer(pad, 'pointerup', { x: 99, y: 99 });
    expect(onChangeEnd.mock.calls).toEqual([[{ x: 10, y: 10 }]]);
  });

  it('lands exactly on a named point pressed nearby and announces its name', async () => {
    const { onChange, pad, slider } = await mount({ x: 0, y: 0 });

    await pointer(pad, 'pointerdown', { x: 5, y: -2 }, { offset: 6 });
    await pointer(pad, 'pointermove', { x: 5, y: -2 }, { offset: 8 });
    await pointer(pad, 'pointerup', { x: 5, y: -2 }, { offset: 8 });

    expect(onChange.mock.calls).toEqual([[{ x: 5, y: -2 }]]);
    expect(slider('Structure').getAttribute('aria-valuetext')).toBe('-2, Creative');
  });

  it('restores the stored value on Escape, one beyond the axis included, and ignores the rest of the drag', async () => {
    const { onChange, onChangeEnd, pad } = await mount({ x: 14, y: 3 });
    const outerKeyDown = vi.fn();
    window.addEventListener('keydown', outerKeyDown);

    await pointer(pad, 'pointerdown', { x: -6, y: 4 });
    await act(() => userEvent.keyboard('{Escape}'));
    window.removeEventListener('keydown', outerKeyDown);
    await pointer(pad, 'pointermove', { x: 1, y: 1 });
    await pointer(pad, 'pointerup', { x: 1, y: 1 });

    expect(onChange.mock.calls).toEqual([[{ x: -6, y: 4 }], [{ x: 14, y: 3 }]]);
    expect(onChangeEnd.mock.calls).toEqual([[{ x: 14, y: 3 }]]);
    expect(outerKeyDown).not.toHaveBeenCalled();
  });

  it('resets on double-click', async () => {
    const { onChange, pad } = await mount({ x: 0, y: 0 });

    await act(() => userEvent.dblClick(pad, { position: { x: 30, y: 30 } }));

    expect(onChange).toHaveBeenLastCalledWith(DEFAULT_VALUE);
  });

  it('settles a drag that unmounts', async () => {
    const { onChangeEnd, pad } = await mount({ x: 0, y: 0 });

    await pointer(pad, 'pointerdown', { x: -6, y: 4 });
    await act(() => root?.unmount());
    root = null;

    expect(onChangeEnd.mock.calls).toEqual([[{ x: -6, y: 4 }]]);
  });
});

describe('XYPad keyboard', () => {
  it('is one tab stop whose arrows step each axis and move focus to it', async () => {
    const { onChange, onChangeEnd, slider } = await mount({ x: 14, y: 3 });

    await act(() => userEvent.keyboard('{Tab}'));
    expect(document.activeElement).toBe(slider('Creativity'));

    // Structure alone moves, so the Creativity stored beyond its axis is kept.
    await act(() => userEvent.keyboard('{ArrowUp}'));
    expect(onChange).toHaveBeenLastCalledWith({ x: 14, y: 4 });
    expect(document.activeElement).toBe(slider('Structure'));
    expect(host!.querySelectorAll('[role="slider"][tabindex="0"]')).toHaveLength(1);

    await act(() => userEvent.keyboard('{Shift>}{ArrowDown}{/Shift}'));
    expect(onChange).toHaveBeenLastCalledWith({ x: 14, y: -1 });
    await act(() => userEvent.keyboard('{ArrowLeft}'));
    expect(onChange).toHaveBeenLastCalledWith({ x: 9, y: -1 });
    expect(onChangeEnd).toHaveBeenCalledTimes(3);

    await act(() => userEvent.keyboard('{Home}'));
    expect(onChange).toHaveBeenLastCalledWith(DEFAULT_VALUE);
  });
});
