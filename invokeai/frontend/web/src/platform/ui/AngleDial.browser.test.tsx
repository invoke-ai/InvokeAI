import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import { act, type ComponentProps, useCallback, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it } from 'vitest';

import { AngleDial } from './AngleDial';

type DialProps = Partial<ComponentProps<typeof AngleDial>> & { initial: number };

let host: HTMLDivElement | null = null;
let root: Root | null = null;
const events: string[] = [];
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
  events.length = 0;
});

const ControlledDial = ({ initial, ...props }: DialProps) => {
  const [value, setValue] = useState(initial);
  const onChange = useCallback((next: number) => {
    events.push(`change:${next}`);
    setValue(next);
  }, []);
  const onChangeEnd = useCallback((next: number) => events.push(`end:${next}`), []);

  return <AngleDial label="Angle" {...props} value={value} onChange={onChange} onChangeEnd={onChangeEnd} />;
};

const mount = async (props: DialProps) => {
  host = document.createElement('div');
  host.style.padding = '100px';
  document.body.append(host);
  root = createRoot(host);
  await act(() =>
    root?.render(
      <ChakraProvider value={system}>
        <ControlledDial {...props} />
      </ChakraProvider>
    )
  );
  const slider = host.querySelector<HTMLElement>('[role="slider"]')!;
  const dial = slider.parentElement!;
  /** Fires at `degrees` clockwise from 12 o'clock around the dial, `radius` px out. */
  const pointer = (type: string, degrees: number, radius = 40, init: PointerEventInit = {}) => {
    const rect = dial.getBoundingClientRect();
    const radians = (degrees * Math.PI) / 180;
    return act(() =>
      (type === 'pointerdown' ? dial : window).dispatchEvent(
        new PointerEvent(type, {
          bubbles: true,
          button: 0,
          clientX: rect.left + rect.width / 2 + Math.sin(radians) * radius,
          clientY: rect.top + rect.height / 2 - Math.cos(radians) * radius,
          ...init,
        })
      )
    );
  };
  const key = (name: string, init: KeyboardEventInit = {}, type = 'keydown') =>
    act(() => slider.dispatchEvent(new KeyboardEvent(type, { bubbles: true, cancelable: true, key: name, ...init })));

  return { key, pointer, slider, take: () => events.splice(0) };
};

describe('AngleDial', () => {
  it('turns relative to where the drag began, through 0 both ways, and settles once', async () => {
    const { pointer, slider, take } = await mount({ initial: 350 });

    await pointer('pointerdown', 90, 10);
    expect(take()).toEqual([]);
    await pointer('pointermove', 110);
    await pointer('pointermove', 80);
    await pointer('pointerup', 80);

    expect(take()).toEqual(['change:10', 'change:340', 'end:340']);
    expect(slider.getAttribute('aria-valuetext')).toBe('340°');
  });

  it('snaps to 15 degrees while Shift is held, as soon as it is pressed or released', async () => {
    const { key, pointer, take } = await mount({ initial: 0 });

    await pointer('pointerdown', 0, 10);
    await pointer('pointermove', 50);
    await key('Shift');
    await key('Shift', {}, 'keyup');
    await pointer('pointermove', 97, 40, { shiftKey: true });
    await pointer('pointerup', 97);

    expect(take()).toEqual(['change:50', 'change:45', 'change:50', 'change:90', 'end:90']);
  });

  it('points the needle at a click, and resets on double-click or Delete', async () => {
    const { key, pointer, slider, take } = await mount({ defaultValue: 0, initial: 10 });

    await pointer('pointerdown', 200, 10);
    await pointer('pointerup', 200, 10);
    expect(take()).toEqual(['change:200', 'end:200']);
    await act(() => slider.dispatchEvent(new MouseEvent('dblclick', { bubbles: true })));
    expect(take()).toEqual(['change:0', 'end:0']);
    await key('ArrowLeft');
    await key('ArrowLeft', {}, 'keyup');
    await key('Delete');
    expect(take()).toEqual(['change:359', 'end:359', 'change:0', 'end:0']);
  });

  it('gives back the exact stored angle on Escape, without the key reaching the canvas', async () => {
    const { key, pointer, take } = await mount({ initial: -45.5 });
    const heard: string[] = [];
    const listener = (event: KeyboardEvent) => heard.push(event.key);
    window.addEventListener('keydown', listener);

    await pointer('pointerdown', 0, 10);
    await pointer('pointermove', 90);
    await key('Escape');
    await pointer('pointermove', 120);
    window.removeEventListener('keydown', listener);

    expect(take()).toEqual(['change:45', 'change:-45.5', 'end:-45.5']);
    expect(heard).toEqual([]);
  });

  it('steps held keys as one gesture, coarse keys landing on multiples of 15, in the signed range', async () => {
    const { key, slider, take } = await mount({ initial: 179, signed: true });

    await key('ArrowUp');
    await key('ArrowUp', { repeat: true });
    await key('ArrowUp', {}, 'keyup');
    await key('PageUp');
    await key('PageUp', {}, 'keyup');
    await key('Home');
    await key('Home', {}, 'keyup');

    expect(take()).toEqual(['change:180', 'change:-179', 'end:-179', 'change:-165', 'end:-165', 'change:0', 'end:0']);
    expect(slider.getAttribute('aria-valuenow')).toBe('0');
  });

  it('settles a drag when it unmounts', async () => {
    const { pointer, take } = await mount({ initial: 0 });

    await pointer('pointerdown', 0, 10);
    await pointer('pointermove', 30);
    await act(() => root?.render(null));

    expect(take()).toEqual(['change:30', 'end:30']);
  });
});
