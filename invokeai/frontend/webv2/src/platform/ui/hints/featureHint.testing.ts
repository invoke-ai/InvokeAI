import { act } from 'react';
import { userEvent } from 'vitest/browser';

const FRAME_MS = 16;
const STABLE_FRAMES = 3;

const nextFrame = (): Promise<void> =>
  act(async () => {
    await new Promise<void>((resolve) => {
      globalThis.setTimeout(resolve, FRAME_MS);
    });
  });

/** The help button a hinted label renders; it shows only while its field is hovered. */
export const getHintButton = (within: ParentNode): HTMLElement | null =>
  within.querySelector<HTMLElement>('[data-feature-hint-button]');

/** The open card, which portals out of the test host. */
export const getHintCard = (): HTMLElement | null => document.querySelector<HTMLElement>('[data-feature-hint-card]');

/** Hover the button's field to reveal it, then press it. */
export const pressHintButton = async (button: HTMLElement): Promise<void> => {
  await act(() =>
    userEvent.hover(
      button.closest('[data-feature-hint-field]') ?? button.closest('[data-feature-hint-anchor]')!.parentElement!
    )
  );
  await act(() => userEvent.click(button));
};

/** Press a hint button and wait until its card has opened and stopped moving; resolves to the card's rect. */
export const openHintCard = async (button: HTMLElement, timeoutMs = 5000): Promise<DOMRect> => {
  await pressHintButton(button);

  const deadline = Date.now() + timeoutMs;
  let last: DOMRect | null = null;
  let stableFrames = 0;

  while (stableFrames < STABLE_FRAMES) {
    if (Date.now() > deadline) {
      throw new Error(`Timed out after ${timeoutMs}ms waiting for the hint card to open and settle`);
    }

    await nextFrame();

    const rect = getHintCard()?.getBoundingClientRect() ?? null;
    const isSame = rect !== null && last !== null && rect.x === last.x && rect.y === last.y;

    stableFrames = isSame ? stableFrames + 1 : 0;
    last = rect;
  }

  return last!;
};
