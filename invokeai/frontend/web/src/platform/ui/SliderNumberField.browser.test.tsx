import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { SliderNumberField } from './SliderNumberField';

let host: HTMLDivElement | null = null;
let root: Root | null = null;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

afterEach(async () => {
  await act(() => root?.unmount());
  host?.remove();
  host = null;
  root = null;
});

const mount = async (element: React.ReactElement): Promise<HTMLDivElement> => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);

  await act(() => {
    root?.render(<ChakraProvider value={system}>{element}</ChakraProvider>);
  });

  return host;
};

describe('SliderNumberField', () => {
  it('clamps the slider thumb to max while the input keeps showing a stored value above it', async () => {
    const hosted = await mount(
      <SliderNumberField ariaLabel="Steps" max={100} min={1} step={1} value={150} onChange={vi.fn()} />
    );

    const input = hosted.querySelector<HTMLInputElement>('input[aria-label="Steps"]');
    // Select by role=slider; the shared tooltip trigger overwrites thumb data attributes.
    const thumb = hosted.querySelector('[role="slider"]');

    expect(input?.value).toBe('150');
    expect(thumb?.getAttribute('aria-valuenow')).toBe('100');
  });
});
