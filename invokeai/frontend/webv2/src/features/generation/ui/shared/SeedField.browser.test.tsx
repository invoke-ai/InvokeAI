/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type { SeedMode } from '@platform/core/seed';

import { ChakraProvider } from '@chakra-ui/react';
import { system } from '@theme/system';
import { act, useState } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, expect, it } from 'vitest';

import { SeedField } from './SeedField';

(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

let host: HTMLDivElement;
let root: Root;

beforeEach(() => {
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
});

const Host = () => {
  const [seedMode, setSeedMode] = useState<SeedMode>('fixed');

  return (
    <SeedField
      batchCount={3}
      label="Seed"
      seed={42}
      seedMode={seedMode}
      onCommit={(patch) => {
        if (patch.seedMode) {
          setSeedMode(patch.seedMode);
        }
      }}
    />
  );
};

it('warns that a fixed seed repeats every iteration, and its fix hands focus to the seed it now steps from', async () => {
  await act(() =>
    root.render(
      <ChakraProvider value={system}>
        <Host />
      </ChakraProvider>
    )
  );

  expect(host.querySelector('[role="status"]')?.textContent).toContain('common.seedIdenticalIterations');

  const fix = [...host.querySelectorAll('button')].find((button) => button.textContent === 'common.seedUseIncrement');
  await act(() => fix?.click());

  expect(host.querySelector('[role="status"]')?.textContent).toBe('');
  expect(document.activeElement).toBe(host.querySelector('input[aria-label="Seed"]'));
});
