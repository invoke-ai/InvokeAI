import { Box, ChakraProvider, Text } from '@chakra-ui/react';
import { applyThemeToRoot } from '@theme/applyTheme';
import { compositeColors, getContrastRatio } from '@theme/contrastRatio.testing';
import { system } from '@theme/system';
import { THEMES } from '@theme/themes';
import { act } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

import { LayerRowSurface } from './LayerRowSurface';

let host: HTMLDivElement;
let root: Root;
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

beforeEach(() => {
  document.documentElement.dataset.reduceMotion = 'true';
  host = document.createElement('div');
  document.body.append(host);
  root = createRoot(host);
});

afterEach(async () => {
  await act(() => root.unmount());
  host.remove();
  delete document.documentElement.dataset.reduceMotion;
  applyThemeToRoot('classic');
});

describe('LayerRowSurface', () => {
  it.each(THEMES.map((theme) => theme.id))(
    'keeps muted text at 4.5:1 or more on the selected row in the %s theme',
    async (themeId) => {
      applyThemeToRoot(themeId);
      await act(() =>
        root.render(
          <ChakraProvider value={system}>
            <Box bg="bg.panel" data-testid="panel">
              <LayerRowSurface active="active" depth={0}>
                <Text color="fg.muted">muted</Text>
                <Text color="fg.subtle">subtle</Text>
              </LayerRowSurface>
            </Box>
          </ChakraProvider>
        )
      );
      const panel = getComputedStyle(host.querySelector('[data-testid="panel"]')!).backgroundColor;
      const row = host.querySelector('[data-layer-row-surface]')!;
      const fill = compositeColors(getComputedStyle(row).backgroundColor, panel);
      for (const text of row.querySelectorAll('p')) {
        const color = compositeColors(getComputedStyle(text).color, fill);
        expect(getContrastRatio(color, fill, 1), text.textContent ?? '').toBeGreaterThanOrEqual(4.5);
      }
    }
  );
});
