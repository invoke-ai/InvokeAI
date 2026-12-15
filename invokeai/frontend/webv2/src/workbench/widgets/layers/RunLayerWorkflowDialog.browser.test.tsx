import type { WorkflowImageBinding } from '@features/workflow/graph';
import type * as CanvasOperationsModule from '@workbench/canvas-operations/api';
import type * as WorkbenchContextModule from '@workbench/WorkbenchContext';

import { ChakraProvider } from '@chakra-ui/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { system } from '@theme/system';
import { act, type ComponentProps } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, it, vi } from 'vitest';
import { page } from 'vitest/browser';

import { RunLayerWorkflowDialog } from './RunLayerWorkflowDialog';

type DialogProps = ComponentProps<typeof RunLayerWorkflowDialog>;

const mocks = vi.hoisted(() => ({
  upload: vi.fn((_blob: Blob, _signal?: AbortSignal) => new Promise<never>(() => {})),
}));

vi.mock('@workbench/canvas-operations/api', async (importOriginal) => ({
  ...(await importOriginal<typeof CanvasOperationsModule>()),
  getCanvasOperations: () => ({ uploadIntermediate: mocks.upload }),
}));
vi.mock('@workbench/WorkbenchContext', async (importOriginal) => ({
  ...(await importOriginal<typeof WorkbenchContextModule>()),
  useActiveProjectSelector: (selector: (project: { id: string }) => unknown) => selector({ id: 'project' }),
  useOptionalWorkbenchCommands: () => ({ notifications: { add: vi.fn() } }),
  useWorkbenchCommands: () => ({ notifications: { add: vi.fn() } }),
  useWorkbenchQueries: () => ({ getProject: vi.fn() }),
}));
vi.mock('react-i18next', () => ({ useTranslation: () => ({ t: (key: string) => key }) }));
(globalThis as typeof globalThis & { IS_REACT_ACT_ENVIRONMENT: boolean }).IS_REACT_ACT_ENVIRONMENT = true;

const input: WorkflowImageBinding = { fieldName: 'image', label: 'Input', nodeId: 'input' };
const inputs = [input];
const availability = {
  canRunWorkflow: true,
  document: { id: 'workflow', name: 'Blur' },
  getRunnableInputs: () => inputs,
  hasWorkflowBindings: true,
  outputs: [{ fieldName: 'image', label: 'Output', nodeId: 'output' }],
} as unknown as DialogProps['catalog']['active'];
const catalog = { active: availability, choices: [availability], canRunWorkflow: true, hasWorkflowBindings: true };
const engine = {
  exports: {
    exportBakedLayerBlob: () => Promise.resolve({ blob: new Blob(['pixels']), guard: {}, rect: {}, status: 'ok' }),
    isLayerExportGuardCurrent: () => true,
  },
} as unknown as DialogProps['engine'];
const noop = () => undefined;

it('keeps a started run alive until the dialog unmounts', async () => {
  const host = document.createElement('div');
  document.body.append(host);
  const root = createRoot(host);
  const queryClient = new QueryClient();

  await act(() =>
    root.render(
      <QueryClientProvider client={queryClient}>
        <ChakraProvider value={system}>
          <RunLayerWorkflowDialog catalog={catalog} engine={engine} isOpen layerId="layer" onClose={noop} />
        </ChakraProvider>
      </QueryClientProvider>
    )
  );
  await act(() => page.getByRole('button', { name: 'widgets.layers.runWorkflow.run', exact: true }).click());

  await expect.element(page.getByRole('status')).toHaveTextContent('widgets.layers.runWorkflow.running');
  await expect.poll(() => mocks.upload).toHaveBeenCalledOnce();
  const signal = mocks.upload.mock.calls[0]![1]!;
  expect(signal.aborted).toBe(false);

  await act(() => root.unmount());
  host.remove();
  expect(signal.aborted).toBe(true);
});
