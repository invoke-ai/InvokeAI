import type { SelectValueChangeDetails } from '@chakra-ui/react';
import type { ProjectGraphState } from '@features/workflow/contracts';
import type { CanvasExportCapability, CanvasLayerCapability } from '@workbench/canvas-engine/api';
import type { FormEvent } from 'react';

import { createListCollection, Portal, Stack, Text } from '@chakra-ui/react';
import { galleryDurability, galleryImages } from '@features/gallery';
import { invalidateGalleryItems } from '@features/gallery/queries';
import { runUtilityGraph } from '@features/queue/utility';
import {
  buildLayerWorkflowGraph,
  getDefaultLayerWorkflowSelection,
  getLayerWorkflowInputs,
  getLayerWorkflowOutputs,
  getRunnableLayerWorkflowInputs,
  reconcileLayerWorkflowSelection,
  type GetRunnableLayerWorkflowInputs,
  type LayerWorkflowSelection,
  type WorkflowImageBinding,
} from '@features/workflow/graph';
import {
  getInvocationTemplatesSnapshot,
  useInvocationTemplatesSnapshot,
  type InvocationTemplatesSnapshot,
} from '@features/workflow/react';
import { createUuid } from '@platform/browser/randomUuid';
import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { socketHub } from '@platform/transport/socketHub';
import { Button, CloseButton, Field, Select } from '@platform/ui';
import { Dialog } from '@platform/ui/Dialog';
import { useQueryClient } from '@tanstack/react-query';
import { getCanvasOperations } from '@workbench/canvas-operations/api';
import { findProjectWorkflow } from '@workbench/projectWorkflows';
import { useNotify } from '@workbench/useNotify';
import { describeAdjustmentRefusal } from '@workbench/widgets/canvas/useStructuralCommit';
import { useActiveProjectSelector, useWorkbenchCommands, useWorkbenchQueries } from '@workbench/WorkbenchContext';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { createLayerActionSession } from './layerActionSession';
import {
  reserveLayerWorkflowSeeds,
  runLayerWorkflow,
  type LayerWorkflowDestination,
  type LayerWorkflowFailureStage,
  type RunLayerWorkflowResult,
} from './runLayerWorkflow';

const SELECT_POSITIONING = { placement: 'bottom-start', sameWidth: true } as const;
const EMPTY_BINDINGS: readonly WorkflowImageBinding[] = [];

const bindingKey = (binding: WorkflowImageBinding): string => JSON.stringify([binding.nodeId, binding.fieldName]);
const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

export interface LayerWorkflowAvailability {
  canRunWorkflow: boolean;
  document: ProjectGraphState;
  getRunnableInputs(output: WorkflowImageBinding): readonly WorkflowImageBinding[];
  hasWorkflowBindings: boolean;
  outputs: readonly WorkflowImageBinding[];
  templatesSnapshot: InvocationTemplatesSnapshot;
}

/** Readiness probes cached by the shared graph/template identities, so a long layer list does them once. */
const availabilityCache = new WeakMap<
  ProjectGraphState,
  WeakMap<InvocationTemplatesSnapshot, LayerWorkflowAvailability>
>();

const getLayerWorkflowAvailability = (
  document: ProjectGraphState,
  templatesSnapshot: InvocationTemplatesSnapshot
): LayerWorkflowAvailability => {
  let byTemplates = availabilityCache.get(document);

  if (!byTemplates) {
    byTemplates = new WeakMap();
    availabilityCache.set(document, byTemplates);
  }

  const cached = byTemplates.get(templatesSnapshot);

  if (cached) {
    return cached;
  }

  const inputs =
    templatesSnapshot.status === 'loaded'
      ? getLayerWorkflowInputs(document, templatesSnapshot.templates)
      : EMPTY_BINDINGS;
  const outputs =
    templatesSnapshot.status === 'loaded'
      ? getLayerWorkflowOutputs(document, templatesSnapshot.templates)
      : EMPTY_BINDINGS;
  const runnableByOutput = new Map<string, readonly WorkflowImageBinding[]>();

  const getRunnableInputs = (output: WorkflowImageBinding): readonly WorkflowImageBinding[] => {
    const key = bindingKey(output);
    let runnable = runnableByOutput.get(key);
    if (!runnable) {
      runnable = getRunnableLayerWorkflowInputs(document, templatesSnapshot, output);
      runnableByOutput.set(key, runnable);
    }
    return runnable;
  };

  const availability: LayerWorkflowAvailability = {
    get canRunWorkflow() {
      return inputs.length > 0 && outputs.some((output) => getRunnableInputs(output).length > 0);
    },
    document,
    getRunnableInputs,
    hasWorkflowBindings: inputs.length > 0 && outputs.length > 0,
    outputs,
    templatesSnapshot,
  };

  byTemplates.set(templatesSnapshot, availability);
  return availability;
};

export const useLayerWorkflowAvailability = () => {
  const workflows = useActiveProjectSelector((project) => project.workflows);
  const templatesSnapshot = useInvocationTemplatesSnapshot();

  return useMemo(() => {
    const choices = workflows.entries.map(({ document }) => getLayerWorkflowAvailability(document, templatesSnapshot));
    const active = choices.find(({ document }) => document.id === workflows.activeWorkflowId) ?? choices[0]!;
    return {
      active,
      canRunWorkflow: active.canRunWorkflow || choices.some((choice) => choice.canRunWorkflow),
      choices,
      hasWorkflowBindings: choices.some((choice) => choice.hasWorkflowBindings),
    };
  }, [workflows, templatesSnapshot]);
};

interface RunLayerWorkflowDialogProps {
  catalog: ReturnType<typeof useLayerWorkflowAvailability>;
  engine: { readonly exports: CanvasExportCapability; readonly layers: CanvasLayerCapability } | null;
  isOpen: boolean;
  layerId: string;
  onClose(): void;
  /** After the close animation; a host may remount the dialog here so its next open starts fresh. */
  onExitComplete?(): void;
}

interface SelectionState {
  availability: LayerWorkflowAvailability;
  selection: LayerWorkflowSelection;
}

const createDefaultSelection = (availability: LayerWorkflowAvailability): LayerWorkflowSelection =>
  getDefaultLayerWorkflowSelection(availability.outputs, availability.getRunnableInputs);

export const reconcileLayerWorkflowDialogSelection = (
  current: LayerWorkflowSelection,
  outputs: readonly WorkflowImageBinding[],
  getRunnableInputs: GetRunnableLayerWorkflowInputs
): LayerWorkflowSelection => {
  const selectedOutput = current.output;
  const currentOutput = selectedOutput
    ? outputs.find((output) => bindingKey(output) === bindingKey(selectedOutput))
    : undefined;

  if (currentOutput) {
    return reconcileLayerWorkflowSelection(current, currentOutput, getRunnableInputs(currentOutput));
  }

  return {
    ...getDefaultLayerWorkflowSelection(outputs, getRunnableInputs),
    destination: current.destination,
  };
};

const SUCCESS_KEYS: Record<LayerWorkflowDestination, string> = {
  'copy-raster': 'widgets.layers.runWorkflow.copySuccess',
  gallery: 'widgets.layers.runWorkflow.gallerySuccess',
  replace: 'widgets.layers.runWorkflow.replaceSuccess',
  staging: 'widgets.layers.runWorkflow.stagingSuccess',
};

const FAILURE_KEYS: Record<
  Exclude<RunLayerWorkflowResult['status'], 'completed' | 'failed' | 'adjustment-refused'>,
  string
> = {
  aborted: 'widgets.layers.runWorkflow.aborted',
  busy: 'widgets.layers.runWorkflow.busy',
  disabled: 'widgets.layers.runWorkflow.disabled',
  empty: 'widgets.layers.runWorkflow.empty',
  locked: 'widgets.layers.runWorkflow.locked',
  missing: 'widgets.layers.runWorkflow.missing',
  'not-ready': 'widgets.layers.runWorkflow.notReady',
  'over-budget': 'widgets.layers.runWorkflow.overBudget',
  stale: 'widgets.layers.runWorkflow.stale',
  'workflow-changed': 'widgets.layers.runWorkflow.workflowChanged',
  unreadable: 'widgets.layers.runWorkflow.unreadable',
  unsupported: 'widgets.layers.runWorkflow.unsupported',
};

export const getLayerWorkflowFailureKey = (stage: LayerWorkflowFailureStage): string => {
  switch (stage) {
    case 'graph':
      return 'widgets.layers.runWorkflow.graphFailure';
    case 'hydrate':
      return 'widgets.layers.runWorkflow.hydrationFailure';
    case 'durability':
      return 'widgets.layers.runWorkflow.durabilityFailure';
    default:
      return 'widgets.layers.runWorkflow.failed';
  }
};

export const RunLayerWorkflowDialog = ({
  catalog,
  engine,
  isOpen,
  layerId,
  onClose,
  onExitComplete,
}: RunLayerWorkflowDialogProps) => {
  const { t } = useTranslation();
  const notify = useNotify();
  const { canvas, workflows } = useWorkbenchCommands();
  const queryClient = useQueryClient();
  const projectId = useActiveProjectSelector((project) => project.id);
  const queries = useWorkbenchQueries();
  const [session] = useState(createLayerActionSession);
  const [selectionState, setSelectionState] = useState<SelectionState>(() => ({
    availability: catalog.active,
    selection: createDefaultSelection(catalog.active),
  }));
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const selected = catalog.choices.find(({ document }) => document.id === selectionState.availability.document.id);
  const availability = selected ?? selectionState.availability;
  const workflowId = availability.document.id;

  let selection = selectionState.selection;

  if (selectionState.availability !== availability) {
    selection =
      selectionState.availability.document.id === workflowId
        ? reconcileLayerWorkflowDialogSelection(selection, availability.outputs, availability.getRunnableInputs)
        : { ...createDefaultSelection(availability), destination: selection.destination };
    setSelectionState({ availability, selection });
  }

  const runnableInputs = selection.output ? availability.getRunnableInputs(selection.output) : EMPTY_BINDINGS;
  const workflowCollection = useMemo(
    () =>
      createListCollection({
        items: catalog.choices.map(({ document }) => ({
          label: document.name.trim() || t('workflowLibrary.untitled'),
          value: document.id,
        })),
      }),
    [catalog.choices, t]
  );
  const workflowValue = useMemo(() => (selected ? [selected.document.id] : []), [selected]);
  const handleWorkflowChange = useCallback(
    ({ value }: SelectValueChangeDetails) => {
      const next = catalog.choices.find(({ document }) => document.id === value[0]);
      if (!next) {
        return;
      }
      setSelectionState((current) => ({
        availability: next,
        selection: { ...createDefaultSelection(next), destination: current.selection.destination },
      }));
      setError(null);
    },
    [catalog.choices]
  );
  const inputCollection = useMemo(
    () =>
      createListCollection({
        items: runnableInputs.map((binding) => ({ label: binding.label, value: bindingKey(binding) })),
      }),
    [runnableInputs]
  );
  const outputCollection = useMemo(
    () =>
      createListCollection({
        items: availability.outputs.map((binding) => ({ label: binding.label, value: bindingKey(binding) })),
      }),
    [availability.outputs]
  );
  const destinationCollection = useMemo(
    () =>
      createListCollection<{ label: string; value: LayerWorkflowDestination }>({
        items: [
          { label: t('widgets.layers.runWorkflow.gallery'), value: 'gallery' },
          { label: t('widgets.layers.runWorkflow.staging'), value: 'staging' },
          { label: t('widgets.layers.runWorkflow.replace'), value: 'replace' },
          { label: t('widgets.layers.runWorkflow.copyRaster'), value: 'copy-raster' },
        ],
      }),
    [t]
  );
  const inputValue = useMemo(() => (selection.input ? [bindingKey(selection.input)] : []), [selection.input]);
  const outputValue = useMemo(() => (selection.output ? [bindingKey(selection.output)] : []), [selection.output]);
  const destinationValue = useMemo(() => [selection.destination], [selection.destination]);

  const close = useCallback(() => {
    session.cancel();
    onClose();
  }, [onClose, session]);

  const formRef = useCallback(
    (node: HTMLFormElement | null) => {
      if (!node) {
        return;
      }
      return () => {
        session.cancel();
      };
    },
    [session]
  );

  const handleOpenChange = useCallback(
    ({ open }: { open: boolean }) => {
      if (!open) {
        close();
      }
    },
    [close]
  );

  const handleInputChange = useCallback(
    ({ value }: SelectValueChangeDetails) => {
      const input = runnableInputs.find((binding) => bindingKey(binding) === value[0]);

      if (!input) {
        return;
      }

      setSelectionState((current) => ({
        availability,
        selection: { ...current.selection, input },
      }));
      setError(null);
    },
    [availability, runnableInputs]
  );

  const handleOutputChange = useCallback(
    ({ value }: SelectValueChangeDetails) => {
      const output = availability.outputs.find((binding) => bindingKey(binding) === value[0]);

      if (!output) {
        return;
      }

      setSelectionState((current) => ({
        availability,
        selection: reconcileLayerWorkflowSelection(current.selection, output, availability.getRunnableInputs(output)),
      }));
      setError(null);
    },
    [availability]
  );

  const handleDestinationChange = useCallback(
    ({ value }: SelectValueChangeDetails) => {
      const destination = value[0] as LayerWorkflowDestination | undefined;

      if (!destination || !destinationCollection.items.some((item) => item.value === destination)) {
        return;
      }

      setSelectionState((current) => ({
        availability,
        selection: { ...current.selection, destination },
      }));
      setError(null);
    },
    [availability, destinationCollection.items]
  );

  const runContext = useMemo(
    () => ({
      availability,
      close,
      canvas,
      engine,
      layerId,
      notify,
      projectId,
      queryClient,
      selection,
      session,
      t,
      workflows,
    }),
    [availability, canvas, close, engine, layerId, notify, projectId, queryClient, selection, session, t, workflows]
  );

  const run = useCallback(async (): Promise<void> => {
    const {
      availability,
      canvas,
      close,
      engine,
      layerId,
      notify,
      projectId,
      queryClient,
      selection,
      session,
      t,
      workflows,
    } = runContext;
    const { input, output } = selection;

    if (!engine || !selected || !input || !output) {
      return;
    }

    const request = session.begin();

    if (!request) {
      return;
    }

    const owner = captureAccountScope();
    const destination = selection.destination;
    setError(null);
    setIsRunning(true);

    try {
      const operations = getCanvasOperations(engine);
      const result = await runLayerWorkflow({
        deps: {
          advanceSeeds: (advances) =>
            workflows.editGraph({ advances, type: 'advanceSeedFields' }, { projectId, workflowId }),
          appendStaging: (targetProjectId, candidate) =>
            canvas.appendStagingCandidate({ candidate, projectId: targetProjectId }),
          buildGraph: buildLayerWorkflowGraph,
          commitGenerated: (options) => engine.layers.commitGeneratedImageResult(options),
          createRequestId: createUuid,
          exportLayer: (targetLayerId) => engine.exports.exportBakedLayerBlob(targetLayerId, { includeDisabled: true }),
          getImage: galleryImages.resolve,
          isWorkflowCurrent: () => {
            const project = queries.getProject(projectId);
            return (
              !!project &&
              findProjectWorkflow(project, workflowId)?.document === availability.document &&
              getInvocationTemplatesSnapshot() === availability.templatesSnapshot
            );
          },
          isGuardCurrent: (guard) => engine.exports.isLayerExportGuardCurrent(guard),
          makeDurable: galleryDurability.makeCanvasAsset,
          reserveSeeds: () => reserveLayerWorkflowSeeds(availability.document, availability.templatesSnapshot),
          runGraph: (options) => runUtilityGraph({ ...options, hub: socketHub }),
          saveToGallery: galleryDurability.save,
          touchGallery: () => {
            if (isAccountScopeCurrent(owner)) {
              void invalidateGalleryItems(queryClient, owner);
            }
          },
          uploadIntermediate: (blob, signal) => {
            if (signal?.aborted) {
              throw new DOMException('Layer workflow aborted', 'AbortError');
            }
            return operations.uploadIntermediate(blob, signal);
          },
        },
        destination,
        document: availability.document,
        input,
        layerId,
        output,
        projectId,
        signal: request.signal,
        templatesSnapshot: availability.templatesSnapshot,
      });

      if (!session.isCurrent(request.token)) {
        return;
      }

      if (result.status === 'completed') {
        notify.success(t(SUCCESS_KEYS[destination]));
        close();
        return;
      }

      if (result.status === 'failed') {
        setError(t(getLayerWorkflowFailureKey(result.stage), { message: result.message }));
        return;
      }

      setError(
        result.status === 'adjustment-refused' ? describeAdjustmentRefusal(result, t) : t(FAILURE_KEYS[result.status])
      );
    } catch (error) {
      if (session.isCurrent(request.token)) {
        setError(t('widgets.layers.runWorkflow.failed', { message: messageOf(error) }));
      }
    } finally {
      if (session.isCurrent(request.token)) {
        setIsRunning(false);
      }
      session.finish(request.token);
    }
  }, [queries, runContext, selected, workflowId]);

  const handleSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      void run();
    },
    [run]
  );

  const readinessMessage = !selected
    ? t('widgets.layers.runWorkflow.workflowRemoved')
    : !availability.hasWorkflowBindings
      ? t('widgets.layers.runWorkflow.noBindings')
      : !availability.canRunWorkflow || (selection.output && runnableInputs.length === 0)
        ? t('widgets.layers.runWorkflow.notReady')
        : null;
  const canRun = engine !== null && !isRunning && !!selection.input && !!selection.output && !readinessMessage;

  return (
    <Dialog.Root
      lazyMount
      open={isOpen}
      size="sm"
      unmountOnExit
      onExitComplete={onExitComplete}
      onOpenChange={handleOpenChange}
    >
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <form ref={formRef} onSubmit={handleSubmit}>
              <Dialog.Header>
                <Dialog.Title>{t('widgets.layers.runWorkflow.title')}</Dialog.Title>
              </Dialog.Header>
              <Dialog.Body>
                <Stack gap="4">
                  <Field id="layer-workflow-document" label={t('widgets.layers.runWorkflow.workflow')}>
                    <Select
                      collection={workflowCollection}
                      disabled={isRunning || (!!selected && workflowCollection.items.length === 1)}
                      portalled={false}
                      positioning={SELECT_POSITIONING}
                      size="lg"
                      value={workflowValue}
                      valueText={selected ? undefined : t('widgets.layers.runWorkflow.chooseWorkflow')}
                      onValueChange={handleWorkflowChange}
                    />
                  </Field>
                  {selected ? (
                    <>
                      <Field id="layer-workflow-output" label={t('widgets.layers.runWorkflow.output')}>
                        {availability.outputs.length === 1 && selection.output ? (
                          <Text fontSize="md">{selection.output.label}</Text>
                        ) : (
                          <Select
                            aria-label={t('widgets.layers.runWorkflow.output')}
                            collection={outputCollection}
                            disabled={isRunning || availability.outputs.length === 0}
                            portalled={false}
                            positioning={SELECT_POSITIONING}
                            size="lg"
                            value={outputValue}
                            valueText={selection.output?.label ?? t('widgets.layers.runWorkflow.chooseOutput')}
                            onValueChange={handleOutputChange}
                          />
                        )}
                      </Field>
                      <Field id="layer-workflow-input" label={t('widgets.layers.runWorkflow.input')}>
                        {runnableInputs.length === 1 && selection.input ? (
                          <Text fontSize="md">{selection.input.label}</Text>
                        ) : (
                          <Select
                            aria-label={t('widgets.layers.runWorkflow.input')}
                            collection={inputCollection}
                            disabled={isRunning || runnableInputs.length === 0}
                            portalled={false}
                            positioning={SELECT_POSITIONING}
                            size="lg"
                            value={inputValue}
                            valueText={selection.input?.label ?? t('widgets.layers.runWorkflow.chooseInput')}
                            onValueChange={handleInputChange}
                          />
                        )}
                      </Field>
                      <Field id="layer-workflow-destination" label={t('widgets.layers.runWorkflow.destination')}>
                        <Select
                          aria-label={t('widgets.layers.runWorkflow.destination')}
                          collection={destinationCollection}
                          disabled={isRunning}
                          portalled={false}
                          positioning={SELECT_POSITIONING}
                          size="lg"
                          value={destinationValue}
                          onValueChange={handleDestinationChange}
                        />
                      </Field>
                    </>
                  ) : null}
                  {readinessMessage ? (
                    <Text color="fg.error" fontSize="md" role="alert">
                      {readinessMessage}
                    </Text>
                  ) : null}
                  {error ? (
                    <Text color="fg.error" fontSize="md" role="alert">
                      {error}
                    </Text>
                  ) : null}
                  {isRunning ? (
                    <Text color="fg.muted" fontSize="md" role="status">
                      {t('widgets.layers.runWorkflow.running')}
                    </Text>
                  ) : null}
                </Stack>
              </Dialog.Body>
              <Dialog.Footer>
                <Button type="button" variant="ghost" onClick={close}>
                  {t('widgets.layers.runWorkflow.cancel')}
                </Button>
                <Button disabled={!canRun} loading={isRunning} type="submit" variant="solid">
                  {t('widgets.layers.runWorkflow.run')}
                </Button>
              </Dialog.Footer>
            </form>
            <Dialog.CloseTrigger asChild>
              <CloseButton aria-label={t('widgets.layers.runWorkflow.cancel')} />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
