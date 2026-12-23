import type { SocketHub } from '@platform/transport/socketHub';
import type { WorkbenchCommands, WorkbenchQueries } from '@workbench/workbenchStore';
import type { TFunction } from 'i18next';

import { getProjectWidgetValues } from '@workbench/widgetState';

import type { PendingRecallEvent, RecallRevealContext, RecallRuntime } from './recallEventRuntime';

import { executeRecallParameters } from './executeRecallParameters';
import { bringRecallWidgetToFront, createRecallEventRuntime, submitRecallInvocation } from './recallEventRuntime';
import { isRecallParametersUpdatedEvent, type RecallParameterSkip } from './recallParameters';

// Without these a generation would be a different picture, so a requested generation is refused instead.
const REFUSING_SKIPS = new Set(['control_layers', 'ip_adapters', 'model', 'reference_images']);

/** Apply `recall_parameters_updated` events to their arrival-time project's Generate panel. */
export const createRecallParametersRuntime = ({
  commands,
  getSessionUserId,
  hub,
  queries,
  replay,
  reveal,
  t,
}: {
  commands: Pick<WorkbenchCommands, 'generation' | 'notifications' | 'widgets' | 'canvas'>;
  getSessionUserId?: () => string | null;
  hub: Pick<SocketHub, 'emit' | 'on'>;
  queries: Pick<WorkbenchQueries, 'getProject' | 'getSnapshot'>;
  replay?: readonly PendingRecallEvent[];
  reveal: RecallRevealContext;
  /** Resolves against the current language at call time; captured once, at attach. */
  t: TFunction;
}): RecallRuntime =>
  createRecallEventRuntime({
    apply: async ({ invoke_id: invokeId, parameters }, context) => {
      const { models, owner, projectId } = context;
      // Set by `onResolved`; null when the recall ended before resolving.
      const resolution: { appliesSettings: boolean; skipped: readonly RecallParameterSkip[] | null } = {
        appliesSettings: false,
        skipped: null,
      };
      const applied = await executeRecallParameters({
        commands,
        // A requested generation must never change the canvas; canvas-only settings refuse it instead.
        canvasTarget: invokeId
          ? undefined
          : { commands, projectId, getProject: () => queries.getProject(projectId) ?? null },
        t,
        getGenerateValues: () => {
          const project = queries.getProject(projectId);
          return project ? getProjectWidgetValues(project, 'generate') : null;
        },
        models,
        onResolved: (skipped, appliesSettings) => {
          resolution.skipped = skipped;
          resolution.appliesSettings = appliesSettings;
        },
        owner,
        parameters,
        projectId,
      });

      if (applied) {
        bringRecallWidgetToFront({ commands, owner, projectId, queries, reveal, typeId: 'generate' });
      }
      if (!invokeId) {
        return;
      }
      // Fail closed: submit only on a recall that resolved and then applied, or resolved to nothing to apply. Anything
      // else (an error, a closed project) would generate from the panel's previous settings.
      const { appliesSettings, skipped } = resolution;
      if (skipped === null || (appliesSettings && !applied)) {
        context.failInvoke('failed');
        return;
      }
      // Generates with what applied; only a missing model or image refuses, and the rest is reported as adjusted.
      const skips = skipped.map(({ detail, key, reason }) => ({
        field: key,
        reason: detail ? `${reason}: ${detail}` : reason,
      }));
      const refused = skips.filter(({ field }) => REFUSING_SKIPS.has(field));
      if (refused.length > 0) {
        context.failInvoke('not_applied', refused);
        return;
      }
      await submitRecallInvocation({
        adjusted: skips,
        commands,
        context,
        ...(typeof parameters.invoke_destination === 'string' ? { destination: parameters.invoke_destination } : {}),
        invokeId,
        queries,
        sourceId: 'generate',
        t,
      });
    },
    area: 'recall-parameters',
    commands,
    eventName: 'recall_parameters_updated',
    getSessionUserId,
    hub,
    isEvent: isRecallParametersUpdatedEvent,
    queries,
    replay,
  });
