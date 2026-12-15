import { getWidgetHosts } from '@workbench/widgetRegistry';
import { useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { Suspense, use } from 'react';

import { WidgetFailureBoundary } from './WidgetFailureBoundary';

type WidgetHostProject = {
  floatingWidgets?: Record<string, unknown>;
  widgetInstances: Record<string, { typeId?: string }>;
  widgetRegions: Record<string, { instanceIds: string[] }>;
  workflows?: { entries: Array<{ document: { nodes: unknown[] }; source?: unknown }> };
};

export const projectHasWidgetType = (project: WidgetHostProject, widgetTypeId: string): boolean => {
  return (
    Object.values(project.widgetRegions).some((region) =>
      region.instanceIds.some((instanceId) => project.widgetInstances[instanceId]?.typeId === widgetTypeId)
    ) ||
    Object.keys(project.floatingWidgets ?? {}).some(
      (instanceId) => project.widgetInstances[instanceId]?.typeId === widgetTypeId
    )
  );
};

// Documents are immutable per identity; only an edited workflow is rescanned.
const hostedNodeTypeScans = new WeakMap<object, boolean>();

const documentHasHostedNode = (document: { nodes: readonly unknown[] }): boolean => {
  let calls = hostedNodeTypeScans.get(document);

  if (calls === undefined) {
    calls = document.nodes.some((node) => {
      if (typeof node !== 'object' || node === null) {
        return false;
      }

      const candidate = node as { type?: unknown; data?: { type?: unknown } };
      return (
        candidate.type === 'invocation' &&
        (candidate.data?.type === 'call_saved_workflow' || candidate.data?.type === 'external_image_generation')
      );
    });
    hostedNodeTypeScans.set(document, calls);
  }

  return calls;
};

/** The workflow host mounts only for projects that need it; every other host mounts with the editor. */
export const isWidgetHostOnDemand = (widgetTypeId: string): boolean => widgetTypeId === 'workflow';

/** Saved-workflow calls and generic external nodes reconcile against live records even while the editor is closed. */
export const projectNeedsWorkflowHost = (project: WidgetHostProject): boolean =>
  projectHasWidgetType(project, 'workflow') ||
  (project.workflows?.entries.some((entry) => documentHasHostedNode(entry.document)) ?? false);

const WidgetHost = ({ widget }: { widget: ReturnType<typeof getWidgetHosts>[number] }) => {
  const Host = use(widget.host!.load());

  // Host is the deferred resource's stable cached export; React Compiler misidentifies a direct use() result as a new
  // component.
  // eslint-disable-next-line react/static-components
  return <Host />;
};

const WidgetHostBoundary = ({ widget }: { widget: ReturnType<typeof getWidgetHosts>[number] }) => {
  const content = (
    <Suspense fallback={null}>
      <WidgetHost widget={widget} />
    </Suspense>
  );

  return widget.manifest.failurePolicy.isolateRenderFailure ? (
    <WidgetFailureBoundary
      resetKey={widget.manifest.id}
      widget={widget}
      widgetId={widget.manifest.id}
      onRetry={widget.host!.retry}
    >
      {content}
    </WidgetFailureBoundary>
  ) : (
    content
  );
};

export const WidgetHosts = () => {
  const hasWorkflowWidget = useActiveProjectSelector(projectNeedsWorkflowHost);
  const widgets = getWidgetHosts().filter((widget) => !isWidgetHostOnDemand(widget.manifest.id) || hasWorkflowWidget);

  return (
    <>
      {widgets.map((widget) => (
        <WidgetHostBoundary key={widget.manifest.id} widget={widget} />
      ))}
    </>
  );
};
