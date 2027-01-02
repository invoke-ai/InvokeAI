import type { WidgetRegion } from '@workbench/layoutContracts';
import type { WidgetInstanceId } from '@workbench/widgetContracts';

import { remoteWorkersAvailabilityStore } from '@features/queue';
import { MissingWidgetFrame, WidgetRendererById } from '@workbench/widget-frame';
import { areWidgetRenderInstancesEqual } from '@workbench/widget-frame/widgetRenderInstance';
import { resolveWidgetLabel } from '@workbench/widgetLabels';
import { getWidgetById } from '@workbench/widgetRegistry';
import { useActiveProjectId, useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { Activity, useState } from 'react';
import { useTranslation } from 'react-i18next';

import {
  areInstanceIdListsEqual,
  getActiveInstanceIdsOutside,
  useMountedInstanceIds,
  withoutInstancesShownElsewhere,
} from './useMountedInstanceIds';

type PanelRegion = Exclude<WidgetRegion, 'center'>;

type PanelProps = { instanceId: WidgetInstanceId; isShown: boolean };

export const LeftPanel = ({ instanceId, isShown }: PanelProps) => (
  <WidgetPanelSlot instanceId={instanceId} isShown={isShown} region="left" />
);

export const RightPanel = ({ instanceId, isShown }: PanelProps) => (
  <WidgetPanelSlot instanceId={instanceId} isShown={isShown} region="right" />
);

/**
 * Keeps shown panels mounted to preserve scroll, selection and virtualization across presets, and across collapsing
 * the panel. A panel never shown mounts nothing, so a collapsed panel loads no widget code.
 */
export const WidgetPanelSlot = ({ instanceId, isShown, region }: PanelProps & { region: PanelRegion }) => {
  const [hasShown, setHasShown] = useState(isShown);
  if (isShown && !hasShown) {
    setHasShown(true);
  }
  const shownId = isShown ? instanceId : undefined;
  const projectId = useActiveProjectId();
  const activeIdsElsewhere = useActiveProjectSelector(
    (project) => getActiveInstanceIdsOutside(project.widgetRegions, region, project.floatingWidgets),
    areInstanceIdListsEqual
  );
  const mountedIds = withoutInstancesShownElsewhere(
    useMountedInstanceIds(shownId, projectId),
    shownId,
    activeIdsElsewhere
  );

  if (!hasShown) {
    return null;
  }

  return (
    <>
      {mountedIds.map((id) => (
        <Activity key={id} mode={id === shownId ? 'visible' : 'hidden'}>
          <WidgetPanelInstance instanceId={id} region={region} />
        </Activity>
      ))}
    </>
  );
};

const WidgetPanelInstance = ({ instanceId, region }: { instanceId: WidgetInstanceId; region: PanelRegion }) => {
  const { t } = useTranslation();
  const instance = useActiveProjectSelector(
    (project) => project.widgetInstances[instanceId],
    areWidgetRenderInstancesEqual
  );
  const remoteWorkersAvailable = remoteWorkersAvailabilityStore.useSelector((state) => state.status === 'enabled');
  // Activity can retain a previously shown panel. Unmount its body when the administrator disallows it.
  if (instance?.typeId === 'remote-workers' && !remoteWorkersAvailable) {
    return null;
  }
  const widget = instance ? getWidgetById(instance.typeId) : undefined;

  if (!instance || !widget || widget.status !== 'enabled') {
    return (
      <MissingWidgetFrame
        instanceId={instanceId}
        label={widget ? resolveWidgetLabel(widget.manifest, t) : instanceId}
        region={region}
        typeId={instance?.typeId}
      />
    );
  }

  return <WidgetRendererById instanceId={instance.id} widget={widget} region={region} />;
};
