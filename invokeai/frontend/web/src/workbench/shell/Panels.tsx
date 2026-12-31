import type { WidgetInstanceId } from '@workbench/widgetContracts';

import { MissingWidgetFrame, WidgetRendererById } from '@workbench/widget-frame';
import { areWidgetRenderInstancesEqual } from '@workbench/widget-frame/widgetRenderInstance';
import { resolveWidgetLabel } from '@workbench/widgetLabels';
import { getWidgetById } from '@workbench/widgetRegistry';
import { useActiveProjectSelector } from '@workbench/WorkbenchContext';
import { Activity } from 'react';
import { useTranslation } from 'react-i18next';

import { useKeptInstanceIds } from './useKeptInstanceIds';

type PanelRegion = 'left' | 'right';

/**
 * Keeps shown panels mounted to preserve scroll, selection and virtualization across presets, and across collapsing
 * the panel. A panel no preset has shown yet mounts only what `LayoutPreparation` readied for it.
 */
export const WidgetPanelSlot = ({
  instanceId,
  isShown,
  region,
}: {
  instanceId: WidgetInstanceId;
  isShown: boolean;
  region: PanelRegion;
}) => {
  const shownId = isShown ? instanceId : undefined;
  const mountedIds = useKeptInstanceIds(region, shownId);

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
