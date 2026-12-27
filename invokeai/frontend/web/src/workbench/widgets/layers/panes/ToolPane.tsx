import type { ToolId } from '@workbench/canvas-engine/api';
import type { CanvasEngineHandle } from '@workbench/canvas-operations/react';

import { Box } from '@chakra-ui/react';
import { PropertyGroup } from '@workbench/widgets/canvas/tool-presentation/PropertyPrimitives';
import { TOOL_PRESENTATION_ADAPTERS } from '@workbench/widgets/canvas/tool-presentation/toolAdapters';
import { usePickedTool } from '@workbench/widgets/canvas/tool-presentation/usePickedTool';
import { useTranslation } from 'react-i18next';

import { GroupSelectedNotice } from './GroupSelectedNotice';
import { OperationGatedPane } from './OperationGatedPane';
import { PropertiesSection } from './PropertiesSection';

export const toolHasForm = (toolId: ToolId): boolean => {
  const tool = TOOL_PRESENTATION_ADAPTERS[toolId];
  return tool.groups.length > 0 || tool.preview !== undefined || tool.actions !== undefined;
};

const renderToolSection = (engine: CanvasEngineHandle, operationRunning: boolean) => (
  <ToolSection disabled={operationRunning} engine={engine} />
);

export const ToolPane = () => <OperationGatedPane>{renderToolSection}</OperationGatedPane>;

const ToolSection = ({ disabled, engine }: { disabled: boolean; engine: CanvasEngineHandle }) => {
  const { t } = useTranslation();
  const pickedTool = usePickedTool(engine);
  const tool = TOOL_PRESENTATION_ADAPTERS[pickedTool];
  const toolName = t(`widgets.canvas.tools.${tool.id}`);
  const Preview = tool.preview;
  const ToolActions = tool.actions;

  if (!toolHasForm(pickedTool)) {
    return null;
  }

  return (
    <PropertiesSection disabled={disabled} subtitle={toolName} title={t('widgets.properties.sections.tool')}>
      {tool.paintsLeaf && !disabled ? <GroupSelectedNotice /> : null}
      {Preview ? <Preview engine={engine} /> : null}
      {tool.groups.map((group) => (
        // Keyed by GROUP id, not tool id: tools sharing a group keep its DOM (and collapse state) alive across the
        // tool switch.
        <PropertyGroup
          key={group.id}
          collapsible={group.collapsible}
          hideLabel={group.hideLabel}
          id={group.id}
          label={t(group.labelKey)}
        >
          <group.body engine={engine} />
        </PropertyGroup>
      ))}
      {ToolActions ? (
        <Box pt="1">
          <ToolActions engine={engine} />
        </Box>
      ) : null}
    </PropertiesSection>
  );
};
