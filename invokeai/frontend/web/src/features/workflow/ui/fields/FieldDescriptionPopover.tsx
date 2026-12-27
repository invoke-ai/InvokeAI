import type { ChangeEvent } from 'react';

import { Icon, Popover, Portal, Stack, Text, IconButton } from '@chakra-ui/react';
import { useProjectGraphCommands } from '@features/workflow/ui/useProjectGraphCommands';
import { PopoverContent } from '@platform/ui/Popover';
import { ResizableTextarea } from '@platform/ui/ResizableTextarea';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { FileTextIcon } from 'lucide-react';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

const POPOVER_POSITIONING = { placement: 'bottom-end' } as const;
const DESCRIPTION_HEIGHT_PX = 64;

export const FieldDescriptionPopover = ({
  description,
  fieldName,
  nodeId,
  size = 'sm',
  templateDescription,
}: {
  /** The current override, if any. */
  description: string | undefined;
  fieldName: string;
  nodeId: string;
  /** Node rows use `xs` to sit in their 20px label line; the form builder's card header uses `sm` like its other actions. */
  size?: 'sm' | 'xs';
  templateDescription: string;
}) => {
  const { t } = useTranslation();
  const triggerIds = useTooltipTriggerIds();
  const editLabel = t('nodes.editFieldDescription');
  const { editGraph } = useProjectGraphCommands();
  const onDescriptionChange = useCallback(
    (event: ChangeEvent<HTMLTextAreaElement>) =>
      editGraph({
        description: event.currentTarget.value,
        fieldName,
        nodeId,
        type: 'setFieldDescription',
      }),
    [editGraph, fieldName, nodeId]
  );

  return (
    <Popover.Root ids={triggerIds} lazyMount positioning={POPOVER_POSITIONING} unmountOnExit>
      <Tooltip content={editLabel} ids={triggerIds}>
        <Popover.Trigger asChild>
          <IconButton
            aria-label={editLabel}
            className="nodrag"
            color={description ? 'accent.solid' : 'fg.subtle'}
            size={size}
            variant="ghost"
          >
            <Icon as={FileTextIcon} boxSize="3" />
          </IconButton>
        </Popover.Trigger>
      </Tooltip>
      <Portal>
        <Popover.Positioner>
          <PopoverContent w="18rem">
            <Popover.Body>
              <Stack gap="1">
                <Text color="fg.subtle" fontSize="xs" lineHeight={1.3}>
                  {t('nodes.fieldDescriptionHint')}
                </Text>
                <ResizableTextarea
                  aria-label={t('nodes.fieldDescription')}
                  className="nodrag nowheel"
                  defaultHeightPx={DESCRIPTION_HEIGHT_PX}
                  fontSize="xs"
                  minHeightPx={DESCRIPTION_HEIGHT_PX}
                  placeholder={templateDescription || t('nodes.fieldDescriptionPlaceholder')}
                  resizeHandleAriaLabel={t('widgets.workflow.resizeDescription')}
                  value={description ?? ''}
                  onChange={onDescriptionChange}
                />
              </Stack>
            </Popover.Body>
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};
