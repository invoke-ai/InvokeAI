/* oxlint-disable react-perf/jsx-no-jsx-as-prop */
import { HStack, Icon, Stack, Text } from '@chakra-ui/react';
import { describeQueueBatch } from '@features/queue/core/batchLabel';
import { IconButton } from '@platform/ui/Button';
import { Scrollable } from '@platform/ui/Scrollable';
import { XIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

import { BatchCard } from './BatchCard';
import { BatchItemFacts } from './BatchItems';
import { BatchMenuButton, useBatchMenuItems } from './BatchMenus';
import { isForeignBatch, MetaLine, type BatchLaneRow, type BatchRowContext } from './BatchRow';
import { getBatchTitle } from './batchText';

/** The open batch beside the lane when the widget is wide; its row stays in the list, marked open. */
export const BatchInspector = ({
  context,
  id,
  row,
  selectedItemId,
  onClose,
}: {
  context: BatchRowContext;
  id: string;
  row: BatchLaneRow;
  selectedItemId: number | null;
  onClose: () => void;
}) => {
  const { t } = useTranslation();
  const { batch, section } = row;
  const title = getBatchTitle(t, describeQueueBatch(batch));
  const menuItems = useBatchMenuItems(row, context);

  return (
    <Stack
      aria-label={title}
      as="section"
      borderColor="border"
      borderStartWidth="1px"
      data-queue-batch-inspector={batch.batchId}
      data-queue-recall-item={batch.batchId}
      flex="1"
      gap="0"
      id={id}
      minH="0"
      minW="0"
    >
      <Stack flexShrink={0} gap="0" pe="2" ps="4" pt="2">
        <HStack gap="1">
          <Text flex="1" fontSize="lg" fontWeight="600" minW="0" truncate>
            {title}
          </Text>
          <IconButton
            aria-label={t('common.close')}
            color="fg.muted"
            size="xs"
            tooltip={t('common.close')}
            variant="ghost"
            onClick={onClose}
          >
            <Icon as={XIcon} boxSize="3.5" />
          </IconButton>
        </HStack>
      </Stack>
      <Scrollable flex="1" label={title} minH="0" overflowX="hidden">
        <Stack pb="3" pe="3" ps="4" pt="2">
          <BatchCard
            key={batch.batchId}
            actions={context.actions}
            batch={batch}
            id={`${id}-card`}
            isForeign={isForeignBatch(batch, context)}
            menu={<BatchMenuButton items={menuItems} />}
            meta={<MetaLine batch={batch} context={context} isOpen row={row} />}
            section={section}
            selectedItemId={selectedItemId}
            title={title}
            onSelectItem={context.onSelectItem}
          />
        </Stack>
      </Scrollable>
    </Stack>
  );
};

/** What the lane shows of an opened batch; `openedBatch` loads it. */
export const openedBatchParts = { BatchCard, BatchInspector, BatchItemFacts };
