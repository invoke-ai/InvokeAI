import type { WorkflowUiAdapter } from '@features/workflow/ui/WorkflowUiContext';

import { Box, Grid, Image, Stack, Text } from '@chakra-ui/react';
import { galleryImageUrls } from '@features/gallery/utility';
import { useWorkflowProjectSelector, useWorkflowUi } from '@features/workflow/ui/WorkflowUiContext';
import { Button } from '@platform/ui/Button';
import { useCallback, useState, useSyncExternalStore } from 'react';
import { useTranslation } from 'react-i18next';

type Entry = ReturnType<WorkflowUiAdapter['nodeImageHistory']['get']>[number];

const HistoryImage = ({ entry }: { entry: Entry }) => {
  const { findInGallery } = useWorkflowUi();
  const { t } = useTranslation();
  const [unavailable, setUnavailable] = useState(false);
  const label =
    entry.sequence === null
      ? t('widgets.workflow.nodeImageHistoryExecution', { item: entry.itemId, id: entry.invocationId })
      : t('widgets.workflow.nodeImageHistoryEntry', { item: entry.itemId, output: entry.sequence });
  const onFind = useCallback(
    () => findInGallery({ kind: 'image', name: entry.imageName }),
    [entry.imageName, findInGallery]
  );
  const onError = useCallback(() => setUnavailable(true), []);

  return (
    <Button
      aria-label={t('widgets.workflow.findHistoryImage', { label })}
      flexDirection="column"
      gap="1"
      h="auto"
      minW="0"
      p="1"
      unavailableReason={unavailable ? t('widgets.workflow.historyImageUnavailable') : undefined}
      variant="outline"
      onClick={onFind}
    >
      {unavailable ? (
        <Box alignContent="center" aspectRatio={1.6} bg="bg.muted" w="full">
          <Text color="fg.muted" fontSize="xs" whiteSpace="normal">
            {t('widgets.workflow.historyImageUnavailable')}
          </Text>
        </Box>
      ) : (
        <Image
          alt=""
          aspectRatio={1.6}
          bg="bg.muted"
          objectFit="contain"
          rounded="sm"
          src={galleryImageUrls.thumbnail(entry.imageName)}
          w="full"
          onError={onError}
        />
      )}
      <Text alignSelf="start" fontSize="xs" whiteSpace="normal">
        {label}
      </Text>
    </Button>
  );
};

const RecentNodeImages = ({ nodeId }: { nodeId: string }) => {
  const { t } = useTranslation();
  const { nodeImageHistory } = useWorkflowUi();
  const { projectId, workflowId } = useWorkflowProjectSelector((project) => ({
    projectId: project.id,
    workflowId: project.activeWorkflowId,
  }));
  const read = useCallback(
    () => nodeImageHistory.get(projectId, workflowId, nodeId),
    [nodeImageHistory, projectId, workflowId, nodeId]
  );
  const entries = useSyncExternalStore(nodeImageHistory.subscribe, read, read);
  if (!entries.length) {
    return null;
  }

  return (
    <Stack aria-label={t('widgets.workflow.nodeImageHistory')} gap="1" role="region">
      <Text color="fg.muted" fontSize="sm" fontWeight="semibold">
        {t('widgets.workflow.nodeImageHistory')}
      </Text>
      <Grid gap="1.5" templateColumns="repeat(auto-fill, minmax(min(100%, 6.5rem), 1fr))">
        {entries.map((entry) => (
          <HistoryImage key={JSON.stringify([entry.itemId, entry.invocationId])} entry={entry} />
        ))}
      </Grid>
    </Stack>
  );
};

export default RecentNodeImages;
