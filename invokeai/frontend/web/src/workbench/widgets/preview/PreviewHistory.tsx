/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type { GalleryImageItem } from '@features/gallery';
import type { ImageActions } from '@workbench/image-actions';
import type { MouseEvent } from 'react';

import { Box, CloseButton, HStack, Portal, Stack, Text } from '@chakra-ui/react';
import { galleryImageItemToGalleryImage, galleryItems, isGalleryImageItem } from '@features/gallery';
import { GalleryThumbnailImage } from '@features/gallery/react';
import { assertAccountScopeCurrent, captureAccountScope } from '@platform/state/accountLifecycle';
import { ApiError } from '@platform/transport/http';
import { Button } from '@platform/ui/Button';
import { Dialog } from '@platform/ui/Dialog';
import { LoadError } from '@platform/ui/LoadError';
import { useQuery } from '@tanstack/react-query';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

const KEY = 'widgets.preview.history';
const THUMBNAIL_STYLE = { height: '100%', objectFit: 'contain', width: '100%' } as const;
const DIALOG_IMAGE_STYLE = { marginInline: 'auto', maxHeight: '70vh', maxWidth: '100%' } as const;
/** Frames to wait for the rebuilt details panel before giving up on returning focus to it. */
const FOCUS_FRAMES = 30;

/** Open and Compare rebuild the details around the pressed button; focus goes to the shown tab instead of the body. */
const focusDetailsTab = (from: HTMLElement) => {
  const scope = from.closest('[data-focus-region], [data-floating-window]') ?? from.ownerDocument.body;
  const attempt = (framesLeft: number) =>
    requestAnimationFrame(() => {
      const active = from.ownerDocument.activeElement;

      // Focus that moved elsewhere by itself stays there.
      if (active && active !== from && active !== from.ownerDocument.body) {
        return;
      }

      const tab = scope.querySelector<HTMLElement>('[data-preview-details] [role="tab"][aria-selected="true"]');

      if (tab && !from.isConnected) {
        tab.focus();
      } else if (framesLeft > 0) {
        attempt(framesLeft - 1);
      }
    });

  attempt(FOCUS_FRAMES);
};

const getOriginalName = (metadata: Record<string, unknown> | null): string | null => {
  const record = metadata?.auto_inpaint_original_image;
  const name = record && typeof record === 'object' ? (record as Record<string, unknown>).image_name : null;

  return typeof name === 'string' && name.length > 0 ? name : null;
};

/** What the image was made from: for now, the image from before Auto inpaint. */
export const PreviewHistory = ({
  accountEpoch,
  actions,
  metadata,
}: {
  accountEpoch: number;
  actions: ImageActions;
  metadata: Record<string, unknown> | null;
}) => {
  const name = getOriginalName(metadata);

  return name ? <OriginalImage key={name} accountEpoch={accountEpoch} actions={actions} name={name} /> : null;
};

const OriginalImage = ({
  accountEpoch,
  actions,
  name,
}: {
  accountEpoch: number;
  actions: ImageActions;
  name: string;
}) => {
  const { t } = useTranslation();
  const owner = captureAccountScope();
  // Read again at every opening: clearing intermediates removes an unsaved original at any time.
  const query = useQuery({
    gcTime: 0,
    queryFn: async ({ signal }): Promise<GalleryImageItem | null> => {
      let item;

      try {
        item = await galleryItems.resolve({ kind: 'image', name }, AbortSignal.any([signal, owner.signal]));
      } catch (error: unknown) {
        // 403: someone else's unsaved original on a shared image. Neither answer changes on a retry.
        if (!(error instanceof ApiError && (error.status === 403 || error.status === 404))) {
          throw error;
        }
        item = null;
      }

      assertAccountScopeCurrent(owner);

      return item && isGalleryImageItem(item) ? item : null;
    },
    queryKey: ['preview', 'details', accountEpoch, 'original', name],
    retry: false,
  });

  return (
    <Stack aria-label={t(`${KEY}.title`)} as="section" gap="1.5">
      <Text fontSize="xs" fontWeight="600">
        {t(`${KEY}.title`)}
      </Text>
      {query.isPending ? (
        <Text color="fg.subtle" fontSize="xs">
          {t('common.loading')}
        </Text>
      ) : query.isError ? (
        <LoadError
          isRetrying={query.isFetching}
          layout="inline"
          message={t(`${KEY}.loadFailed`)}
          retryLabel={t(`${KEY}.retry`)}
          onRetry={() => query.refetch()}
        />
      ) : query.data ? (
        <OriginalActions actions={actions} item={query.data} />
      ) : (
        <Text color="fg.muted" fontSize="xs">
          {t(`${KEY}.gone`)}
        </Text>
      )}
    </Stack>
  );
};

const OriginalActions = ({ actions, item }: { actions: ImageActions; item: GalleryImageItem }) => {
  const { t } = useTranslation();
  const [isDialogOpen, setIsDialogOpen] = useState(false);
  const label = t(`${KEY}.beforeAutoInpaint`);
  const open = (event: MouseEvent<HTMLButtonElement>) => {
    // An intermediate is in no gallery listing, so selecting it would leave Preview with nowhere to step to.
    if (item.isIntermediate) {
      setIsDialogOpen(true);
      return;
    }

    focusDetailsTab(event.currentTarget);
    actions.openImageInPreview(galleryImageItemToGalleryImage(item));
  };
  const compare = (event: MouseEvent<HTMLButtonElement>) => {
    focusDetailsTab(event.currentTarget);
    actions.selectForCompare(galleryImageItemToGalleryImage(item));
  };

  return (
    <HStack align="center" gap="2" minW="0">
      <Box bg="bg.subtle" boxSize="14" flexShrink={0} overflow="hidden" rounded="l2">
        <GalleryThumbnailImage alt={label} style={THUMBNAIL_STYLE} url={item.thumbnailUrl} />
      </Box>
      <Stack gap="1" minW="0">
        <Text fontSize="xs">{label}</Text>
        <HStack gap="1" wrap="wrap">
          <Button size="xs" variant="outline" onClick={open}>
            {t(`${KEY}.open`)}
          </Button>
          <Button size="xs" variant="outline" onClick={compare}>
            {t(`${KEY}.compare`)}
          </Button>
        </HStack>
      </Stack>
      <Dialog.Root open={isDialogOpen} size="xl" onOpenChange={({ open: next }) => setIsDialogOpen(next)}>
        <Portal>
          <Dialog.Backdrop />
          <Dialog.Positioner>
            <Dialog.Content>
              <Dialog.Header>
                <Dialog.Title>{label}</Dialog.Title>
              </Dialog.Header>
              <Dialog.Body>
                <Box display="flex" justifyContent="center" minH="14">
                  <GalleryThumbnailImage alt={label} style={DIALOG_IMAGE_STYLE} url={item.fullUrl} />
                </Box>
              </Dialog.Body>
              <Dialog.CloseTrigger asChild>
                <CloseButton aria-label={t('common.close')} size="sm" />
              </Dialog.CloseTrigger>
            </Dialog.Content>
          </Dialog.Positioner>
        </Portal>
      </Dialog.Root>
    </HStack>
  );
};
