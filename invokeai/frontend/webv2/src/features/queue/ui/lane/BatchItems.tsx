/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type { QueueItemVariation } from '@features/queue/core/batchDetails';
import type { QueueBatchItem, QueueBatchSummary } from '@features/queue/core/lane';

import { Box, chakra, Grid, HStack, Icon, Stack, Text } from '@chakra-ui/react';
import { CancelQueueItemButton } from '@features/queue/ui/CancelQueueItemButton';
import { useQueueUi } from '@features/queue/ui/QueueUiContext';
import { useDeviceLabel } from '@features/queue/ui/useDeviceLabel';
import { formatSecondsShort } from '@platform/i18n/languages';
import { Button, IconButton } from '@platform/ui/Button';
import { Tooltip } from '@platform/ui/Tooltip';
import { BracesIcon, CornerDownLeftIcon, CrosshairIcon, RotateCcwIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

import { ResultThumb } from './batchMedia';
import { useBatchItemGroup } from './useBatchItems';

export const ITEM_LINES_SHOWN = 3;
export const RESULT_TILES_SHOWN = 20;
export const SHOW_MORE_STEP = 50;

const FOCUS_RING = { outline: '2px solid', outlineColor: 'accent.focusRing', outlineOffset: '1px' } as const;
const LINE_HOVER = { bg: 'bg.subtle' } as const;
const MORE_HOVER = { color: 'fg' } as const;
const TILE_HOVER = { borderColor: 'border.emphasized' } as const;

export const Divider = () => <Box borderColor="border" borderTopWidth="1px" />;

export interface ItemCallbacks {
  onRawData: (itemId: number) => void;
  onRetry: (itemId: number) => void;
  onSelect: (itemId: number | null) => void;
  onUseSeed: (item: QueueBatchItem) => void;
}

const MoreButton = ({ count, onClick, tile }: { count: number; onClick: () => void; tile?: boolean }) => {
  const { t } = useTranslation();

  return (
    <chakra.button
      aria-label={t('widgets.queue.lane.showMore', { count })}
      alignItems="center"
      aspectRatio={tile ? '1' : undefined}
      borderColor={tile ? 'border' : undefined}
      borderWidth={tile ? '1px' : undefined}
      color="fg.muted"
      cursor="pointer"
      display="flex"
      fontSize="sm"
      fontVariantNumeric="tabular-nums"
      fontWeight={tile ? '600' : undefined}
      justifyContent={tile ? 'center' : 'flex-start'}
      ps={tile ? undefined : '22px'}
      rounded="sm"
      type="button"
      _focusVisible={FOCUS_RING}
      _hover={MORE_HOVER}
      onClick={onClick}
    >
      {t('widgets.queue.lane.moreResults', { count })}
    </chakra.button>
  );
};

export const QueuedItemLines = ({
  callbacks,
  items,
  more,
  selectedItemId,
  variations,
  onShowMore,
}: {
  callbacks: ItemCallbacks;
  items: readonly QueueBatchItem[];
  more: number;
  selectedItemId: number | null;
  variations: readonly QueueItemVariation[];
  onShowMore: () => void;
}) => {
  const { t } = useTranslation();

  return (
    <Stack gap="0.5">
      {items.map((item, index) => {
        const isSelected = item.id === selectedItemId;
        const { label, seed } = variations[index] ?? { label: null, seed: null };
        const name = [
          t('widgets.queue.lane.itemLine', { index: index + 1 }),
          label,
          seed === null ? null : t('widgets.queue.lane.itemSeed', { seed }),
        ]
          .filter(Boolean)
          .join(', ');

        return (
          <Stack key={item.id} gap="0.5">
            <chakra.button
              alignItems="center"
              aria-label={name}
              aria-pressed={isSelected}
              bg={isSelected ? 'bg.subtle' : undefined}
              boxShadow={isSelected ? 'inset 2px 0 0 {colors.accent.solid}' : undefined}
              cursor="pointer"
              display="flex"
              gap="2"
              mx="-1.5"
              px="1.5"
              py="0.5"
              rounded="sm"
              textAlign="start"
              type="button"
              _focusVisible={FOCUS_RING}
              _hover={LINE_HOVER}
              onClick={() => callbacks.onSelect(isSelected ? null : item.id)}
            >
              <Text color="fg.muted" flexShrink={0} fontSize="sm" textAlign="end" w="14px">
                {index + 1}
              </Text>
              <Text flex="1" fontSize="md" minW="0" truncate>
                {label}
              </Text>
              {seed !== null ? (
                <Text color={isSelected ? 'fg' : 'fg.muted'} flexShrink={0} fontFamily="mono" fontSize="sm">
                  {seed}
                </Text>
              ) : null}
            </chakra.button>
            {isSelected ? (
              <HStack gap="1" ps="22px">
                <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums">
                  {t('widgets.queue.lane.itemId', { id: item.id })}
                </Text>
                {seed !== null ? <UseSeedButton item={item} onUseSeed={callbacks.onUseSeed} /> : null}
                <Box flex="1" />
                <RawDataButton itemId={item.id} onRawData={callbacks.onRawData} />
                <CancelQueueItemButton itemId={item.id} />
              </HStack>
            ) : null}
          </Stack>
        );
      })}
      {more > 0 ? <MoreButton count={more} onClick={onShowMore} /> : null}
    </Stack>
  );
};

const UseSeedButton = ({ item, onUseSeed }: { item: QueueBatchItem; onUseSeed: (item: QueueBatchItem) => void }) => {
  const { t } = useTranslation();

  return (
    <IconButton
      aria-label={t('widgets.queue.lane.useSeed')}
      color="fg.muted"
      size="xs"
      tooltip={t('widgets.queue.lane.useSeed')}
      variant="ghost"
      onClick={() => onUseSeed(item)}
    >
      <Icon as={CornerDownLeftIcon} boxSize="3.5" />
    </IconButton>
  );
};

const RawDataButton = ({ itemId, onRawData }: { itemId: number; onRawData: (itemId: number) => void }) => {
  const { t } = useTranslation();

  return (
    <IconButton
      aria-label={t('widgets.queue.lane.rawData')}
      color="fg.muted"
      size="xs"
      tooltip={t('widgets.queue.lane.rawData')}
      variant="ghost"
      onClick={() => onRawData(itemId)}
    >
      <Icon as={BracesIcon} boxSize="3.5" />
    </IconButton>
  );
};

const ResultTile = ({
  isForeign,
  isSelected,
  item,
  size,
  onSelect,
}: {
  isForeign: boolean;
  isSelected: boolean;
  item: QueueBatchItem;
  size?: string;
  onSelect: (itemId: number | null) => void;
}) => {
  const { t } = useTranslation();
  const isFailed = item.status === 'failed';
  const tile = (
    <chakra.button
      alignItems="center"
      aria-label={t(isFailed ? 'widgets.queue.lane.tileFailed' : 'widgets.queue.lane.tile', { id: item.id })}
      aria-pressed={isSelected}
      aspectRatio="1"
      borderColor={isFailed ? 'fg.error' : 'transparent'}
      borderWidth="1px"
      boxSize={size}
      color="fg.error"
      cursor="pointer"
      display="flex"
      flexShrink={0}
      fontSize="sm"
      fontWeight="600"
      justifyContent="center"
      outline={isSelected ? '2px solid' : undefined}
      outlineColor={isSelected ? 'accent.solid' : undefined}
      outlineOffset="1px"
      overflow="hidden"
      rounded="sm"
      type="button"
      _focusVisible={FOCUS_RING}
      _hover={isFailed ? undefined : TILE_HOVER}
      onClick={() => onSelect(isSelected ? null : item.id)}
    >
      {isFailed ? '!' : <ResultThumb boxSize="full" isForeign={isForeign} resultRef={item.resultRefs?.[0] ?? null} />}
    </chakra.button>
  );

  return isForeign && !isFailed ? <Tooltip content={t('widgets.queue.lane.notInGallery')}>{tile}</Tooltip> : tile;
};

export const ResultGrid = ({
  isForeign,
  items,
  more,
  selectedItemId,
  onSelect,
  onShowMore,
}: {
  isForeign: boolean;
  items: readonly QueueBatchItem[];
  more: number;
  selectedItemId: number | null;
  onSelect: (itemId: number | null) => void;
  onShowMore: () => void;
}) => (
  <Grid gap="1" gridTemplateColumns="repeat(auto-fill, minmax(40px, 1fr))">
    {items.map((item) => (
      <ResultTile
        key={item.id}
        isForeign={isForeign}
        isSelected={item.id === selectedItemId}
        item={item}
        onSelect={onSelect}
      />
    ))}
    {more > 0 ? <MoreButton count={more} tile onClick={onShowMore} /> : null}
  </Grid>
);

export const ResultStripTiles = ({
  isForeign,
  items,
  selectedItemId,
  onSelect,
}: {
  isForeign: boolean;
  items: readonly QueueBatchItem[];
  selectedItemId: number | null;
  onSelect: (itemId: number | null) => void;
}) =>
  items.map((item) => (
    <ResultTile
      key={item.id}
      isForeign={isForeign}
      isSelected={item.id === selectedItemId}
      item={item}
      size="34px"
      onSelect={onSelect}
    />
  ));

const getDurationSeconds = ({ completedAt, startedAt }: QueueBatchItem): number | null => {
  const seconds = (Date.parse(completedAt ?? '') - Date.parse(startedAt ?? '')) / 1_000;

  return Number.isFinite(seconds) && seconds >= 0 ? seconds : null;
};

const ForeignThumb = ({ children }: { children: React.ReactNode }) => {
  const { t } = useTranslation();

  return (
    <Tooltip content={t('widgets.queue.lane.notInGallery')}>
      <Box
        aria-label={t('widgets.queue.lane.notInGallery')}
        role="img"
        rounded="sm"
        tabIndex={0}
        _focusVisible={FOCUS_RING}
      >
        {children}
      </Box>
    </Tooltip>
  );
};

/** How long an item ran and on which GPU, as the picked item and an opened failure show it. */
export const useItemFacts = (item: QueueBatchItem | null): string[] => {
  const { i18n, t } = useTranslation();
  const device = useDeviceLabel(item?.device);
  const duration = item ? getDurationSeconds(item) : null;

  return [
    duration !== null ? formatSecondsShort(duration, i18n.language) : null,
    device ? t('widgets.queue.device.shortLabel', { index: device.index }) : null,
  ].filter((fact) => fact !== null);
};

/** An opened failure's meta line: how long its failed item ran and where, read from the results the card loads. */
export const BatchItemFacts = ({ batch, prefix }: { batch: QueueBatchSummary; prefix: string | null }) => {
  const { items } = useBatchItemGroup(batch, 'finished', true);
  const facts = useItemFacts(items.find((item) => item.id === batch.firstError?.itemId) ?? null);
  const line = [prefix, ...facts].filter(Boolean).join(' · ');

  return line ? (
    <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums" truncate>
      {line}
    </Text>
  ) : null;
};

export const PickedItemBlock = ({
  callbacks,
  canRetry,
  isForeign,
  item,
  variation,
}: {
  callbacks: ItemCallbacks;
  canRetry: boolean;
  isForeign: boolean;
  item: QueueBatchItem;
  variation: QueueItemVariation | null;
}) => {
  const { t } = useTranslation();
  const { findResultInGallery, openResult } = useQueueUi();
  const facts = useItemFacts(item);
  const refs = item.resultRefs ?? [];
  const firstRef = refs[0];
  const seed = variation?.seed ?? null;

  return (
    <Stack gap="2">
      <Divider />
      <HStack gap="1.5">
        <Text color="fg.muted" flexShrink={0} fontSize="sm" fontVariantNumeric="tabular-nums">
          {t('widgets.queue.lane.itemId', { id: item.id })}
        </Text>
        <Text flex="1" fontSize="md" minW="0" truncate>
          {variation?.label}
        </Text>
        {facts.length > 0 ? (
          <Text color="fg.muted" flexShrink={0} fontSize="sm" fontVariantNumeric="tabular-nums">
            {facts.join(' · ')}
          </Text>
        ) : null}
      </HStack>
      {item.status === 'failed' ? (
        <Stack gap="1.5">
          {item.errorType ? (
            <Text fontFamily="mono" fontSize="sm">
              {item.errorType}
            </Text>
          ) : null}
          {item.errorMessage ? (
            <Text color="fg.error" fontSize="md" lineHeight="1.4" overflowWrap="anywhere">
              {getErrorSummary(item.errorMessage)}
            </Text>
          ) : null}
          <HStack gap="1.5">
            {canRetry ? (
              <Button size="xs" variant="outline" onClick={() => callbacks.onRetry(item.id)}>
                <Icon as={RotateCcwIcon} boxSize="3" />
                {t('common.retry')}
              </Button>
            ) : null}
            <Box flex="1" />
            <RawDataButton itemId={item.id} onRawData={callbacks.onRawData} />
          </HStack>
        </Stack>
      ) : (
        <HStack align="flex-start" gap="2">
          {refs.length > 0 ? (
            <HStack flexShrink={0} gap="1">
              {refs.slice(0, 2).map((ref) =>
                isForeign ? (
                  <ForeignThumb key={ref.name}>
                    <ResultThumb boxSize="64px" isForeign resultRef={ref} />
                  </ForeignThumb>
                ) : (
                  <ResultThumb key={ref.name} boxSize="64px" isForeign={false} resultRef={ref} />
                )
              )}
            </HStack>
          ) : null}
          <Stack flex="1" gap="1.5" minW="0">
            {seed !== null ? (
              <HStack gap="1">
                <Text fontFamily="mono" fontSize="sm">
                  {seed}
                </Text>
                <UseSeedButton item={item} onUseSeed={callbacks.onUseSeed} />
              </HStack>
            ) : null}
            <HStack gap="1">
              {firstRef && !isForeign ? (
                <>
                  <Button size="xs" variant="outline" onClick={() => openResult(firstRef)}>
                    {t('common.open')}
                  </Button>
                  <IconButton
                    aria-label={t('widgets.gallery.findInGallery')}
                    color="fg.muted"
                    size="xs"
                    tooltip={t('widgets.gallery.findInGallery')}
                    variant="ghost"
                    onClick={() => findResultInGallery(firstRef)}
                  >
                    <Icon as={CrosshairIcon} boxSize="3.5" />
                  </IconButton>
                </>
              ) : null}
              <RawDataButton itemId={item.id} onRawData={callbacks.onRawData} />
            </HStack>
          </Stack>
        </HStack>
      )}
      <Divider />
    </Stack>
  );
};

export const getErrorSummary = (message: string): string => message.split(/\n\s*Traceback/)[0]!.trim();
