import type { TFunction } from 'i18next';

import { Box, chakra, HStack, Icon, Stack, Text } from '@chakra-ui/react';
import { getCudaDeviceIndex } from '@features/queue/core/deviceLabels';
import {
  describeUnloadResult,
  formatModelCacheBytes,
  formatModelCacheRange,
  modelCacheStateOptions,
  unloadIdleModels,
  type CacheNotice,
  type ModelCacheDevice,
  type ModelCacheEntry,
} from '@features/queue/ui/modelCacheStore';
import { useLoadingModelLabel } from '@features/queue/ui/QueueUiContext';
import { formatCount, formatSecondsShort } from '@platform/i18n/languages';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, IconButton } from '@platform/ui/Button';
import { Scrollable } from '@platform/ui/Scrollable';
import { useQuery } from '@tanstack/react-query';
import { ChevronDownIcon, XIcon } from 'lucide-react';
import { useCallback, useId, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { Hint, Meter, NoticeRegion, SectionHeader, UsageLine, UsageValue } from './cacheParts';

/** The share of the RAM budget past which the cache starts evicting idle models for the next load. */
const NEARLY_FULL = 0.9;
const ALL_IDLE = 'all';
const LIST_VIEWPORT = { maxH: '15rem' } as const;
const DISCLOSURE_FOCUS = { focusRing: 'outside' } as const;
const DISCLOSURE_HOVER = { color: 'fg' } as const;

/** "GPU 1" for an indexed accelerator, its own name otherwise (MPS). */
const deviceLabel = (device: string, devices: readonly ModelCacheDevice[], t: TFunction): string => {
  const index = getCudaDeviceIndex(device);

  return index === null
    ? (devices.find((candidate) => candidate.device === device)?.name ?? device)
    : t('widgets.queue.caches.gpu', { index });
};

// Model parts outside SubModelType have no label of their own.
const submodelLabel = (submodel: string, t: TFunction): string =>
  t(`widgets.queue.caches.submodel.${submodel}`, { defaultValue: submodel.replaceAll('_', ' ') });

export const ModelCacheSection = () => {
  const { t } = useTranslation();
  const query = useQuery({ ...modelCacheStateOptions(), refetchOnMount: 'always' });
  const loadingModel = useLoadingModelLabel();
  const [busy, setBusy] = useState<string | null>(null);
  const [notice, setNotice] = useState<CacheNotice | null>(null);
  const [showModels, setShowModels] = useState(false);
  const listId = useId();
  const state = query.data;

  const unload = useCallback(
    async (cacheKeys: string[] | null) => {
      setBusy(cacheKeys?.[0] ?? ALL_IDLE);
      setNotice(null);

      try {
        const result = await unloadIdleModels(cacheKeys);
        if (result) {
          setNotice(describeUnloadResult(result, t));
        }
      } catch (error) {
        setNotice({ lines: [getApiErrorMessage(error, t('widgets.queue.caches.unloadFailed'))], tone: 'error' });
      } finally {
        setBusy(null);
      }
    },
    [t]
  );
  const unloadAllIdle = useCallback(() => void unload(null), [unload]);
  const unloadOne = useCallback((cacheKey: string) => void unload([cacheKey]), [unload]);
  const toggleModels = useCallback(() => setShowModels((shown) => !shown), []);

  const idleCount = state?.idleCount ?? 0;
  const ramRatio = state && state.ramLimitBytes > 0 ? state.ramUsedBytes / state.ramLimitBytes : 0;
  const nearlyFull = ramRatio >= NEARLY_FULL;

  return (
    <Box>
      <Stack gap="2">
        <SectionHeader title={t('widgets.queue.caches.modelCache')}>
          <Button
            disabled={idleCount === 0 || busy !== null}
            loading={busy === ALL_IDLE}
            size="xs"
            variant="outline"
            onClick={unloadAllIdle}
          >
            {idleCount > 0
              ? t('widgets.queue.caches.unloadIdleCount', { idle: formatCount(idleCount) })
              : t('widgets.queue.caches.unloadIdle')}
          </Button>
        </SectionHeader>
        {!state ? (
          query.isError ? (
            <Hint tone="error">{getApiErrorMessage(query.error, t('widgets.queue.caches.unavailable'))}</Hint>
          ) : (
            <Hint>{t('widgets.queue.caches.loading')}</Hint>
          )
        ) : (
          <>
            <Stack gap="1">
              <chakra.button
                aria-controls={listId}
                aria-expanded={showModels}
                _focusVisible={DISCLOSURE_FOCUS}
                _hover={DISCLOSURE_HOVER}
                alignItems="center"
                borderRadius="xs"
                cursor="pointer"
                display="flex"
                gap="2"
                textAlign="start"
                type="button"
                onClick={toggleModels}
              >
                <Text flex="1" fontSize="sm" minW="0" truncate>
                  {t('widgets.queue.caches.ram', { count: state.modelCount, models: formatCount(state.modelCount) })}
                </Text>
                <Icon
                  as={ChevronDownIcon}
                  boxSize="3"
                  color="fg.muted"
                  transform={showModels ? 'rotate(180deg)' : undefined}
                  transitionDuration="fast"
                  transitionProperty="transform"
                />
                <UsageValue warning={nearlyFull}>
                  {formatModelCacheRange(state.ramUsedBytes, state.ramLimitBytes)}
                </UsageValue>
              </chakra.button>
              <Meter
                label={t('widgets.queue.caches.ramUsage', {
                  limit: formatModelCacheBytes(state.ramLimitBytes),
                  used: formatModelCacheBytes(state.ramUsedBytes),
                })}
                ratio={ramRatio}
                warning={nearlyFull}
              />
            </Stack>
            {showModels ? (
              <ModelList
                busy={busy}
                devices={state.devices}
                id={listId}
                models={state.models}
                now={query.dataUpdatedAt}
                onUnload={unloadOne}
              />
            ) : null}
            {nearlyFull ? <Hint>{t('widgets.queue.caches.nearlyFull')}</Hint> : null}
            {state.devices.map((device) => {
              const label = deviceLabel(device.device, state.devices, t);

              return (
                <UsageLine
                  key={device.device}
                  label={
                    device.heldName
                      ? t('widgets.queue.caches.deviceHolds', { device: label, model: device.heldName })
                      : t('widgets.queue.caches.deviceEmpty', { device: label })
                  }
                  meterLabel={t('widgets.queue.caches.deviceUsage', {
                    limit: formatModelCacheBytes(device.vramLimitBytes),
                    name: device.name,
                    used: formatModelCacheBytes(device.vramUsedBytes),
                  })}
                  ratio={device.vramLimitBytes ? device.vramUsedBytes / device.vramLimitBytes : null}
                  value={
                    device.vramLimitBytes
                      ? formatModelCacheRange(device.vramUsedBytes, device.vramLimitBytes)
                      : formatModelCacheBytes(device.vramUsedBytes)
                  }
                />
              );
            })}
            {loadingModel ? <Hint>{t('widgets.queue.loadingModel', { model: loadingModel })}</Hint> : null}
            {state.stale ? <Hint>{t('widgets.queue.caches.stale')}</Hint> : null}
          </>
        )}
      </Stack>
      <NoticeRegion notice={notice} />
    </Box>
  );
};

interface ModelListProps {
  busy: string | null;
  devices: readonly ModelCacheDevice[];
  id: string;
  models: readonly ModelCacheEntry[];
  /** When the list was read; idle times count from it. */
  now: number;
  onUnload: (cacheKey: string) => void;
}

const ModelList = ({ busy, devices, id, models, now, onUnload }: ModelListProps) => {
  const { t } = useTranslation();

  if (models.length === 0) {
    return (
      <Box id={id}>
        <Hint>{t('widgets.queue.caches.noModels')}</Hint>
      </Box>
    );
  }

  return (
    <Box id={id}>
      <Scrollable label={t('widgets.queue.caches.modelsHeld')} viewportProps={LIST_VIEWPORT}>
        <Stack as="ul" gap="1.5" listStyleType="none" pe="1">
          {models.map((model) => (
            <ModelRow
              key={`${model.cacheKey}@${model.cacheDevice}`}
              busy={busy}
              devices={devices}
              model={model}
              now={now}
              onUnload={onUnload}
            />
          ))}
        </Stack>
      </Scrollable>
    </Box>
  );
};

interface ModelRowProps {
  busy: string | null;
  devices: readonly ModelCacheDevice[];
  model: ModelCacheEntry;
  now: number;
  onUnload: (cacheKey: string) => void;
}

const ModelRow = ({ busy, devices, model, now, onUnload }: ModelRowProps) => {
  const { i18n, t } = useTranslation();
  const name = model.submodel ? `${model.name} · ${submodelLabel(model.submodel, t)}` : model.name;
  const location = model.device
    ? model.vramBytes < model.sizeBytes
      ? t('widgets.queue.caches.partlyOn', { device: deviceLabel(model.device, devices, t) })
      : deviceLabel(model.device, devices, t)
    : t('widgets.queue.caches.inRam');
  const idleSeconds = model.idleSince ? Math.max(0, (now - Date.parse(model.idleSince)) / 1_000) : null;
  const handleUnload = useCallback(() => onUnload(model.cacheKey), [model.cacheKey, onUnload]);

  return (
    <HStack as="li" gap="2">
      <Stack flex="1" gap="0" minW="0">
        <Text fontSize="sm" truncate>
          {name}
        </Text>
        <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums" truncate>
          {`${formatModelCacheBytes(model.sizeBytes)} · ${location}`}
        </Text>
      </Stack>
      <Text
        color={model.inUse ? 'accent.fg' : 'fg.muted'}
        flexShrink="0"
        fontSize="sm"
        fontVariantNumeric="tabular-nums"
      >
        {model.inUse
          ? t('widgets.queue.caches.inUse')
          : idleSeconds === null || Number.isNaN(idleSeconds)
            ? t('widgets.queue.caches.idle')
            : t('widgets.queue.caches.idleFor', { duration: formatSecondsShort(idleSeconds, i18n.language) })}
      </Text>
      <IconButton
        aria-label={t('widgets.queue.caches.unloadModel', { name })}
        disabled={busy !== null}
        loading={busy === model.cacheKey}
        size="xs"
        tooltip={t('widgets.queue.caches.unloadModel', { name })}
        unavailableReason={model.inUse ? t('widgets.queue.caches.inUseReason') : undefined}
        variant="ghost"
        onClick={handleUnload}
      >
        <Icon as={XIcon} boxSize="3" />
      </IconButton>
    </HStack>
  );
};
