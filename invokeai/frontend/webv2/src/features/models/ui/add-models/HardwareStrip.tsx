import type { ModelInstallJob, StarterDevice } from '@features/models/core/types';
import type { ReactNode } from 'react';

import { Box, Flex, Icon, Link, Menu, Portal, Text } from '@chakra-ui/react';
import { ensureInstallsLoaded, useInstallsSelector, useInstallProgress } from '@features/models/data/installsStore';
import { ensureStartersLoaded, refreshStarters, useStartersSelector } from '@features/models/data/startersStore';
import {
  buildInstallQueueRows,
  resolveInstallProgress,
  summarizeInstallQueue,
} from '@features/models/ui/install-queue/queueModel';
import {
  requestAddModelsSearch,
  setQueueExpanded,
  updateModelsUi,
  useModelsUiSelector,
} from '@features/models/ui/uiStore';
import { formatBytes } from '@platform/i18n/languages';
import { useMountEffect } from '@platform/react/useMountEffect';
import { DOCS_URL } from '@platform/runtime/appMetadata';
import { Button } from '@platform/ui/Button';
import { MenuContent } from '@platform/ui/Menu';
import { CheckIcon, ChevronDownIcon, ChevronRightIcon, CpuIcon, ExternalLinkIcon } from 'lucide-react';
import { useCallback, createContext, use, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

const PreviewContext = createContext<{ device: StarterDevice | null; select: (device: string | null) => void }>({
  device: null,
  select: () => undefined,
});

export const StarterPreview = ({ children }: { children: ReactNode }) => {
  const [id, select] = useState<string | null>(null);
  const device = useStartersSelector(
    (snapshot) => snapshot.response?.catalog?.devices.find((candidate) => candidate.id === id) ?? null
  );
  const value = useMemo(() => ({ device, select }), [device]);
  return <PreviewContext value={value}>{children}</PreviewContext>;
};

export const usePreviewDevice = () => use(PreviewContext).device;

const Remaining = ({ job }: { job: ModelInstallJob }) => {
  const { t } = useTranslation('catalog');
  const { bytes, totalBytes } = resolveInstallProgress(job, useInstallProgress(job.id));
  return totalBytes > bytes ? <> · {t('models.catalog.left', { size: formatBytes(totalBytes - bytes) })}</> : null;
};

const QueueTrigger = () => {
  const { t } = useTranslation('catalog');
  const { jobs, dismissedJobIds, error } = useInstallsSelector((snapshot) => snapshot);
  const expanded = useModelsUiSelector((snapshot) => snapshot.queueExpanded);
  const summary = useMemo(
    () => summarizeInstallQueue(buildInstallQueueRows(jobs, dismissedJobIds)),
    [jobs, dismissedJobIds]
  );
  const detail = [
    summary.downloading && t('models.queueDownloadingCount', { count: summary.downloading }),
    summary.installing && t('models.queueInstallingCount', { count: summary.installing }),
    summary.queued && t('models.queueQueuedCount', { count: summary.queued }),
    summary.paused && t('models.queuePausedCount', { count: summary.paused }),
    summary.attention && t('models.queueAttentionCount', { count: summary.attention }),
  ]
    .filter(Boolean)
    .join(' · ');
  const downloading = summary.downloading === 1 ? jobs.find((job) => job.status === 'downloading') : null;
  const toggle = useCallback(() => setQueueExpanded(!expanded), [expanded]);
  return (
    <Button
      aria-expanded={expanded}
      data-install-queue-trigger=""
      variant={expanded ? 'subtle' : 'ghost'}
      size="md"
      fontVariantNumeric="tabular-nums"
      h="auto"
      minH="7"
      maxW="50%"
      whiteSpace="normal"
      onClick={toggle}
    >
      <Box as="span">
        {t('models.catalog.queue')}
        <Text as="span" color={error || summary.attention ? 'fg' : 'fg.muted'}>
          {' · '}
          {error ? t('common.error') : detail || t('models.catalog.idle')}
          {downloading && !error ? <Remaining job={downloading} /> : null}
        </Text>
      </Box>
      <Icon as={expanded ? ChevronDownIcon : ChevronRightIcon} boxSize="3" />
    </Button>
  );
};

const DEVICE_MENU_POSITION = { placement: 'bottom-start' } as const;
export const HardwareStrip = () => {
  const { t } = useTranslation('catalog');
  useMountEffect(() => {
    ensureStartersLoaded();
    ensureInstallsLoaded();
  });
  const catalog = useStartersSelector((snapshot) => snapshot.response?.catalog);
  const { device, select } = use(PreviewContext);
  const devices = catalog?.devices ?? [];
  const shared = devices.some((item) => item.kind === 'mps');
  const memory = (bytes: number) => formatBytes(bytes, { binary: true });
  const deviceLabel = (item: StarterDevice) =>
    [
      item.name,
      item.memory_bytes && item.kind !== 'mps' ? t('models.catalog.vram', { size: memory(item.memory_bytes) }) : null,
    ]
      .filter(Boolean)
      .join(' · ');
  const summary = [
    devices.map(deviceLabel).join(' + '),
    catalog?.ram_bytes
      ? t(shared ? 'models.catalog.shared' : 'models.catalog.ram', { size: memory(catalog.ram_bytes) })
      : null,
    catalog && catalog.free_bytes !== null ? t('models.catalog.free', { size: formatBytes(catalog.free_bytes) }) : null,
  ]
    .filter(Boolean)
    .join(' · ');
  const selectItem = useCallback(
    ({ value }: { value: string }) => {
      if (value === 'setup') {
        requestAddModelsSearch('');
        updateModelsUi({ firstImageOpen: true });
        select(null);
      } else if (value === 'refresh') {
        void refreshStarters();
      } else if (value !== 'docs') {
        select(value === 'all' ? null : value);
      }
    },
    [select]
  );
  return (
    <Flex
      align="center"
      px="1"
      py="1.5"
      gap="2"
      justify="space-between"
      borderBottomWidth="1px"
      borderColor="border.subtle"
    >
      <Menu.Root lazyMount unmountOnExit positioning={DEVICE_MENU_POSITION} onSelect={selectItem}>
        <Menu.Trigger asChild>
          <Button
            variant="ghost"
            size="md"
            minW="0"
            px="2"
            maxW="full"
            justifyContent="start"
            flex="0 1 auto"
            fontVariantNumeric="tabular-nums"
          >
            <Icon as={CpuIcon} color="fg.muted" boxSize="3.5" me="1" />
            <Text as="span" color="fg.muted">
              {t('models.catalog.runsOn')}
            </Text>
            <Text as="span" truncate>
              {device ? t('models.catalog.previewing', { name: device.name }) : summary || t('models.catalog.unknown')}
            </Text>
            <Icon as={ChevronDownIcon} boxSize="3" />
          </Button>
        </Menu.Trigger>
        <Portal>
          <Menu.Positioner>
            <MenuContent maxW="min(25rem, 95vw)" minW="min(17rem, 90vw)">
              <Text p="2" fontSize="md">
                {summary}
              </Text>
              {shared && devices[0]?.memory_bytes ? (
                <Text px="2" pb="2" color="fg.muted">
                  {t('models.catalog.availableForModels', { size: memory(devices[0].memory_bytes) })}
                </Text>
              ) : null}
              {devices.length > 1 ? (
                <Menu.ItemGroup>
                  <Menu.ItemGroupLabel>{t('models.catalog.checkFit')}</Menu.ItemGroupLabel>
                  <Menu.Item value="all">
                    {!device ? <CheckIcon /> : null}
                    {t('models.catalog.allDevices')}
                  </Menu.Item>
                  {devices.map((item) => (
                    <Menu.Item key={item.id} value={item.id}>
                      {device === item ? <CheckIcon /> : null}
                      {deviceLabel(item)}
                    </Menu.Item>
                  ))}
                  <Text p="2" color="fg.muted">
                    {t('models.catalog.preview')}
                  </Text>
                </Menu.ItemGroup>
              ) : null}
              <Menu.Separator />
              <Menu.Item value="refresh">{t('common.refresh')}</Menu.Item>
              <Menu.Item value="setup">{t('models.catalog.setup')}</Menu.Item>
              <Menu.Item value="docs" asChild>
                <Link href={`${DOCS_URL}start-here/system-requirements/`} rel="noreferrer" target="_blank">
                  {t('models.launchpad.hardwareRequirements')}
                  <ExternalLinkIcon />
                </Link>
              </Menu.Item>
            </MenuContent>
          </Menu.Positioner>
        </Portal>
      </Menu.Root>
      <QueueTrigger />
    </Flex>
  );
};
