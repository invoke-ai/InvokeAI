import type { StarterBuild, StarterCatalog, StarterModel, StarterRow } from '@features/models/core/types';

import { Box, chakra, Flex, Grid, Icon, Stack, Text } from '@chakra-ui/react';
import { getModelBaseLabel } from '@features/models/core/baseIdentity';
import { hasFamily, isReady, isRepair, missingRecord } from '@features/models/core/starters';
import {
  ensureFp8StorageSupportLoaded,
  isFp8StorageSupported,
  useFp8StorageSupportSelector,
} from '@features/models/data/fp8StorageSupportStore';
import { openInstallQueue, openModelDetail } from '@features/models/ui/uiStore';
import { formatBytes } from '@platform/i18n/languages';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button } from '@platform/ui/Button';
import {
  ArrowRightIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  CircleHelpIcon,
  CircleIcon,
  CircleSlashIcon,
  XIcon,
} from 'lucide-react';
import { useCallback, useId, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { InstallOptions } from './InstallOptions';
import { StarterSourceLinks } from './StarterSourceLinks';

const VERDICTS = {
  fits: { icon: CircleIcon, color: 'fg.success', label: 'models.catalog.fits' },
  slower: { icon: CircleSlashIcon, color: 'fg.warning', label: 'models.starter.slower' },
  blocked: { icon: XIcon, color: 'fg.error', label: 'models.catalog.blocked' },
  unknown: { icon: CircleHelpIcon, color: 'fg.muted', label: 'models.catalog.unknown' },
};

export const Verdict = ({ build, recommended = false }: { build: StarterBuild; recommended?: boolean }) => {
  const { t } = useTranslation('catalog');
  const verdict = VERDICTS[build.fit];
  return (
    <Text as="span" fontSize="sm">
      <Icon
        as={verdict.icon}
        color={verdict.color}
        boxSize={build.fit === 'fits' ? '2' : '3'}
        verticalAlign="middle"
        me="1.5"
        fill={build.fit === 'fits' ? 'currentColor' : 'none'}
      />
      {t(verdict.label)}
      {build.estimated ? (
        <Text as="span" color="fg.muted">
          {' '}
          · {t('models.catalog.est')}
        </Text>
      ) : null}
      {recommended ? (
        <Text as="span" color="fg.muted">
          {' '}
          · {t('models.launchpad.recommended')}
        </Text>
      ) : null}
    </Text>
  );
};

const BUILD_GRID = {
  gridTemplateColumns: '1rem minmax(5rem, .6fr) minmax(8rem, 1.55fr) 5.5rem 5.5rem minmax(7rem, 1fr)',
  gap: '2',
  alignItems: 'center',
  py: '2',
  px: '2',
  fontSize: 'md',
  fontVariantNumeric: 'tabular-nums',
  '&:is(label):hover, &:focus-within': { bg: 'bg.muted' },
  '@container (width < 42rem)': {
    gridTemplateColumns: '1rem minmax(0,1fr) minmax(0,1fr)',
    '& > [data-description]': { gridColumn: '2/-1', gridRow: '2' },
    '& > [data-size]': { gridColumn: '2' },
    '& > [data-fit]': { gridColumn: '3', gridRow: '1' },
  },
} as const;
const HEADER_CSS = { ...BUILD_GRID, '@container (width < 42rem)': { display: 'none' } } as const;
const NARROW_LABEL = { display: 'none', '@container (width < 42rem)': { display: 'inline' } } as const;
const FILE_CSS = {
  gridTemplateColumns: 'minmax(4rem,.45fr) minmax(0,1.5fr) 5rem minmax(6rem,.65fr)',
  '@container (width < 34rem)': { gridTemplateColumns: 'minmax(0,1fr) minmax(0,1fr)' },
} as const;

const BuildChoice = ({
  build,
  group,
  selected,
  recommended,
  onSelect,
}: {
  build: StarterBuild;
  group: string;
  selected: boolean;
  recommended: boolean;
  onSelect: (build: StarterBuild) => void;
}) => {
  const { t } = useTranslation('catalog');
  const id = useId();
  const blocked = build.fit === 'blocked';
  const choose = useCallback(() => onSelect(build), [onSelect, build]);
  const size = build.files.find((file) => file.source === build.source)?.size_bytes;
  return (
    <chakra.div
      as={blocked ? 'div' : 'label'}
      display="grid"
      css={BUILD_GRID}
      borderTopWidth="1px"
      borderColor="border.subtle"
      bg={selected ? 'accent.subtle' : undefined}
      cursor={blocked ? 'default' : 'pointer'}
    >
      <chakra.input
        type="radio"
        name={group}
        value={build.source}
        checked={selected}
        disabled={blocked}
        aria-label={build.label}
        aria-describedby={`${id}-meaning ${id}-download ${id}-bytes ${id}-memory ${id}-required ${id}-fit`}
        onChange={choose}
        cursor={blocked ? 'default' : 'pointer'}
        accentColor="accent.solid"
      />
      <Text as="span" fontWeight="600">
        {build.label}
        {isReady(build) ? <Icon as={CheckIcon} color="fg.success" aria-label={t('models.installed')} /> : null}
      </Text>
      <Text id={`${id}-meaning`} as="span" data-description="" color="fg.muted">
        {build.meaning}
      </Text>
      <Text as="span" data-size="">
        <Box id={`${id}-download`} as="span" css={NARROW_LABEL}>
          {t('models.catalog.download')}{' '}
        </Box>
        <span id={`${id}-bytes`}>{formatBytes(size)}</span>
      </Text>
      <Text as="span">
        <Box id={`${id}-memory`} as="span" css={NARROW_LABEL}>
          {t('models.catalog.memory')}{' '}
        </Box>
        <span id={`${id}-required`}>{formatBytes(build.memory_bytes)}</span>
      </Text>
      <Box as="span" data-fit="">
        <span id={`${id}-fit`}>
          <Verdict build={build} recommended={recommended} />
          {build.reason ? (
            <Text as="span" display="block" color="fg.muted">
              {build.reason}
            </Text>
          ) : null}
        </span>
        {blocked ? (
          <Button
            size="sm"
            variant="outline"
            mt="1.5"
            maxW="full"
            h="auto"
            minH="6"
            whiteSpace="normal"
            aria-pressed={selected}
            onClick={choose}
          >
            {t('models.catalog.reviewAnyway')} · {build.label}
          </Button>
        ) : null}
      </Box>
    </chakra.div>
  );
};

export type RelatedHandler = (scope: 'addons' | 'components', family: string) => void;

const Related = ({
  model,
  catalog,
  bySource,
  onRelated,
}: {
  model: StarterModel;
  catalog: StarterCatalog;
  bySource: ReadonlyMap<string, StarterModel>;
  onRelated: RelatedHandler;
}) => {
  const { t } = useTranslation('catalog');
  const addons: string[] = [];
  const decoders: string[] = [];
  for (const row of catalog.rows) {
    const build = row.builds[0];
    const entry = build && bySource.get(build.source);
    if (!entry || !hasFamily(entry, model.base)) {
      continue;
    }
    const title = [row.name, build.download_bytes ? formatBytes(build.download_bytes) : null].filter(Boolean).join(' ');
    if (row.scope === 'addons' && addons.length < 2) {
      addons.push(title);
    }
    if (entry.type === 'tiny_autoencoder') {
      decoders.push(title);
    }
  }
  const showAddons = useCallback(() => onRelated('addons', model.base), [onRelated, model.base]);
  const showPreviews = useCallback(() => onRelated('components', model.base), [onRelated, model.base]);
  if (!addons.length && !decoders.length) {
    return null;
  }
  return (
    <Stack gap="1" fontSize="sm">
      <Text fontSize="md" fontWeight="600">
        {t('models.catalog.goesWith', { family: getModelBaseLabel(model.base) })}
      </Text>
      {addons.length ? (
        <Flex align="center" gap="2">
          <Button size="md" variant="ghost" colorPalette="accent" color="fg" onClick={showAddons}>
            {t('models.catalog.addons')} <ArrowRightIcon />
          </Button>
          <Text color="fg.muted">{addons.join(', ')}</Text>
        </Flex>
      ) : null}
      {decoders.length ? (
        <Flex align="center" gap="2">
          <Button size="md" variant="ghost" colorPalette="accent" color="fg" onClick={showPreviews}>
            {t('models.catalog.livePreviews')} <ArrowRightIcon />
          </Button>
          <Text color="fg.muted">
            {decoders.join(', ')} · {t('models.catalog.previewSettings')}
          </Text>
        </Flex>
      ) : null}
    </Stack>
  );
};

export const StarterPlan = ({
  row,
  build,
  catalog,
  bySource,
  active,
  current,
  reviewed,
  fp8,
  onFp8,
  onSelect,
  onInstall,
  onRelated,
}: {
  row: StarterRow;
  build: StarterBuild;
  catalog: StarterCatalog;
  bySource: ReadonlyMap<string, StarterModel>;
  active: boolean;
  current: boolean;
  reviewed: boolean;
  fp8: boolean;
  onFp8: (enabled: boolean) => void;
  onSelect: (build: StarterBuild) => void;
  onInstall: () => void;
  onRelated: RelatedHandler;
}) => {
  const { t } = useTranslation('catalog');
  const group = useId();
  const model = bySource.get(build.source)!;
  const [options, setOptions] = useState(false);
  const toggleOptions = useCallback(() => setOptions(!options), [options]);
  const mainKey = build.files.find((file) => file.source === build.source)?.installed_key;
  const missingKey = missingRecord(build)?.missing_key;
  const format = model.format ?? build.storage_format;
  const supportsFp8 = useFp8StorageSupportSelector(
    (snapshot) => format && isFp8StorageSupported(snapshot, { base: model.base, type: model.type, format })
  );
  useMountEffect(() => {
    void ensureFp8StorageSupportLoaded();
  });
  const ready = isReady(build);
  const action = useCallback(() => {
    if (missingKey) {
      openModelDetail(missingKey);
    } else if (ready && mainKey) {
      openModelDetail(mainKey);
    } else if (active) {
      openInstallQueue();
    } else {
      onInstall();
    }
  }, [missingKey, ready, mainKey, active, onInstall]);
  const size = build.download_bytes === null ? t('models.catalog.unknownSize') : formatBytes(build.download_bytes);
  const installLabel = `${t(build.fit === 'blocked' ? 'models.catalog.installAnyway' : isRepair(build) ? 'models.starter.repair' : 'models.install')} ${build.label} · ${size}`;
  const actionLabel = missingKey
    ? t('models.missingFile')
    : ready
      ? t('models.viewModel')
      : active
        ? t('models.launchpad.openQueue')
        : installLabel;
  return (
    <Stack borderTopWidth="1px" borderColor="border.subtle" gap="2.5" p="3" fontSize="md" overflowWrap="anywhere">
      <Flex align="center" gap="2" wrap="wrap" color="fg.muted">
        {row.license ? <Text>{row.license}</Text> : null}
        <StarterSourceLinks name={model.name} urls={model.source_urls} />
        {build.gated ? (
          <Text color="fg" fontWeight="600">
            {t('models.catalog.gated')}
          </Text>
        ) : null}
        <Text ms="auto">{catalog.devices.map((device) => device.name).join(' + ')}</Text>
      </Flex>
      <Box role="radiogroup" aria-label={t('models.catalog.showBuilds', { name: row.name })}>
        <Grid css={HEADER_CSS} color="fg.muted" fontSize="sm">
          <Box />
          {t('models.catalog.build')}
          <Text>{t('models.catalog.meaning')}</Text>
          <Text>{t('models.catalog.download')}</Text>
          <Text>{t('models.catalog.memory')}</Text>
          <Text>{t('models.catalog.hardware')}</Text>
        </Grid>
        {row.builds.map((candidate, index) => (
          <BuildChoice
            key={candidate.source}
            group={group}
            build={candidate}
            selected={build === candidate && (candidate.fit !== 'blocked' || reviewed)}
            recommended={!index && (candidate.fit === 'fits' || candidate.fit === 'slower')}
            onSelect={onSelect}
          />
        ))}
      </Box>
      {build.fit !== 'blocked' || reviewed ? (
        <Stack
          p="3"
          borderWidth="1px"
          borderColor="border.subtle"
          bg="bg"
          rounded="lg"
          gap="1.5"
          fontVariantNumeric="tabular-nums"
        >
          <Text fontSize="md" fontWeight="700" mb="1">
            {t('models.catalog.plan', { name: build.label })}
          </Text>
          {build.fit === 'blocked' ? (
            <Text role="alert" fontWeight="600">
              <Icon as={XIcon} color="fg.error" boxSize="3.5" />
              {t('models.catalog.blocked')} · {build.reason}
            </Text>
          ) : null}
          {build.files.map((file) => (
            <Grid key={file.source} css={FILE_CSS} columnGap="2" rowGap="1">
              <Text color="fg.muted">{file.role}</Text>
              <Text>{bySource.get(file.source)?.name ?? file.source}</Text>
              <Text>{file.missing_key ? null : formatBytes(file.installed_key ? 0 : file.size_bytes)}</Text>
              <Text color={file.installed_key ? 'fg' : 'fg.muted'}>
                {file.missing_key ? (
                  t('models.missingFile')
                ) : file.installed_key ? (
                  <>
                    <Icon as={CheckIcon} color="fg.success" boxSize="3" /> {t('models.starter.reuse')}
                  </>
                ) : (
                  t('models.catalog.download')
                )}
              </Text>
            </Grid>
          ))}
          <Flex align="center" gap="2" wrap="wrap" borderTopWidth="1px" borderColor="border.subtle" mt="1.5" pt="2">
            {!missingKey && !mainKey && supportsFp8 ? (
              <>
                <Button variant="ghost" aria-expanded={options} onClick={toggleOptions} size="sm">
                  {t('models.catalog.options')}
                  {options ? <ChevronUpIcon /> : <ChevronDownIcon />}
                </Button>
                {options ? (
                  <InstallOptions fp8Storage={fp8} onSetFp8Storage={onFp8} />
                ) : (
                  <Text color="fg.muted">
                    {t('models.installFp8Storage')} · {t(fp8 ? 'common.on' : 'common.auto')}
                  </Text>
                )}
              </>
            ) : null}
            {!missingKey ? (
              <Text color="fg.muted" aria-live="polite">
                {t('models.catalog.total', { size })}
                {catalog.free_bytes !== null
                  ? ` · ${t('models.catalog.free', { size: formatBytes(catalog.free_bytes) })}`
                  : null}
              </Text>
            ) : null}
            <Button
              ms="auto"
              disabled={!current && !active}
              aria-label={active ? undefined : `${actionLabel} · ${row.name}`}
              colorPalette={build.fit === 'blocked' ? 'orange' : undefined}
              variant={ready || missingKey ? 'outline' : 'solid'}
              onClick={action}
              size="lg"
              h="auto"
              minH="8"
              whiteSpace="normal"
            >
              {actionLabel}
            </Button>
          </Flex>
        </Stack>
      ) : null}
      {row.scope === 'models' ? (
        <Related model={model} catalog={catalog} bySource={bySource} onRelated={onRelated} />
      ) : null}
    </Stack>
  );
};
