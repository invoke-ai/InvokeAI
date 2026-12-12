import type { ModelInstallJob, StarterBuild, StarterModel, StarterModelResponse } from '@features/models/core/types';

import { Box, Flex, Icon, Stack, Text } from '@chakra-ui/react';
import { indexStarters, isReady, missingRecord } from '@features/models/core/starters';
import {
  getInstallJobSourceString,
  useInstallProgress,
  useInstallsSelector,
} from '@features/models/data/installsStore';
import { getModelsSnapshot, refreshModels, useModelsSelector } from '@features/models/data/modelsStore';
import {
  getStartersSnapshot,
  isStarterPlanCurrent,
  offerBuild,
  refreshStarters,
  resolveStarterPreset,
  useStartersSelector,
} from '@features/models/data/startersStore';
import { resolveInstallProgress } from '@features/models/ui/install-queue/queueModel';
import { openStarterInGenerate, updateModelsUi } from '@features/models/ui/uiStore';
import { formatBytes } from '@platform/i18n/languages';
import { Button } from '@platform/ui/Button';
import { ChevronDownIcon, ChevronUpIcon, ImageIcon } from 'lucide-react';
import { useCallback, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { isInstalling, useStarterInstall } from './useStarterInstall';

interface OfferActions {
  onMissing: (key: string) => void;
  onOpenQueue: () => void;
  onBrowse: (scope: 'models' | 'hosted', query: string) => void;
  onAddKey: (provider: string) => void;
}

const DownloadStatus = ({ job }: { job: ModelInstallJob }) => {
  const { t } = useTranslation();
  const { ratio } = resolveInstallProgress(job, useInstallProgress(job.id));
  return (
    <>
      {job.status === 'paused' ? t('models.statusPaused') : t('models.statusDownloading')}
      {ratio !== null ? ` ${Math.round(ratio * 100)}%` : null}
    </>
  );
};

const Files = ({ build, bySource }: { build: StarterBuild; bySource: ReadonlyMap<string, StarterModel> }) => {
  const { t } = useTranslation();
  return (
    <Stack gap="1.5" fontSize="md" borderTopWidth="1px" borderColor="border.subtle" pt="2.5">
      {build.files.map((file) => {
        const model = bySource.get(file.source);
        const purpose =
          model?.type === 'main'
            ? t('models.starter.render')
            : model?.type === 'vae'
              ? t('models.starter.decode')
              : model?.type.endsWith('_encoder')
                ? t('models.starter.encode')
                : file.role;
        return (
          <Flex key={file.source} gap="2" wrap="wrap" align="center">
            <Text fontWeight="500">{model?.name ?? file.role}</Text>
            <Text color="fg.muted" flex="1 1 auto">
              {purpose}
            </Text>
            <Text fontVariantNumeric="tabular-nums">
              {file.missing_key
                ? t('models.missingFile')
                : file.installed_key
                  ? t('models.starter.reuse')
                  : formatBytes(file.size_bytes)}
            </Text>
          </Flex>
        );
      })}
    </Stack>
  );
};

const LocalOffer = ({
  response,
  setup,
  onMissing,
  onBrowse,
  onOpenQueue,
}: Pick<OfferActions, 'onBrowse' | 'onOpenQueue' | 'onMissing'> & {
  response: StarterModelResponse;
  setup: NonNullable<ReturnType<typeof offerBuild>>;
}) => {
  const { t } = useTranslation();
  const { offer, row, build } = setup;
  const [expanded, setExpanded] = useState(false);
  const { bySource } = useMemo(() => indexStarters(response.starter_models), [response]);
  const { install, active, current, revision } = useStarterInstall(bySource);
  const job = useInstallsSelector((snapshot) =>
    snapshot.jobs.find(
      (candidate) =>
        (candidate.status === 'downloading' || candidate.status === 'paused') &&
        build.files.some((file) => file.source === getInstallJobSourceString(candidate))
    )
  );
  const missing = build.files.filter((file) => file.installed_key === null);
  const mainKey = build.files.find((file) => file.source === build.source)?.installed_key;
  const missingKey = missingRecord(build)?.missing_key;
  const complete = isReady(build) && mainKey;
  const inventoryError = useModelsSelector((snapshot) => snapshot.error);
  const inLibrary = useModelsSelector(
    (snapshot) =>
      !!complete &&
      snapshot.status === 'loaded' &&
      !snapshot.error &&
      !!resolveStarterPreset(complete, response, snapshot.modelsByKey)
  );
  const ready = current && complete && inLibrary ? complete : null;
  const retryInventory = complete && !inLibrary;
  const busy = isInstalling(build, active);
  const partial = missing.length < build.files.length;
  const heading = ready
    ? t('models.starter.ready', { name: row.name })
    : busy
      ? t('models.starter.settingUp', { name: row.name })
      : missing.length && (missingKey || partial)
        ? t('models.starter.missing', { name: row.name, files: missing.map((file) => file.role).join(', ') })
        : row.name;
  const submit = useCallback(() => {
    if (busy) {
      onOpenQueue();
      return;
    }
    if (!isStarterPlanCurrent(revision)) {
      return;
    }
    if (missingKey) {
      onMissing(missingKey);
    } else if (complete) {
      const library = getModelsSnapshot();
      if (
        ready &&
        library.status === 'loaded' &&
        !library.error &&
        resolveStarterPreset(ready, getStartersSnapshot().response, library.modelsByKey)
      ) {
        openStarterInGenerate(ready);
      } else {
        void refreshModels();
        void refreshStarters();
      }
    } else {
      updateModelsUi({ firstImageOpen: true });
      void install(build);
    }
  }, [busy, revision, missingKey, complete, ready, install, build, onMissing, onOpenQueue]);
  const toggle = useCallback(() => setExpanded(!expanded), [expanded]);
  const browseHosted = useCallback(() => onBrowse('hosted', ''), [onBrowse]);
  const alternatives = (response.catalog?.rows ?? []).filter(
    (candidate) =>
      candidate.scope === 'models' &&
      candidate !== row &&
      (candidate.builds[0]?.fit === 'fits' || candidate.builds[0]?.fit === 'slower')
  );
  const edit = alternatives.find((candidate) => /edit/i.test(candidate.task));
  const video = alternatives.find((candidate) => /video/i.test(candidate.task));
  const lighter =
    !edit && !video
      ? alternatives.find(
          (candidate) => (candidate.builds[0]?.download_bytes ?? Infinity) < (build.download_bytes ?? 0)
        )
      : null;
  const suggestions = [
    { candidate: edit, label: t('models.starter.edit') },
    { candidate: video, label: t('models.starter.video') },
    { candidate: lighter, label: t('models.starter.lighter') },
  ];
  const action = busy
    ? t('models.launchpad.openQueue')
    : !current
      ? t('models.loadingModels')
      : missingKey
        ? t('models.missingFile')
        : ready
          ? t('models.starter.open')
          : retryInventory
            ? t(inventoryError ? 'common.retry' : 'models.refreshList')
            : [partial ? t('models.starter.repair') : t('models.install'), formatBytes(build.download_bytes)].join(
                ' · '
              );
  return (
    <>
      <Flex gap="3" align="center" wrap="wrap">
        <Stack gap="0.5" flex="1 1 15rem" aria-live="polite">
          <Text fontSize="lg" fontWeight="600">
            {heading}
            {(!busy && !partial) || ready ? (
              <Text as="span" fontSize="md" fontWeight="400" color="fg.muted" fontVariantNumeric="tabular-nums">
                {' '}
                · {t('models.starter.preset', { width: offer.width, height: offer.height, steps: offer.steps })}
              </Text>
            ) : null}
          </Text>
          <Text color="fg.muted" fontSize="sm">
            {!current ? (
              t('models.loadingModels')
            ) : retryInventory ? (
              t(inventoryError ? 'models.refreshFailed' : 'models.starter.verify')
            ) : ready ? (
              t('models.starter.newDraft')
            ) : busy || partial ? (
              <>
                {t('models.starter.progress', { done: build.files.length - missing.length, total: build.files.length })}
                {job ? (
                  <>
                    {' '}
                    · <DownloadStatus job={job} />
                  </>
                ) : null}
              </>
            ) : (
              [
                offer.evidence,
                t('models.fileCount', { count: build.files.length }),
                row.license,
                build.gated === false ? t('models.starter.noAccount') : null,
              ]
                .filter(Boolean)
                .join(' · ')
            )}
          </Text>
        </Stack>
        <Flex gap="2" align="center" wrap="wrap" ms="auto">
          <Button size="md" variant="ghost" color="fg.muted" aria-expanded={expanded} onClick={toggle}>
            {t('models.starter.files')}
            <Icon as={expanded ? ChevronUpIcon : ChevronDownIcon} boxSize="3" />
          </Button>
          <Button
            size="lg"
            fontVariantNumeric="tabular-nums"
            onClick={submit}
            disabled={!current && !busy}
            aria-label={busy || complete ? undefined : `${action} · ${row.name}`}
          >
            {action}
          </Button>
        </Flex>
      </Flex>
      {expanded ? <Files build={build} bySource={bySource} /> : null}
      {!complete && !busy ? (
        <Flex
          wrap="wrap"
          align="center"
          columnGap="3"
          rowGap="1"
          borderTopWidth="1px"
          borderColor="border.subtle"
          pt="2"
        >
          <Text color="fg.muted" fontSize="sm">
            {t('models.starter.alternates')}
          </Text>
          <Flex align="center" wrap="wrap" columnGap="2" rowGap="1">
            {suggestions.map(({ candidate, label }) =>
              candidate ? (
                <Alternative
                  key={candidate.name}
                  name={candidate.name}
                  label={candidate.builds[0]?.fit === 'slower' ? `${label} (${t('models.starter.slower')})` : label}
                  size={candidate.builds[0]?.download_bytes}
                  onBrowse={onBrowse}
                />
              ) : null
            )}
            <AlternativeAction
              label={t('models.starter.withoutDownload')}
              detail={t('models.starter.hostedModels')}
              onClick={browseHosted}
            />
          </Flex>
        </Flex>
      ) : null}
    </>
  );
};

const Alternative = ({
  name,
  size,
  label,
  onBrowse,
}: Pick<OfferActions, 'onBrowse'> & { name: string; size?: number | null; label: string }) => {
  const browse = useCallback(() => onBrowse('models', name), [onBrowse, name]);
  const detail = typeof size === 'number' ? `${name} · ${formatBytes(size)}` : name;
  return <AlternativeAction label={label} detail={detail} onClick={browse} />;
};

const AlternativeAction = ({ label, detail, onClick }: { label: string; detail: string; onClick: () => void }) => (
  <Button
    size="md"
    variant="ghost"
    alignItems="start"
    flexDirection="column"
    gap="0"
    h="auto"
    py="1"
    px="2"
    whiteSpace="normal"
    textAlign="start"
    onClick={onClick}
  >
    {label}
    <Text as="span" color="fg.muted" fontSize="sm" fontWeight="400" fontVariantNumeric="tabular-nums">
      {detail}
    </Text>
  </Button>
);

const HostedOffer = ({
  response,
  onAddKey,
  onBrowse,
}: Pick<OfferActions, 'onBrowse' | 'onAddKey'> & { response: StarterModelResponse }) => {
  const { t } = useTranslation();
  const cpu = response.catalog?.devices.every((device) => device.kind === 'cpu');
  const hosted = response.starter_models.find((model) => model.source === 'external://openai/gpt-image-1-mini');
  const configure = useCallback(() => onAddKey('openai'), [onAddKey]);
  const browse = useCallback(() => onBrowse('models', ''), [onBrowse]);
  const providers = useCallback(() => onBrowse('hosted', ''), [onBrowse]);
  return (
    <>
      <Text fontSize="md" color="fg.muted">
        {t(cpu ? 'models.starter.cpu' : 'models.starter.hostedOnly')}
      </Text>
      <Flex align="center" gap="3" wrap="wrap">
        {hosted ? (
          <>
            <Text fontSize="lg" fontWeight="600">
              {hosted.name}{' '}
              <Box as="span" color="fg.muted" fontWeight="400">
                {' '}
                · {t('models.starter.billing', { provider: 'OpenAI' })}
              </Box>
            </Text>
            <Button onClick={configure}>{t('models.starter.addProviderKey', { provider: 'OpenAI' })}</Button>
          </>
        ) : (
          <Button onClick={providers}>{t('models.starter.noDownload')}</Button>
        )}
        <Button variant="ghost" onClick={browse}>
          {t('models.starter.browse')}
        </Button>
      </Flex>
    </>
  );
};

export const FirstImageOffer = ({ onAddKey, onBrowse, onOpenQueue, onMissing }: OfferActions) => {
  const { t } = useTranslation();
  const response = useStartersSelector((snapshot) => snapshot.response);
  const error = useStartersSelector((snapshot) => snapshot.error);
  const setup = response && offerBuild(response);
  if (error) {
    return (
      <Flex align="center" gap="2" wrap="wrap">
        <Text role="alert">{t('models.launchpad.catalogUnavailable')}</Text>
        <Button variant="outline" onClick={refreshStarters}>
          {t('common.retry')}
        </Button>
      </Flex>
    );
  }
  if (!response?.catalog) {
    return null;
  }
  return (
    <Stack
      gap="2.5"
      p="3"
      rounded="lg"
      borderWidth="1px"
      borderColor="border.subtle"
      bg="bg.subtle"
      overflowWrap="anywhere"
    >
      <Flex align="center" gap="2">
        <Flex
          align="center"
          justify="center"
          rounded="md"
          boxSize="7"
          bg="bg.emphasized"
          borderWidth="1px"
          borderColor="border.subtle"
          flexShrink={0}
        >
          <Icon as={ImageIcon} boxSize="4" color="fg.muted" />
        </Flex>
        <Text as="h3" fontSize="md" fontWeight="700">
          {t('models.starter.firstImage')}
        </Text>
      </Flex>
      {setup ? (
        <LocalOffer
          onMissing={onMissing}
          response={response}
          setup={setup}
          onBrowse={onBrowse}
          onOpenQueue={onOpenQueue}
        />
      ) : (
        <HostedOffer response={response} onBrowse={onBrowse} onAddKey={onAddKey} />
      )}
    </Stack>
  );
};
