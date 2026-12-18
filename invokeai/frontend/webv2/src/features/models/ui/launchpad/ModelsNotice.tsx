import type { ModelInstallJob } from '@features/models/core/types';

import { Flex, Icon, Spinner, Stack, Text } from '@chakra-ui/react';
import {
  getInstallJobSourceString,
  ensureInstallsLoaded,
  isActiveInstallStatus,
  useInstallsSelector,
} from '@features/models/data/installsStore';
import { ensureModelsLoaded, useModelsSelector } from '@features/models/data/modelsStore';
import {
  hasGenerator,
  offerBuild,
  ensureStartersLoaded,
  refreshStarters,
  useStartersSelector,
} from '@features/models/data/startersStore';
import { useModelsUi } from '@features/models/ui/ModelsUiContext';
import {
  openExternalProviderKeys,
  openInstallQueue,
  openModelDetail,
  requestAddModelsSearch,
  updateModelsUi,
  useModelsUiSelector,
} from '@features/models/ui/uiStore';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button } from '@platform/ui/Button';
import { useNavigate } from '@tanstack/react-router';
import { ArrowRightIcon, BoxIcon, TriangleAlertIcon } from 'lucide-react';
import { Component, Suspense, use, useCallback, useMemo, lazy, type ReactNode } from 'react';
import { useTranslation } from 'react-i18next';

import { importQueueModel } from './importQueueModel';

const FirstImageOffer = lazy(() =>
  import('@features/models/ui/add-models/FirstImageOffer').then(({ FirstImageOffer }) => ({ default: FirstImageOffer }))
);

const LOADING = <Spinner color="fg.muted" />;

const PANEL_STYLE = {
  bg: 'bg.subtle',
  borderColor: 'border.subtle',
  borderWidth: '1px',
  gap: '3',
  p: '4',
  rounded: 'lg',
} as const;

// The Model Manager's install queue model counts the installs that need attention. Home loads it only once an install
// may need one: imported statically, it costs every Home visit a request.
type QueueModel = Awaited<ReturnType<typeof importQueueModel>>;
// A failed load stays cached so `use` throws it to the boundary; only the boundary's Retry starts a new one.
let queueModelLoad: Promise<QueueModel> | null = null;
const loadQueueModel = (): Promise<QueueModel> => (queueModelLoad ??= importQueueModel());
const reloadQueueModel = (): void => {
  queueModelLoad = null;
};

const useNeedsModel = () => {
  const response = useStartersSelector((snapshot) => snapshot.response);
  const models = useModelsSelector((snapshot) => snapshot.models);
  const loaded = useModelsSelector((snapshot) => snapshot.status === 'loaded');
  return useMemo(() => loaded && !hasGenerator(models, response), [loaded, models, response]);
};

export const ModelsNotice = () => {
  const { canManageModels } = useModelsUi();

  useMountEffect(() => {
    void ensureModelsLoaded();
  });

  const isMissingModels = useNeedsModel();

  if (!canManageModels) {
    return isMissingModels ? <NoModelsReadOnly /> : null;
  }

  return <ManagerModelsNotice isMissingModels={isMissingModels} />;
};

/** Beside Home's "Start something" tiles: they still open the editor, but nothing generates without a model. */
export const ModelsRequiredHint = () => {
  const { t } = useTranslation();
  const { canManageModels } = useModelsUi();
  const isMissingModels = useNeedsModel();
  // The models panel loads installs for managers; nothing here asks the admin-only endpoint.
  const isInstalling = useInstallsSelector((snapshot) =>
    snapshot.jobs.some((job) => isActiveInstallStatus(job.status))
  );

  useMountEffect(() => {
    void ensureModelsLoaded();
  });

  if (!isMissingModels) {
    return null;
  }

  const messageKey = !canManageModels
    ? 'models.launchpad.startNeedsModelAskAdmin'
    : isInstalling
      ? 'models.launchpad.startAfterInstall'
      : 'models.launchpad.startNeedsModel';

  return (
    <Flex align="center" color="fg.muted" gap="1.5">
      <Icon as={TriangleAlertIcon} boxSize="3.5" color="fg.warning" />
      <Text fontSize="md">{t(messageKey)}</Text>
    </Flex>
  );
};

const NoModelsReadOnly = () => {
  const { t } = useTranslation();

  return (
    <Stack {...PANEL_STYLE} role="status">
      <NoticeTitle />
      <Text color="fg.muted" fontSize="md">
        {t('models.launchpad.noModelsAskAdmin')}
      </Text>
    </Stack>
  );
};

const NoticeTitle = () => {
  const { t } = useTranslation();
  return (
    <Flex align="center" gap="2">
      <Icon as={BoxIcon} boxSize="4" color="fg.muted" />
      <Text as="h2" fontSize="lg" fontWeight="700">
        {t('models.launchpad.noModelsTitle')}
      </Text>
    </Flex>
  );
};

/** Starters and installs are admin-only endpoints, so only this branch loads them. */
const ManagerModelsNotice = ({ isMissingModels }: { isMissingModels: boolean }) => {
  const { t } = useTranslation();
  const showSetup = useModelsUiSelector((snapshot) => snapshot.firstImageOpen === true) || isMissingModels;
  const openQueue = useOpenInstallQueue();
  const navigate = useNavigate();
  const browse = useCallback(
    (addModelsScope: 'models' | 'hosted', query: string) => {
      requestAddModelsSearch(query);
      updateModelsUi({ addModelsScope, firstImageOpen: false });
      void navigate({ to: '/models' });
    },
    [navigate]
  );
  const showMissing = useCallback(
    (key: string) => {
      openModelDetail(key);
      void navigate({ to: '/models' });
    },
    [navigate]
  );
  const addKey = useCallback(
    (provider: string) => {
      openExternalProviderKeys(provider);
      void navigate({ to: '/models' });
    },
    [navigate]
  );
  const browseModels = useCallback(() => browse('models', ''), [browse]);
  const response = useStartersSelector((snapshot) => snapshot.response);
  const unavailable = useStartersSelector(
    (snapshot) => snapshot.status === 'error' || (snapshot.status === 'loaded' && !snapshot.response?.catalog)
  );
  const jobs = useInstallsSelector((snapshot) => snapshot.jobs);
  const dismissedJobIds = useInstallsSelector((snapshot) => snapshot.dismissedJobIds);
  const activeInstallCount = useMemo(() => {
    // The setup card already shows its own progress and queue link.
    const files = showSetup ? offerBuild(response)?.build.files : undefined;
    return jobs.filter(
      (job) =>
        isActiveInstallStatus(job.status) &&
        (!files || !files.some((file) => file.source === getInstallJobSourceString(job)))
    ).length;
  }, [response, jobs, showSetup]);
  // Only failed and paused jobs can need attention; the queue model decides which paused ones do.
  const mayNeedAttention = useMemo(
    () => jobs.some((job) => !dismissedJobIds.has(job.id) && (job.status === 'error' || job.status === 'paused')),
    [dismissedJobIds, jobs]
  );

  useMountEffect(() => {
    ensureStartersLoaded();
    ensureInstallsLoaded();
  });

  const progress = activeInstallCount > 0 ? <InstallProgress count={activeInstallCount} /> : null;
  // Without models or progress to frame it, the attention row brings its own panel, so a count of zero leaves none.
  const attention = mayNeedAttention ? (
    <AttentionSlot dismissedJobIds={dismissedJobIds} framed={!showSetup && !progress} jobs={jobs} />
  ) : null;
  const activity = progress ? (
    <Stack gap="2">
      {progress}
      {attention}
    </Stack>
  ) : (
    attention
  );

  if (!showSetup) {
    return progress ? <Stack {...PANEL_STYLE}>{activity}</Stack> : activity;
  }

  return (
    <Stack gap="2">
      {unavailable ? (
        <Flex {...PANEL_STYLE} align="center" wrap="wrap">
          <Text role="alert">{t('models.launchpad.catalogUnavailable')}</Text>
          <Button size="sm" variant="outline" onClick={refreshStarters}>
            {t('common.retry')}
          </Button>
          <Button size="sm" onClick={browseModels}>
            {t('models.launchpad.browse')}
          </Button>
        </Flex>
      ) : response?.catalog ? (
        <Suspense fallback={LOADING}>
          <FirstImageOffer onMissing={showMissing} onOpenQueue={openQueue} onBrowse={browse} onAddKey={addKey} />
        </Suspense>
      ) : (
        LOADING
      )}
      {activity}
    </Stack>
  );
};

/** Opens the Model Manager on its install queue. */
const useOpenInstallQueue = () => {
  const navigate = useNavigate();

  return useCallback(() => {
    updateModelsUi({ detailOpen: true });
    openInstallQueue();
    void navigate({ to: '/models' });
  }, [navigate]);
};

const InstallProgress = ({ count }: { count: number }) => {
  const { t } = useTranslation();
  const openQueue = useOpenInstallQueue();

  return (
    <Flex align="center" gap="2" wrap="wrap">
      <Spinner color="fg.muted" />
      <Text color="fg.muted" fontSize="md" role="status">
        {t('models.launchpad.installing', { count })}
      </Text>
      <Button size="sm" variant="outline" onClick={openQueue}>
        {t('models.launchpad.openQueue')}
        <ArrowRightIcon />
      </Button>
    </Flex>
  );
};

const MaybePanel = ({ children, framed }: { children: ReactNode; framed: boolean }) =>
  framed ? <Stack {...PANEL_STYLE}>{children}</Stack> : children;

interface AttentionProps {
  dismissedJobIds: ReadonlySet<number>;
  framed: boolean;
  jobs: readonly ModelInstallJob[];
}

/** The count waits for the queue model alone: the rest of the notice stays up while it loads or if it fails. */
const AttentionSlot = (props: AttentionProps) => (
  <AttentionBoundary framed={props.framed}>
    <Suspense fallback={null}>
      <InstallsNeedAttention {...props} />
    </Suspense>
  </AttentionBoundary>
);

class AttentionBoundary extends Component<{ children: ReactNode; framed: boolean }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  retry = () => {
    reloadQueueModel();
    this.setState({ failed: false });
  };
  render() {
    return this.state.failed ? (
      <MaybePanel framed={this.props.framed}>
        <AttentionLoadFailed onRetry={this.retry} />
      </MaybePanel>
    ) : (
      this.props.children
    );
  }
}

const AttentionLoadFailed = ({ onRetry }: { onRetry: () => void }) => {
  const { t } = useTranslation();

  return (
    <Flex align="center" gap="2" role="alert" wrap="wrap">
      <Icon as={TriangleAlertIcon} boxSize="4" color="fg.error" />
      <Text fontSize="md">{t('models.launchpad.installsCheckFailed')}</Text>
      <Button size="sm" variant="outline" onClick={onRetry}>
        {t('common.retry')}
      </Button>
    </Flex>
  );
};

const InstallsNeedAttention = ({ dismissedJobIds, framed, jobs }: AttentionProps) => {
  const { t } = useTranslation();
  const review = useOpenInstallQueue();
  const { buildInstallQueueRows, summarizeInstallQueue } = use(loadQueueModel());
  const count = useMemo(
    () => summarizeInstallQueue(buildInstallQueueRows(jobs, dismissedJobIds)).attention,
    [buildInstallQueueRows, dismissedJobIds, jobs, summarizeInstallQueue]
  );

  if (count === 0) {
    return null;
  }

  return (
    <MaybePanel framed={framed}>
      <Flex align="center" gap="2" wrap="wrap">
        <Icon as={TriangleAlertIcon} boxSize="4" color="fg.error" />
        <Text fontSize="md">{t('models.launchpad.installsNeedAttention', { count })}</Text>
        <Button size="sm" variant="outline" onClick={review}>
          {t('models.launchpad.reviewInstalls')}
          <ArrowRightIcon />
        </Button>
      </Flex>
    </MaybePanel>
  );
};
