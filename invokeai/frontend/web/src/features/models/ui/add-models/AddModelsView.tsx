/* eslint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { ModelRecordChanges, StarterModel, WeightStorage } from '@features/models/core/types';
import type { ElementType } from 'react';

import { Box, Flex, HStack, Icon, Input, InputGroup, Spinner, Stack, Text } from '@chakra-ui/react';
import { collectBases, collectTypes } from '@features/models/core/library';
import { isInModelsDir } from '@features/models/core/schemas';
import {
  DEFAULT_STARTER_MODEL_FILTERS,
  filterStarterModels,
  findBundlePreviewDecoder,
  type BundlePreviewDecoder,
  type StarterModelFilters,
} from '@features/models/core/starters';
import { getHuggingFaceModels, scanFolderForModels, type InstallModelRequest } from '@features/models/data/api';
import {
  ensureExternalProvidersLoaded,
  useExternalProvidersSelector,
} from '@features/models/data/externalProvidersStore';
import {
  ensureFp8StorageSupportLoaded,
  getInstallWeightStorageOptions,
  useFp8StorageSupportSelector,
} from '@features/models/data/fp8StorageSupportStore';
import { useModelsSelector } from '@features/models/data/modelsStore';
import { ensureStartersLoaded, useStartersSelector } from '@features/models/data/startersStore';
import { useModelsUi } from '@features/models/ui/ModelsUiContext';
import {
  clearAddModelsTypeSeed,
  getAddModelsTypeSeed,
  openExternalProviderKeys,
  openModelManagerTab,
  setAddModelsQuery,
  updateModelsUi,
  useModelsUiSelector,
} from '@features/models/ui/uiStore';
import { useNotify } from '@features/models/ui/useModelsNotify';
import { focusIfUnclaimed } from '@platform/react/focusIfUnclaimed';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useScopedAction } from '@platform/react/useScopedAction';
import {
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, Scrollable, Tooltip } from '@platform/ui';
import { HuggingFaceIcon } from '@platform/ui/VendoredIcon';
import { DownloadIcon, FileIcon, FolderIcon, FolderSearchIcon, LinkIcon, SearchIcon } from 'lucide-react';
import { useDeferredValue, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { AccessTokenPopover } from './AccessTokenPopover';
import { BundleChips } from './BundleChips';
import { HuggingFaceFiles } from './HuggingFaceFiles';
import { InstallOptions } from './InstallOptions';
import { ModelsFolderScan } from './ModelsFolderScan';
import { ScanResults } from './ScanResults';
import { SelectedBundleBar } from './SelectedBundleBar';
import { classifySource } from './sourceClassifier';
import { StarterFilterMenu } from './StarterFilterMenu';
import { StarterList } from './StarterList';
import { getStarterBundleInstallSources, getStarterModelInstallSources } from './starterModelInstallSources';
import { getStarterWeightStorageSelection } from './starterWeightStorage';
import { useInstallActions } from './useInstallActions';

/** Keyed by the classifier's label so icon and label can never disagree. */
const SOURCE_KIND_ICONS: Record<string, ElementType> = {
  'models.sourceKind.filePath': FileIcon,
  'models.sourceKind.folderPath': FolderIcon,
  'models.sourceKind.hfRepo': HuggingFaceIcon,
  'models.sourceKind.url': LinkIcon,
};

/**
 * Sent only when ticked. Identification turns FP8 storage on for checkpoints that already store FP8 weights, and an
 * explicit `false` would override that.
 */
const FP8_STORAGE_INSTALL_CONFIG: ModelRecordChanges = { default_settings: { fp8_storage: true } };

/** How long to wait for a revealed starter's row; the deferred search re-renders within a few frames. */
const REVEAL_WAIT_MS = 1500;

export const AddModelsView = () => {
  const { t } = useTranslation();
  const notify = useNotify();
  const { install, installMany, pendingSources } = useInstallActions();
  const loadError = useStartersSelector((snapshot) => snapshot.error);
  const response = useStartersSelector((snapshot) => snapshot.response);
  const status = useStartersSelector((snapshot) => snapshot.status);
  const { hfLookup, query, scan, selectedBundleName } = useModelsUiSelector(
    (snapshot) => ({
      hfLookup: snapshot.hfLookup,
      query: snapshot.addModelsQuery,
      scan: snapshot.scan,
      selectedBundleName: snapshot.selectedBundleName,
    }),
    (left, right) =>
      left.hfLookup === right.hfLookup &&
      left.query === right.query &&
      left.scan === right.scan &&
      left.selectedBundleName === right.selectedBundleName
  );

  const [accessToken, setAccessToken] = useState('');
  // The account's last choice; a source inside the models folder is forced in place without changing it.
  const { installInPlace: inplace, setInstallInPlace: setInplace } = useModelsUi();
  const modelsDir = useModelsSelector((snapshot) => snapshot.modelsDir);
  // Sources in the models folder always install in place; otherwise the install would move their files into a new
  // managed folder within it.
  const inplaceFor = (source: string) => inplace || isInModelsDir(source, modelsDir);
  const [fp8Storage, setFp8Storage] = useState(false);
  const [weightStorage, setWeightStorage] = useState<WeightStorage | undefined>();
  const [storageBySource, setStorageBySource] = useState<Record<string, WeightStorage | undefined>>({});
  const storageSupport = useFp8StorageSupportSelector((snapshot) => snapshot);
  const weightStorageOptions = getInstallWeightStorageOptions(storageSupport);
  const { isBusy: isPulling, run: runPull } = useScopedAction();
  const { isBusy: isScanning, run: runScan } = useScopedAction();
  const scanAbortRef = useRef<AbortController | null>(null);
  // Which control started the scan in flight; that control shows Stop whatever the field holds meanwhile.
  const [scanOrigin, setScanOrigin] = useState<'field' | 'models-folder' | null>(null);
  const [installingBundle, setInstallingBundle] = useState<string | null>(null);
  const providerConfigs = useExternalProvidersSelector((snapshot) => snapshot.configs);
  const configuredExternalProviders = useMemo<ReadonlySet<string>>(
    () =>
      new Set(
        (providerConfigs ?? []).filter((config) => config.api_key_configured).map((config) => config.provider_id)
      ),
    [providerConfigs]
  );
  const [starterFilters, setStarterFilters] = useState<StarterModelFilters>(() => {
    const typeSeed = getAddModelsTypeSeed();

    return typeSeed === null
      ? DEFAULT_STARTER_MODEL_FILTERS
      : { ...DEFAULT_STARTER_MODEL_FILTERS, typeFilter: typeSeed };
  });

  useMountEffect(() => {
    void ensureFp8StorageSupportLoaded();
    // One-shot: a type seed only ever fills the view it was opened with.
    clearAddModelsTypeSeed();
    ensureStartersLoaded();

    const owner = captureAccountScope();
    let isMounted = true;

    ensureExternalProvidersLoaded().catch((error: unknown) => {
      if (isMounted && isAccountScopeCurrent(owner)) {
        notify.error(t('models.externalProviderKeysUnavailable'), getApiErrorMessage(error, t('common.unknownError')));
      }
    });

    return () => {
      isMounted = false;
    };
  });

  const trimmed = query.trim();
  const deferredTrimmed = useDeferredValue(trimmed);
  const hasResults = hfLookup !== null || scan !== null;
  const kind = useMemo(() => classifySource(trimmed), [trimmed]);
  const searchIcon = (kind.labelKey ? SOURCE_KIND_ICONS[kind.labelKey] : undefined) ?? SearchIcon;
  const token = accessToken.trim() === '' ? undefined : accessToken.trim();
  const installConfig: ModelRecordChanges | undefined = weightStorage
    ? { default_settings: { weight_storage: weightStorage } }
    : fp8Storage
      ? FP8_STORAGE_INSTALL_CONFIG
      : undefined;
  const setLegacyFp8Storage = (enabled: boolean) => {
    setFp8Storage(enabled);
    if (enabled) {
      setWeightStorage(undefined);
    }
  };
  const setModernWeightStorage = (selection: WeightStorage | undefined) => {
    setWeightStorage(selection);
    if (selection !== undefined) {
      setFp8Storage(false);
    }
  };
  // Folders scan; files, URLs, and repos install. Access tokens apply only to URLs.
  const canScan = kind.localKind === 'folder';
  const canPull = kind.isInstallable && !canScan;

  const bundles = useMemo(() => (response ? Object.values(response.starter_bundles) : []), [response]);
  const selectedBundle = useMemo(
    () => bundles.find((bundle) => bundle.name === selectedBundleName) ?? null,
    [bundles, selectedBundleName]
  );
  const sourceModels = useMemo(
    () => selectedBundle?.models ?? response?.starter_models ?? [],
    [response, selectedBundle]
  );
  const bundleDecoder = useMemo(
    () => (selectedBundle ? findBundlePreviewDecoder(selectedBundle, response?.starter_models ?? []) : null),
    [response, selectedBundle]
  );
  const selectedBundleSources = useMemo(
    () => (selectedBundle ? new Set(selectedBundle.models.map((model) => model.source)) : undefined),
    [selectedBundle]
  );
  const availableStarterBases = useMemo(() => collectBases(sourceModels), [sourceModels]);
  const availableStarterTypes = useMemo(() => collectTypes(sourceModels), [sourceModels]);

  const filteredModels = useMemo(
    () => filterStarterModels(sourceModels, starterFilters, deferredTrimmed),
    [deferredTrimmed, sourceModels, starterFilters]
  );

  const starterListRef = useRef<HTMLDivElement | null>(null);
  const starterFilterMenuRef = useRef<HTMLDivElement | null>(null);
  // The base and type a decoder reveal set. No bundle holds a decoder, so selecting a bundle by any path (a chip, the
  // Launchpad) drops each one still holding the reveal's value; a base or type the user picked since stays.
  const [revealedFilters, setRevealedFilters] = useState<Pick<StarterModelFilters, 'baseFilter' | 'typeFilter'> | null>(
    null
  );
  const [previousBundleName, setPreviousBundleName] = useState(selectedBundleName);
  if (selectedBundleName !== previousBundleName) {
    setPreviousBundleName(selectedBundleName);
    if (selectedBundleName !== null && revealedFilters) {
      setRevealedFilters(null);
      setStarterFilters({
        ...starterFilters,
        baseFilter: starterFilters.baseFilter === revealedFilters.baseFilter ? null : starterFilters.baseFilter,
        typeFilter: starterFilters.typeFilter === revealedFilters.typeFilter ? null : starterFilters.typeFilter,
      });
    }
  }

  /** Reveal, not install: the starters filtered to the decoder's type and the family show it with its install button. */
  const showBundleDecoder = async ({ decoder, family }: BundlePreviewDecoder) => {
    // Search text and other filters reset so they cannot hide it.
    updateModelsUi({ addModelsQuery: '', selectedBundleName: null });
    setRevealedFilters({ baseFilter: family, typeFilter: decoder.type });
    setStarterFilters({ ...DEFAULT_STARTER_MODEL_FILTERS, baseFilter: family, typeFilter: decoder.type });
    // The hint left with the bundle bar, dropping focus. The row appears once the deferred search catches up: wait a
    // bounded time, then hand focus to its install button, else to the filter menu that now shows it.
    const findRow = () =>
      starterListRef.current?.querySelector<HTMLElement>(`[data-list-row="${CSS.escape(decoder.source)}"]`) ?? null;
    const deadline = performance.now() + REVEAL_WAIT_MS;
    while (!findRow() && performance.now() < deadline) {
      await new Promise<void>((resolve) => {
        requestAnimationFrame(() => resolve());
      });
    }
    focusIfUnclaimed(findRow());
    focusIfUnclaimed(starterFilterMenuRef.current);
  };

  const installStarter = async (model: StarterModel, selectedStorage?: WeightStorage) => {
    const owner = captureAccountScope();
    const storage = getStarterWeightStorageSelection(storageSupport, model, selectedStorage);
    const sources = getStarterModelInstallSources(model, { dependencySourcesToSkip: selectedBundleSources }).map(
      (entry) =>
        storage !== undefined && entry.source === model.source
          ? { ...entry, config: { ...entry.config, default_settings: { weight_storage: storage } } }
          : entry
    );
    const queued = await installMany(sources);

    if (queued > 0 && isAccountScopeCurrent(owner)) {
      notify.success(
        t('models.modelInstallQueued'),
        queued > 1 ? t('models.modelAndDependenciesQueued', { count: queued - 1, name: model.name }) : model.name
      );
    }
  };

  const installBundle = async () => {
    if (!selectedBundle) {
      return;
    }

    const owner = captureAccountScope();
    const bundle = selectedBundle;

    setInstallingBundle(bundle.name);

    try {
      const modelBySource = new Map(bundle.models.map((model) => [model.source, model]));
      const sources = getStarterBundleInstallSources(bundle).map((entry) => {
        const model = modelBySource.get(entry.source);
        const selection = model
          ? getStarterWeightStorageSelection(storageSupport, model, storageBySource[entry.source])
          : undefined;

        if (model?.type !== 'main' || selection === undefined) {
          return entry;
        }

        return {
          ...entry,
          config: {
            ...entry.config,
            default_settings: { ...entry.config.default_settings, weight_storage: selection },
          },
        };
      });
      const queued = await installMany(sources);

      if (queued > 0 && isAccountScopeCurrent(owner)) {
        notify.success(
          t('models.bundleInstallQueued'),
          t('models.bundleInstallQueuedDescription', { count: queued, name: bundle.name })
        );
      }
    } finally {
      if (isAccountScopeCurrent(owner)) {
        setInstallingBundle(null);
      }
    }
  };

  // Bulk installs queue silently and emit one summary notice rather than per-file toasts.
  const installAllSources = async (requests: InstallModelRequest[]) => {
    const owner = captureAccountScope();
    const queued = await installMany(
      weightStorageOptions && weightStorage
        ? requests.map((request) => ({ ...request, weightStorageIfSupported: true }))
        : requests
    );

    if (queued > 0 && isAccountScopeCurrent(owner)) {
      notify.success(t('models.installAllQueued'), t('models.installAllQueuedDescription', { count: queued }));
    }
  };

  const handlePull = async () => {
    if (!kind.isInstallable) {
      return;
    }

    await runPull(
      async (owner) => {
        if (kind.looksRepo) {
          const lookup = await getHuggingFaceModels(trimmed, owner.signal);

          assertAccountScopeCurrent(owner);
          if (lookup.is_diffusers) {
            updateModelsUi({ hfLookup: null });

            if (
              (await install({ accessToken: token, config: installConfig, source: trimmed })) &&
              isAccountScopeCurrent(owner)
            ) {
              setAddModelsQuery('');
            }

            return;
          }

          if (!lookup.urls || lookup.urls.length === 0) {
            notify.error(t('models.noModelFilesFoundTitle'), t('models.noInstallableModelFiles'));

            return;
          }

          // Install single-file repositories directly because no selection is needed.
          const [onlyUrl] = lookup.urls;

          if (lookup.urls.length === 1 && onlyUrl) {
            updateModelsUi({ hfLookup: null });

            if (
              (await install({ accessToken: token, config: installConfig, source: onlyUrl })) &&
              isAccountScopeCurrent(owner)
            ) {
              setAddModelsQuery('');
            }

            return;
          }

          updateModelsUi({ hfLookup: { repo: trimmed, urls: lookup.urls } });

          return;
        }

        if (
          (await install({
            accessToken: token,
            config: installConfig,
            inplace: kind.looksLocal ? inplaceFor(trimmed) : undefined,
            source: trimmed,
          })) &&
          isAccountScopeCurrent(owner)
        ) {
          setAddModelsQuery('');
        }
      },
      (message) => notify.error(t('models.installFailed'), message)
    );
  };

  // Stop aborts the request; the server watches for the disconnect and abandons its directory walk, so a wrong folder
  // does not keep crawling.
  const handleScan = async (path: string, origin: 'field' | 'models-folder') => {
    // Enter in the field reaches here while the button reads Stop; a second scan must not replace the controller the
    // running one is wired to.
    if (scanAbortRef.current) {
      return;
    }

    await runScan(
      async (owner) => {
        const abort = new AbortController();

        scanAbortRef.current = abort;
        setScanOrigin(origin);
        try {
          const results = await scanFolderForModels(path, AbortSignal.any([owner.signal, abort.signal]));

          assertAccountScopeCurrent(owner);
          updateModelsUi({ scan: { path, results } });
        } finally {
          scanAbortRef.current = null;
          setScanOrigin(null);
        }
      },
      (_message, error) => {
        if (!(error instanceof DOMException && error.name === 'AbortError')) {
          notify.error(
            t('models.scanFailed'),
            t('models.scanFailedDescription', { reason: getApiErrorMessage(error, t('common.unknownError')) })
          );
        }
      }
    );
  };
  const handleStopScan = () => scanAbortRef.current?.abort();

  return (
    <Flex direction="column" h="full" minH="0">
      <Stack gap="2" pb="2" pt="3">
        <HStack align="center" gap="2" px="3">
          <InputGroup flex="1" startElement={<Icon as={searchIcon} boxSize="3.5" color="fg.subtle" />}>
            <Input
              aria-label={t('models.searchOrAdd')}
              placeholder={t('models.searchOrAddPlaceholder')}
              size="lg"
              value={query}
              onChange={(event) => setAddModelsQuery(event.currentTarget.value)}
              onKeyDown={(event) => {
                if (event.key !== 'Enter') {
                  return;
                }

                if (canScan) {
                  event.preventDefault();
                  void handleScan(trimmed, 'field');
                } else if (canPull) {
                  event.preventDefault();
                  void handlePull();
                }
              }}
            />
          </InputGroup>

          {kind.looksUrl ? (
            <AccessTokenPopover
              value={accessToken}
              onChange={setAccessToken}
              onManageKeys={() => openModelManagerTab('keys')}
            />
          ) : null}

          {scanOrigin === 'field' ? (
            <Button size="lg" variant="outline" onClick={handleStopScan}>
              <Spinner />
              {t('models.stopScan')}
            </Button>
          ) : canScan ? (
            <Tooltip content={t('models.scanFolderTooltip')}>
              <Button disabled={isScanning} size="lg" variant="solid" onClick={() => void handleScan(trimmed, 'field')}>
                <Icon as={FolderSearchIcon} boxSize="3.5" />
                {t('models.scan')}
              </Button>
            </Tooltip>
          ) : null}

          {canPull ? (
            <Button loading={isPulling} size="lg" variant="solid" onClick={() => void handlePull()}>
              <Icon as={DownloadIcon} boxSize="3.5" />
              {t('models.pull')}
            </Button>
          ) : null}
        </HStack>

        {kind.isInstallable && !hasResults ? (
          <HStack color="fg.subtle" fontSize="xs" gap="2" px="3" wrap="wrap">
            {canScan ? (
              <Text>
                {t('models.press')}{' '}
                <Text as="span" color="fg.muted" fontWeight="600">
                  {t('models.scan')}
                </Text>{' '}
                {t('models.toFindModelsInFolder')}
              </Text>
            ) : (
              <Text>
                {t('models.press')}{' '}
                <Text as="span" color="fg.muted" fontWeight="600">
                  {t('models.pull')}
                </Text>{' '}
                {t('models.toInstallFrom', { source: t(kind.labelKey) })}
              </Text>
            )}
            {canPull ? (
              <InstallOptions
                fp8Storage={fp8Storage}
                weightStorage={weightStorage}
                weightStorageOptions={weightStorageOptions}
                onSetWeightStorage={setModernWeightStorage}
                inplace={kind.localKind === 'file' ? inplace : undefined}
                inplaceLocked={kind.localKind === 'file' && isInModelsDir(trimmed, modelsDir)}
                onSetFp8Storage={setLegacyFp8Storage}
                onSetInplace={setInplace}
              />
            ) : null}
          </HStack>
        ) : null}

        {/* Stays while its own scan runs, so Stop cannot vanish under another result arriving. */}
        {!hasResults || scanOrigin === 'models-folder' ? (
          <ModelsFolderScan
            isRunning={scanOrigin === 'models-folder'}
            isScanning={isScanning}
            onScan={(path) => void handleScan(path, 'models-folder')}
            onStop={handleStopScan}
          />
        ) : null}

        {!hasResults ? (
          <>
            <BundleChips
              bundles={bundles}
              selectedName={selectedBundleName}
              starterCount={response?.starter_models.length ?? 0}
              trailing={
                response ? (
                  <Box ref={starterFilterMenuRef} display="contents">
                    <StarterFilterMenu
                      availableBases={availableStarterBases}
                      availableTypes={availableStarterTypes}
                      filters={starterFilters}
                      onChange={setStarterFilters}
                    />
                  </Box>
                ) : undefined
              }
              onSelect={(name) => updateModelsUi({ selectedBundleName: name })}
            />

            {selectedBundle ? (
              <SelectedBundleBar
                bundle={selectedBundle}
                decoder={bundleDecoder}
                isInstalling={installingBundle === selectedBundle.name}
                onInstall={() => void installBundle()}
                onShowDecoder={() => {
                  if (bundleDecoder) {
                    void showBundleDecoder(bundleDecoder);
                  }
                }}
              />
            ) : null}
          </>
        ) : null}
      </Stack>

      <Box flex="1" minH="0">
        <Scrollable h="full" label={t('models.addModelsResults')} minH="0" px="3" pb="3">
          <Stack ref={starterListRef} gap="3">
            {hfLookup ? (
              <HuggingFaceFiles
                fp8Storage={fp8Storage}
                weightStorage={weightStorage}
                weightStorageOptions={weightStorageOptions}
                onSetWeightStorage={setModernWeightStorage}
                lookup={hfLookup}
                pendingSources={pendingSources}
                onClear={() => updateModelsUi({ hfLookup: null })}
                onInstall={(url) => void install({ accessToken: token, config: installConfig, source: url })}
                onInstallAll={(urls) =>
                  void installAllSources(
                    urls.map((url) => ({ accessToken: token, config: installConfig, source: url }))
                  )
                }
                onSetFp8Storage={setLegacyFp8Storage}
              />
            ) : null}

            {scan ? (
              <ScanResults
                fp8Storage={fp8Storage}
                weightStorage={weightStorage}
                weightStorageOptions={weightStorageOptions}
                onSetWeightStorage={setModernWeightStorage}
                inplace={inplace}
                // Results carry resolved paths, so a symlinked spelling of the folder still locks.
                inplaceLocked={
                  scan.results.length > 0 && scan.results.every((result) => isInModelsDir(result.path, modelsDir))
                }
                pendingSources={pendingSources}
                scan={scan}
                onClear={() => updateModelsUi({ scan: null })}
                onInstall={(path) => void install({ config: installConfig, inplace: inplaceFor(path), source: path })}
                onInstallAll={(paths) =>
                  void installAllSources(
                    paths.map((path) => ({ config: installConfig, inplace: inplaceFor(path), source: path }))
                  )
                }
                onSetFp8Storage={setLegacyFp8Storage}
                onSetInplace={setInplace}
              />
            ) : null}

            {!hasResults ? (
              <StarterList
                configuredExternalProviders={configuredExternalProviders}
                isInstallable={kind.isInstallable}
                loadError={loadError}
                models={filteredModels}
                pendingSources={pendingSources}
                response={response}
                selectedBundleSources={selectedBundleSources}
                storageBySource={storageBySource}
                setStorageBySource={setStorageBySource}
                status={status}
                onConfigureExternalProvider={openExternalProviderKeys}
                onInstall={(model, selectedStorage) => void installStarter(model, selectedStorage)}
              />
            ) : null}
          </Stack>
        </Scrollable>
      </Box>
    </Flex>
  );
};
