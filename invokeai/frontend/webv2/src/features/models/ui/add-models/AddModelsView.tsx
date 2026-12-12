/* oxlint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop -- Chakra slots and menu handlers. */
import type { ModelRecordChanges } from '@features/models/core/types';

import { Flex, HStack, Icon, Input, InputGroup, Menu, Portal, Spinner, Text } from '@chakra-ui/react';
import { isInModelsDir } from '@features/models/core/schemas';
import { getHuggingFaceModels, scanFolderForModels } from '@features/models/data/api';
import { refreshModels, useModelsSelector } from '@features/models/data/modelsStore';
import { useModelsUi } from '@features/models/ui/ModelsUiContext';
import {
  openModelManagerTab,
  setAddModelsQuery,
  updateModelsUi,
  useModelsUiSelector,
} from '@features/models/ui/uiStore';
import { useNotify } from '@features/models/ui/useModelsNotify';
import { useMountEffect } from '@platform/react/useMountEffect';
import { useScopedAction } from '@platform/react/useScopedAction';
import { assertAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { getApiErrorMessage } from '@platform/transport/http';
import { Button, IconButton } from '@platform/ui/Button';
import { MenuActionItem, MenuContent } from '@platform/ui/Menu';
import { Tooltip } from '@platform/ui/Tooltip';
import {
  ArrowLeftIcon,
  ChevronDownIcon,
  FileIcon,
  FolderIcon,
  FolderSearchIcon,
  LinkIcon,
  SearchIcon,
  XIcon,
} from 'lucide-react';
import { useDeferredValue, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { AccessTokenPopover } from './AccessTokenPopover';
import { HardwareStrip, StarterPreview } from './HardwareStrip';
import { ImportResults } from './ImportResults';
import { InstallOptions } from './InstallOptions';
import { classifySource } from './sourceClassifier';
import { StarterCatalog } from './StarterCatalog';
import { useInstallActions } from './useInstallActions';

// An explicit false would override automatic identification of checkpoints with FP8 weights.
const FP8_STORAGE_INSTALL_CONFIG: ModelRecordChanges = { default_settings: { fp8_storage: true } };

type ImportHint = 'file' | 'folder' | 'lookup';

export const AddModelsView = () => {
  const request = useModelsUiSelector((snapshot) => snapshot.addModelsRequest);
  return <AddModelsPanel key={request} />;
};

const AddModelsPanel = () => {
  const { t } = useTranslation('catalog');
  const notify = useNotify();
  const { install, installMany, pendingSources } = useInstallActions();
  const query = useModelsUiSelector((snapshot) => snapshot.addModelsQuery);
  const scan = useModelsUiSelector((snapshot) => snapshot.scan);
  const hfLookup = useModelsUiSelector((snapshot) => snapshot.hfLookup);
  const modelsDir = useModelsSelector((snapshot) => snapshot.modelsDir);
  const locating = useModelsSelector((snapshot) => snapshot.status === 'idle' || snapshot.status === 'loading');
  const { installInPlace: inplace, setInstallInPlace: setInplace } = useModelsUi();
  const [accessToken, setAccessToken] = useState('');
  const [fp8Storage, setFp8Storage] = useState(false);
  const [hint, setHint] = useState<ImportHint | null>(null);
  const input = useRef<HTMLInputElement>(null);
  const request = useRef<AbortController | null>(null);
  const { isBusy: isPulling, run: runPull } = useScopedAction();
  const { isBusy: isScanning, run: runScan } = useScopedAction();
  const { isBusy: isQueueing, run: runQueue } = useScopedAction();
  const { isBusy: isRetrying, run: runRetry } = useScopedAction();

  useMountEffect(() => () => request.current?.abort());

  const trimmed = query.trim();
  const deferredQuery = useDeferredValue(trimmed);
  const kind = classifySource(trimmed);
  const results = scan ?? hfLookup;
  const importing = kind.isInstallable || results !== null || hint !== null;
  const token = kind.looksUrl || kind.looksRepo ? accessToken.trim() || undefined : undefined;
  const config = fp8Storage ? FP8_STORAGE_INSTALL_CONFIG : undefined;
  const canScan = kind.localKind === 'folder';
  const inplaceFor = (source: string) => inplace || isInModelsDir(source, modelsDir);
  const onChangeQuery = (text: string) => {
    request.current?.abort();
    // One-off credentials belong only to the source for which they were entered.
    setAccessToken('');
    setAddModelsQuery(text);
    if (text === '' || classifySource(text.trim()).isInstallable) {
      setHint(null);
    }
  };
  const clear = () => {
    onChangeQuery('');
    input.current?.focus();
  };
  const chooseImport = (choice: ImportHint) => {
    onChangeQuery('');
    setHint(choice);
    requestAnimationFrame(() => input.current?.focus());
  };
  const handleScan = (path: string) =>
    runScan(
      async (owner) => {
        const abort = new AbortController();
        request.current = abort;
        try {
          const results = await scanFolderForModels(path, AbortSignal.any([owner.signal, abort.signal]));
          assertAccountScopeCurrent(owner);
          abort.signal.throwIfAborted();
          updateModelsUi({ scan: { path, results } });
        } finally {
          request.current = null;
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

  const handlePull = () =>
    runPull(
      async (owner) => {
        const abort = new AbortController();
        request.current = abort;
        try {
          let source = trimmed;
          if (kind.looksRepo) {
            const lookup = await getHuggingFaceModels(trimmed, AbortSignal.any([owner.signal, abort.signal]));
            assertAccountScopeCurrent(owner);
            abort.signal.throwIfAborted();
            if (!lookup.is_diffusers) {
              if (!lookup.urls?.length) {
                notify.error(t('models.noModelFilesFoundTitle'), t('models.noInstallableModelFiles'));
                return;
              }
              if (lookup.urls.length > 1) {
                updateModelsUi({ hfLookup: { repo: trimmed, urls: lookup.urls, sizes: lookup.sizes } });
                return;
              }
              source = lookup.urls[0]!;
            }
          }
          if (
            await install({
              accessToken: token,
              config,
              inplace: kind.looksLocal ? inplaceFor(source) : undefined,
              source,
            })
          ) {
            assertAccountScopeCurrent(owner);
            if (!abort.signal.aborted) {
              clear();
            }
          }
        } finally {
          request.current = null;
        }
      },
      (message, error) => {
        if (!(error instanceof DOMException && error.name === 'AbortError')) {
          notify.error(t('models.installFailed'), message);
        }
      }
    );
  const installSelected = (sources: string[]) =>
    void runQueue(async (owner) => {
      const count = await installMany(
        sources.map((source) =>
          scan ? { config, inplace: inplaceFor(source), source } : { accessToken: token, config, source }
        )
      );
      assertAccountScopeCurrent(owner);
      if (count > 0) {
        notify.success(t('models.installAllQueued'), t('models.installAllQueuedDescription', { count }));
      }
    });
  const onSubmit = () => {
    if (results || !kind.isInstallable || isPulling || isScanning) {
      return;
    }
    if (canScan) {
      void handleScan(trimmed);
    } else {
      void handlePull();
    }
  };
  const importOptions = (
    <HStack columnGap="4" rowGap="2" wrap="wrap">
      {kind.looksUrl || kind.looksRepo ? (
        <AccessTokenPopover
          value={accessToken}
          onChange={setAccessToken}
          onManageKeys={() => openModelManagerTab('keys')}
        />
      ) : null}
      <InstallOptions
        fp8Storage={fp8Storage}
        inplace={scan || kind.localKind === 'file' ? inplace : undefined}
        inplaceLocked={
          scan
            ? scan.results.every((result) => isInModelsDir(result.path, modelsDir))
            : isInModelsDir(trimmed, modelsDir)
        }
        onSetFp8Storage={setFp8Storage}
        onSetInplace={setInplace}
      />
    </HStack>
  );

  return (
    <StarterPreview>
      <Flex direction="column" h="full" minH="0">
        <HardwareStrip />
        <HStack gap="2" p="3">
          <InputGroup
            flex="1"
            minW="0"
            startElement={<Icon as={SearchIcon} boxSize="3.5" color="fg.subtle" />}
            endElement={
              query ? (
                <HStack gap="1">
                  {kind.labelKey ? (
                    <Text color="fg.muted" fontSize="sm" hideBelow="md">
                      {t(kind.labelKey)}
                    </Text>
                  ) : null}
                  <Tooltip content={t('common.clearSearch')}>
                    <IconButton aria-label={t('common.clearSearch')} size="xs" variant="ghost" onClick={clear}>
                      <XIcon />
                    </IconButton>
                  </Tooltip>
                </HStack>
              ) : undefined
            }
          >
            <Input
              aria-label={t('models.searchOrAdd')}
              placeholder={hint ? t(`models.importPanel.${hint}Hint`) : t('models.searchOrAddPlaceholder')}
              ref={input}
              size="lg"
              value={query}
              onChange={(event) => onChangeQuery(event.currentTarget.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  onSubmit();
                } else if (event.key === 'Escape' && (query || hint)) {
                  event.preventDefault();
                  clear();
                }
              }}
            />
          </InputGroup>
          <Menu.Root lazyMount positioning={{ placement: 'bottom-end' }}>
            <Menu.Trigger asChild>
              <Button size="lg" variant="outline">
                {t('models.importPanel.heading')}
                <ChevronDownIcon />
              </Button>
            </Menu.Trigger>
            <Portal>
              <Menu.Positioner>
                <MenuContent minW="15rem" maxW="min(25rem, 90vw)" overflowWrap="anywhere">
                  {modelsDir ? (
                    <MenuActionItem
                      disabled={isScanning || isPulling}
                      hint={modelsDir}
                      icon={FolderSearchIcon}
                      label={t('models.scanModelsFolder')}
                      value="models-folder"
                      onSelect={() => {
                        onChangeQuery(modelsDir);
                        void handleScan(modelsDir);
                      }}
                    />
                  ) : (
                    <MenuActionItem
                      disabled={locating || isRetrying}
                      hint={locating || isRetrying ? t('common.loading') : t('models.modelsFolderUnavailable')}
                      icon={FolderSearchIcon}
                      label={locating || isRetrying ? t('models.scanModelsFolder') : t('common.retry')}
                      value="retry"
                      onSelect={() => void runRetry((owner) => refreshModels(owner))}
                    />
                  )}
                  <MenuActionItem
                    icon={FolderIcon}
                    label={t('models.importPanel.folder')}
                    value="folder"
                    onSelect={() => chooseImport('folder')}
                  />
                  <MenuActionItem
                    icon={LinkIcon}
                    label={t('models.importPanel.lookup')}
                    value="lookup"
                    onSelect={() => chooseImport('lookup')}
                  />
                  <MenuActionItem
                    icon={FileIcon}
                    label={t('models.importPanel.file')}
                    value="file"
                    onSelect={() => chooseImport('file')}
                  />
                </MenuContent>
              </Menu.Positioner>
            </Portal>
          </Menu.Root>
        </HStack>
        {importing ? (
          <Flex direction="column" flex="1" minH="0">
            <HStack borderTopWidth="1px" justify="space-between" ps="3" pe="1" pt="2" pb="1">
              <Text fontSize="md" fontWeight="600">
                {hfLookup ? t('models.importPanel.pick') : t('models.importPanel.heading')}
              </Text>
              <Button variant="ghost" size="sm" onClick={clear}>
                <ArrowLeftIcon />
                {t('models.importPanel.back')}
              </Button>
            </HStack>
            {results ? (
              <ImportResults
                key={'repo' in results ? results.repo : results.path}
                busy={isQueueing}
                options={importOptions}
                pendingSources={pendingSources}
                results={results}
                onInstall={installSelected}
              />
            ) : (
              <HStack align="center" gap="3" justify="space-between" p="3" wrap="wrap">
                {isScanning ? (
                  <Button size="lg" variant="outline" onClick={() => request.current?.abort()}>
                    <Spinner />
                    {t('models.stopScan')}
                  </Button>
                ) : kind.isInstallable ? (
                  <>
                    {canScan ? (
                      <Text fontSize="md" color="fg.muted">
                        {t('models.scanFolderTooltip')}
                      </Text>
                    ) : (
                      importOptions
                    )}
                    <Button colorPalette="accent" loading={isPulling} ms="auto" size="lg" onClick={onSubmit}>
                      {canScan ? t('models.scan') : t('models.pull')}
                    </Button>
                  </>
                ) : hint ? (
                  <Text color="fg.muted" fontSize="md">
                    {t(`models.importPanel.${hint}Hint`)}
                  </Text>
                ) : null}
              </HStack>
            )}
          </Flex>
        ) : (
          <StarterCatalog query={deferredQuery} onClearQuery={clear} />
        )}
      </Flex>
    </StarterPreview>
  );
};
