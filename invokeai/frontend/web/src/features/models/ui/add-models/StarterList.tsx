import type { ModelConfig, StarterModel, WeightStorage } from '@features/models/core/types';
/* eslint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { StartersSnapshot } from '@features/models/data/startersStore';
import type { ListContextMenuAnchor } from '@platform/ui/list/ListItem';
import type { Dispatch, SetStateAction } from 'react';

import { Badge, Box, Flex, Icon, Spinner, Stack, Text } from '@chakra-ui/react';
import { getModelBaseColorPalette, getModelBaseLabel } from '@features/models/core/baseIdentity';
import { getModelTypeLabel } from '@features/models/core/taxonomy';
import {
  type Fp8StorageSupportSnapshot,
  useFp8StorageSupportSelector,
} from '@features/models/data/fp8StorageSupportStore';
import { useModelsSelector } from '@features/models/data/modelsStore';
import {
  InstallSourceContextMenu,
  type InstallSourceStatus,
  useInstallSourceMenu,
  useInstallSourceStage,
} from '@features/models/ui/shared/InstallSourceMenu';
import { InstallSourceRow } from '@features/models/ui/shared/InstallSourceRow';
import { findInstalledStarterModelKey, useInstalledSourceKeys } from '@features/models/ui/shared/useInstalledSources';
import { Button } from '@platform/ui/Button';
import { ListItem } from '@platform/ui/list/ListItem';
import { ListStack } from '@platform/ui/list/ListStack';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { KeyRoundIcon } from 'lucide-react';
import { memo } from 'react';
import { useTranslation } from 'react-i18next';

import { WeightStorageSelect } from './InstallOptions';
import { StarterSourceLinks } from './StarterSourceLinks';
import { getStarterWeightStorageOptions, getStarterWeightStorageSelection } from './starterWeightStorage';

const getExternalProviderId = (source: string): string | null => {
  if (!source.startsWith('external://')) {
    return null;
  }

  return source.slice('external://'.length).split('/', 1)[0] || null;
};

const selectModels = (snapshot: { models: readonly ModelConfig[] }): readonly ModelConfig[] => snapshot.models;

// Keep room for the variant name and badges before the controls share the row.
const STARTER_ROW_LAYOUT = {
  '& [data-list-row]': {
    justifyContent: 'flex-end',
    rowGap: '1',
    '& > [data-list-primary]': { flexBasis: '18rem' },
    // ListItem renders the action slot immediately after the primary slot.
    '& > [data-list-primary] + div': { flexWrap: 'wrap', justifyContent: 'flex-end', maxW: 'full', rowGap: '1' },
  },
} as const;

export const StarterList = ({
  configuredExternalProviders,
  canPull,
  loadError,
  models,
  onConfigureExternalProvider,
  onInstall,
  pendingSources,
  response,
  selectedBundleSources,
  storageBySource,
  setStorageBySource,
  status,
}: {
  configuredExternalProviders: ReadonlySet<string>;
  canPull: boolean;
  loadError: string | null;
  models: StarterModel[];
  onConfigureExternalProvider: (providerId: string) => void;
  onInstall: (model: StarterModel, weightStorage?: WeightStorage) => void;
  pendingSources: ReadonlySet<string>;
  response: StartersSnapshot['response'];
  selectedBundleSources: ReadonlySet<string> | undefined;
  storageBySource: Record<string, WeightStorage | undefined>;
  setStorageBySource: Dispatch<SetStateAction<Record<string, WeightStorage | undefined>>>;
  status: StartersSnapshot['status'];
}) => {
  const { t } = useTranslation();
  const installedSourceKeys = useInstalledSourceKeys();
  const installedModels = useModelsSelector(selectModels);
  const statusOf = (model: StarterModel): InstallSourceStatus => ({
    installedModelKey: findInstalledStarterModelKey(model, installedSourceKeys, installedModels),
    isInstalled: model.is_installed,
    isPending: pendingSources.has(model.source),
  });
  const menu = useInstallSourceMenu();
  const storageSupport = useFp8StorageSupportSelector((snapshot) => snapshot);
  // External-provider rows have no menu, so only an installable source can be the target.
  const menuModel = menu.shown ? models.find((model) => model.source === menu.shown?.source) : undefined;

  if (status === 'error' && loadError) {
    return (
      <Stack align="center" gap="1" py="8">
        <Text color="fg.error" fontSize="md" fontWeight="600">
          {t('models.couldNotLoadStarterModels')}
        </Text>
        <Text color="fg.subtle" fontSize="xs">
          {loadError}
        </Text>
      </Stack>
    );
  }

  if (!response) {
    return (
      <Flex align="center" justify="center" py="10">
        <Spinner color="fg.subtle" size="lg" />
      </Flex>
    );
  }

  if (models.length === 0) {
    return (
      <Text color="fg.muted" fontSize="xs" py="6" textAlign="center">
        {canPull ? t('models.noStarterModelsPull') : t('models.noStarterModelsSearch')}
      </Text>
    );
  }

  return (
    <Box css={STARTER_ROW_LAYOUT}>
      <ListStack dividers label={t('models.starterModelsList')}>
        {models.map((model) => {
          const externalProviderId = getExternalProviderId(model.source);
          const dependencyCount = (model.dependencies ?? []).filter(
            (dependency) => !dependency.is_installed && !selectedBundleSources?.has(dependency.source)
          ).length;
          const description = `${model.description}${
            dependencyCount > 0 ? t('models.installsDependencies', { count: dependencyCount }) : ''
          }`;

          if (!externalProviderId) {
            return (
              <StarterSourceRow
                key={`${model.source}-${model.name}`}
                {...statusOf(model)}
                description={description}
                isMenuOpen={menuModel === model}
                model={model}
                source={model.source}
                storageSupport={storageSupport}
                storageBySource={storageBySource}
                storageOptions={getStarterWeightStorageOptions(storageSupport, model)}
                setStorageBySource={setStorageBySource}
                onInstall={onInstall}
                onOpenMenu={menu.open}
              />
            );
          }

          return (
            <ListItem
              key={`${model.source}-${model.name}`}
              actions={
                <>
                  <StarterSourceLinks name={model.name} urls={model.source_urls} />
                  {!configuredExternalProviders.has(externalProviderId) ? (
                    <Button size="sm" variant="outline" onClick={() => onConfigureExternalProvider(externalProviderId)}>
                      <Icon as={KeyRoundIcon} boxSize="3" />
                      {t('common.configure')}
                    </Button>
                  ) : model.is_installed ? (
                    <Badge colorPalette="green" fontSize="xs" size="lg" variant="surface">
                      {t('models.installed')}
                    </Badge>
                  ) : (
                    // A configured provider's models install themselves, so a row still open was deleted on
                    // purpose (or is queued): installing it again is the way back.
                    <Button
                      loading={pendingSources.has(model.source)}
                      size="sm"
                      variant="outline"
                      onClick={() => onInstall(model)}
                    >
                      {t('models.install')}
                    </Button>
                  )}
                </>
              }
              badges={<StarterBadges model={model} />}
              description={<StarterDescription text={description} />}
              title={model.name}
            />
          );
        })}
      </ListStack>
      <InstallSourceContextMenu
        status={menuModel ? statusOf(menuModel) : null}
        isOpen={menu.target !== null}
        target={menu.shown}
        onClose={menu.close}
        onExitComplete={menu.release}
        onInstall={() => {
          if (menuModel) {
            onInstall(
              menuModel,
              getStarterWeightStorageSelection(storageSupport, menuModel, storageBySource[menuModel.source])
            );
          }
        }}
      />
    </Box>
  );
};

const StarterBadges = ({ model }: { model: StarterModel }) => (
  <>
    <Badge colorPalette={getModelBaseColorPalette(model.base)} fontSize="xs" size="lg" variant="surface">
      {getModelBaseLabel(model.base)}
    </Badge>
    <Badge colorPalette="gray" fontSize="xs" size="lg" variant="surface">
      {getModelTypeLabel(model.type)}
    </Badge>
  </>
);

/** Starter descriptions carry the dependency note; allow a second line rather than cutting it off. */
const StarterDescription = ({ text }: { text: string }) => (
  <Text as="span" lineClamp={2}>
    {text}
  </Text>
);

/** Memoized so opening the list's menu re-renders only the targeted row; the list passes stable callbacks. */
const StarterSourceRow = memo(function StarterSourceRow({
  description,
  model,
  onInstall,
  storageSupport,
  storageBySource,
  storageOptions,
  setStorageBySource,
  ...row
}: InstallSourceStatus & {
  description: string;
  isMenuOpen: boolean;
  model: StarterModel;
  storageSupport: Fp8StorageSupportSnapshot;
  onInstall: (model: StarterModel, weightStorage?: WeightStorage) => void;
  onOpenMenu: (source: string, anchor: ListContextMenuAnchor) => void;
  source: string;
  storageBySource: Record<string, WeightStorage | undefined>;
  storageOptions: readonly string[] | null;
  setStorageBySource: Dispatch<SetStateAction<Record<string, WeightStorage | undefined>>>;
}) {
  const { t } = useTranslation();
  const installStage = useInstallSourceStage(model.source, row);
  const weightStorage = storageBySource[model.source];
  const weightStorageIds = useTooltipTriggerIds();

  return (
    <InstallSourceRow
      {...row}
      actions={
        <>
          {storageOptions && installStage.kind === 'available' ? (
            <Tooltip content={t('models.installWeightStorageTooltip')} ids={weightStorageIds}>
              <WeightStorageSelect
                ids={weightStorageIds}
                label={t('models.installWeightStorageFor', { name: model.name })}
                options={storageOptions}
                value={weightStorage}
                onChange={(selection) => setStorageBySource((current) => ({ ...current, [model.source]: selection }))}
              />
            </Tooltip>
          ) : null}
          <StarterSourceLinks name={model.name} urls={model.source_urls} />
        </>
      }
      badges={<StarterBadges model={model} />}
      description={<StarterDescription text={description} />}
      name={model.name}
      title={model.name}
      onInstall={() => onInstall(model, getStarterWeightStorageSelection(storageSupport, model, weightStorage))}
    />
  );
});
