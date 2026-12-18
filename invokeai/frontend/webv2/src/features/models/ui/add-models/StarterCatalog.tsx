import type { StarterFilters, StarterScope } from '@features/models/core/starters';
import type { StarterModel, StarterModelResponse, StarterRow } from '@features/models/core/types';

import { Box, Flex, Icon, Spinner, Stack, Text } from '@chakra-ui/react';
import { getModelBaseLabel } from '@features/models/core/baseIdentity';
import { DEFAULT_FILTERS, filterStarters, indexStarters, SCOPES } from '@features/models/core/starters';
import { getModelTypeLabel } from '@features/models/core/taxonomy';
import {
  ensureExternalProvidersLoaded,
  useExternalProvidersSelector,
} from '@features/models/data/externalProvidersStore';
import { useModelsSelector } from '@features/models/data/modelsStore';
import { hasGenerator } from '@features/models/data/startersStore';
import { useStarterPreview } from '@features/models/data/useStarterPreview';
import {
  clearAddModelsTypeSeed,
  getAddModelsTypeSeed,
  openExternalProviderKeys,
  openInstallQueue,
  openModelDetail,
  updateModelsUi,
  useModelsUiSelector,
} from '@features/models/ui/uiStore';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button } from '@platform/ui/Button';
import { Scrollable } from '@platform/ui/Scrollable';
import { Tabs } from '@platform/ui/Tabs';
import { CheckIcon, XIcon } from 'lucide-react';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { FirstImageOffer } from './FirstImageOffer';
import { usePreviewDevice } from './HardwareStrip';
import { StarterFilterMenu } from './StarterFilterMenu';
import { StarterList } from './StarterList';

const loadProviders = () =>
  void ensureExternalProvidersLoaded().catch(() => {
    /* The store exposes the error inline. */
  });

const Hosted = ({ providers }: { providers: ReturnType<typeof filterStarters>['hosted'] }) => {
  const { t } = useTranslation('catalog');
  const { configs, status } = useExternalProvidersSelector((snapshot) => snapshot);
  useMountEffect(loadProviders);
  return (
    <>
      <Text py="2" px="3" color="fg.muted" fontSize="md">
        {t('models.catalog.providerBilling')}
      </Text>
      {status === 'error' ? (
        <Flex role="alert" align="center" px="3" gap="2">
          {t('models.externalProviderKeysUnavailable')}{' '}
          <Button variant="outline" onClick={loadProviders}>
            {t('common.retry')}
          </Button>
        </Flex>
      ) : null}
      {[...providers].map(([id, { name, models }]) => (
        <Provider
          key={id}
          id={id}
          name={name}
          models={models}
          configured={configs?.find((config) => config.provider_id === id)?.api_key_configured}
        />
      ))}
    </>
  );
};

const Provider = ({
  id,
  name,
  models,
  configured,
}: {
  id: string;
  name: string;
  models: StarterModel[];
  configured?: boolean;
}) => {
  const { t } = useTranslation('catalog');
  const configure = useCallback(() => openExternalProviderKeys(id), [id]);
  const action =
    configured === undefined
      ? t('common.configure')
      : configured
        ? t('models.catalog.keyAdded')
        : t('models.catalog.addKey');
  return (
    <Flex align="center" gap="3" px="3" py="2" borderTopWidth="1px" borderColor="border.subtle" wrap="wrap">
      <Text flexBasis="10rem" fontSize="md" fontWeight="600">
        {name}
      </Text>
      <Text flex="1 1 12rem" color="fg.muted" fontSize="md" overflowWrap="anywhere">
        {models.map((model) => model.name).join(', ')}
      </Text>
      <Button
        size="md"
        variant={configured ? 'ghost' : 'outline'}
        aria-label={`${action} · ${name}`}
        onClick={configure}
      >
        {configured ? <Icon as={CheckIcon} color="fg.success" /> : null}
        {action}
      </Button>
    </Flex>
  );
};

const AlsoFound = ({
  scope,
  count,
  label,
  onSelect,
}: {
  scope: StarterScope;
  count: number;
  label: string;
  onSelect: (scope: StarterScope) => void;
}) => {
  const { t } = useTranslation('catalog');
  const activate = useCallback(() => onSelect(scope), [onSelect, scope]);
  return (
    <Button variant="ghost" size="md" colorPalette="accent" color="fg" onClick={activate}>
      {t('models.catalog.otherResults', { count, scope: label })}
    </Button>
  );
};

interface CatalogProps {
  query: string;
  onClearQuery: () => void;
}

export const StarterCatalog = ({ query, onClearQuery }: CatalogProps) => {
  const { t } = useTranslation('catalog');
  const device = usePreviewDevice();
  const { response, error, refresh } = useStarterPreview(device?.id ?? null);
  const retry = useCallback(() => void refresh(), [refresh]);
  if (error !== null || (response && !response.catalog)) {
    return (
      <Stack align="center" flex="1" justify="center" role="alert" p="3">
        <Text fontSize="md" fontWeight="600">
          {t('models.couldNotLoadStarterModels')}
        </Text>
        <Text color="fg.muted" fontSize="sm">
          {error || t('models.starter.unavailable')}
        </Text>
        <Button variant="outline" onClick={retry}>
          {t('common.retry')}
        </Button>
      </Stack>
    );
  }
  if (!response?.catalog) {
    return (
      <Flex flex="1" align="center" justify="center" role="status">
        <Spinner size="lg" />
      </Flex>
    );
  }
  return <LoadedCatalog response={response} rows={response.catalog.rows} query={query} onClearQuery={onClearQuery} />;
};

const LoadedCatalog = ({
  query,
  response,
  rows,
  onClearQuery,
}: CatalogProps & { response: StarterModelResponse; rows: StarterRow[] }) => {
  const { t } = useTranslation('catalog');
  const device = usePreviewDevice();
  const index = useMemo(() => indexStarters(response.starter_models), [response]);
  const { bySource } = index;
  const scope = useModelsUiSelector((snapshot) => snapshot.addModelsScope);
  const firstImageOpen = useModelsUiSelector((snapshot) => snapshot.firstImageOpen);
  const models = useModelsSelector((snapshot) => snapshot.models);
  const loaded = useModelsSelector((snapshot) => snapshot.status === 'loaded');
  const families = useMemo(
    () => [...new Set(models.filter((model) => model.type === 'main' && !model.is_missing).map((model) => model.base))],
    [models]
  );
  const missing = useMemo(() => loaded && !hasGenerator(models, response), [loaded, models, response]);
  const [filters, setFilters] = useState<StarterFilters>(() => ({ ...DEFAULT_FILTERS, type: getAddModelsTypeSeed() }));
  const seededScope =
    filters.type === 'external_image_generator'
      ? 'hosted'
      : filters.type
        ? rows.find((row) => row.builds.some((build) => bySource.get(build.source)?.type === filters.type))?.scope
        : null;
  const selected = seededScope ?? scope;
  useMountEffect(clearAddModelsTypeSeed);
  const { matches, counts, hosted } = useMemo(
    () => filterStarters(rows, index, query, filters, families),
    [rows, index, query, filters, families]
  );
  const labels = {
    models: t('models.catalog.models'),
    addons: t('models.catalog.addons'),
    hosted: t('models.catalog.hosted'),
    components: t('models.catalog.components'),
  };
  const viewport = useRef<HTMLDivElement>(null);
  const tabs = useRef<HTMLDivElement>(null);
  const reset = useCallback(() => setFilters(DEFAULT_FILTERS), []);
  const changeScope = useCallback(
    (next: StarterScope) => {
      updateModelsUi({ addModelsScope: next });
      if (filters.type) {
        setFilters({ ...filters, type: null });
      }
    },
    [filters]
  );
  const changeTab = useCallback(({ value }: { value: string }) => changeScope(value as StarterScope), [changeScope]);
  const focusScope = useCallback(() => {
    requestAnimationFrame(() => tabs.current?.querySelector<HTMLElement>('[aria-selected=true]')?.focus());
    viewport.current?.scrollTo(0, 0);
  }, []);
  const selectOther = useCallback(
    (next: StarterScope) => {
      changeScope(next);
      focusScope();
    },
    [changeScope, focusScope]
  );
  const browse = useCallback(
    (next: 'hosted' | 'models', text: string) => {
      reset();
      updateModelsUi({ addModelsScope: next, addModelsQuery: text, firstImageOpen: false });
      focusScope();
    },
    [reset, focusScope]
  );
  const related = useCallback(
    (next: 'addons' | 'components', family: string) => {
      onClearQuery();
      setFilters({ ...DEFAULT_FILTERS, family, type: next === 'components' ? 'tiny_autoencoder' : null, mine: false });
      updateModelsUi({ addModelsScope: next });
      focusScope();
    },
    [onClearQuery, focusScope]
  );
  const toggleMine = useCallback(() => setFilters({ ...filters, mine: !filters.mine }), [filters]);
  const otherScopes = SCOPES.filter((key) => key !== selected && counts[key] > 0);
  return (
    <Scrollable flex="1" minH="0" minW="0" label={t('models.addModelsResults')} viewportRef={viewport}>
      {selected === 'models' && !device && !query && !filters.type && (firstImageOpen ?? missing) ? (
        <Box px="3" pb="3">
          <FirstImageOffer
            onMissing={openModelDetail}
            onOpenQueue={openInstallQueue}
            onBrowse={browse}
            onAddKey={openExternalProviderKeys}
          />
        </Box>
      ) : null}
      <Tabs.Root value={selected} onValueChange={changeTab} size="lg">
        <Flex
          gap="1"
          px="2"
          align="center"
          borderBlockWidth="1px"
          borderColor="border.subtle"
          justify="space-between"
          wrap="wrap"
        >
          <Tabs.List ref={tabs} flexWrap="wrap" border="0">
            {SCOPES.map((key) => (
              <Tabs.Trigger key={key} value={key} px="2" fontSize="md" gap="1.5">
                {labels[key]}{' '}
                <Text as="span" fontWeight="400" color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums">
                  {counts[key]}
                </Text>
              </Tabs.Trigger>
            ))}
          </Tabs.List>
          {selected !== 'hosted' ? (
            <StarterFilterMenu rows={rows} bySource={bySource} filters={filters} onChange={setFilters} />
          ) : null}
        </Flex>
        {query && otherScopes.length ? (
          <Flex px="3" py="1" wrap="wrap" gap="2" fontSize="sm" align="center">
            <Text color="fg.muted">{t('models.catalog.alsoFound')}</Text>
            {otherScopes.map((key) => (
              <AlsoFound key={key} scope={key} count={counts[key]} label={labels[key]} onSelect={selectOther} />
            ))}
          </Flex>
        ) : null}
        {SCOPES.map((key) => (
          <Tabs.Content key={key} value={key} p="0">
            {key === selected ? (
              <Stack gap="0">
                {device ? (
                  <Text px="3" py="2" fontSize="md" color="fg">
                    {t('models.catalog.previewing', { name: device.name })} · {t('models.catalog.preview')}
                  </Text>
                ) : null}
                {key === 'hosted' ? (
                  <Hosted providers={hosted} />
                ) : (
                  <>
                    {key === 'models' ? (
                      <Text px="3" py="2" fontSize="sm" color="fg.muted">
                        {t('models.catalog.fitHelp')}
                      </Text>
                    ) : null}
                    {filters.type || filters.family || filters.task || filters.license ? (
                      <Flex px="3" py="1" align="center" gap="2" wrap="wrap">
                        {filters.type ? <Text fontSize="md">{getModelTypeLabel(filters.type)}</Text> : null}
                        <Button size="sm" variant="ghost" onClick={reset}>
                          {t('common.resetFilters')}
                          <XIcon />
                        </Button>
                      </Flex>
                    ) : null}
                    {key === 'addons' && families.length && !query && !filters.family ? (
                      <Flex px="3" py="2">
                        <Button
                          variant={filters.mine ? 'subtle' : 'ghost'}
                          colorPalette="accent"
                          color="fg"
                          aria-pressed={filters.mine}
                          size="md"
                          h="auto"
                          minH="7"
                          whiteSpace="normal"
                          onClick={toggleMine}
                        >
                          {t('models.catalog.mine', {
                            families: families.map((family) => getModelBaseLabel(family)).join(', '),
                          })}
                          {filters.mine ? <XIcon /> : null}
                        </Button>
                      </Flex>
                    ) : null}
                    <StarterList
                      matches={matches[key]}
                      bySource={bySource}
                      catalog={response.catalog!}
                      onRelated={related}
                    />
                  </>
                )}
                {!counts[key] ? (
                  <Text py="8" px="2" textAlign="center" color="fg.muted">
                    {t('models.noStarterModelsSearch')}
                  </Text>
                ) : null}
              </Stack>
            ) : null}
          </Tabs.Content>
        ))}
      </Tabs.Root>
    </Scrollable>
  );
};
