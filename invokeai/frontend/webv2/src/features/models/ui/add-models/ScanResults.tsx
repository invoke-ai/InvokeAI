/* eslint-disable react-perf/jsx-no-jsx-as-prop, react-perf/jsx-no-new-array-as-prop, react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop */
import type { FoundModel } from '@features/models/core/types';

import { HStack, Icon, Stack, Text } from '@chakra-ui/react';
import { useModelsSelector } from '@features/models/data/modelsStore';
import {
  InstallSourceContextMenu,
  type InstallSourceStatus,
  useInstallSourceMenu,
} from '@features/models/ui/shared/InstallSourceMenu';
import { InstallPathRow } from '@features/models/ui/shared/InstallSourceRow';
import { ResultsListHeader } from '@features/models/ui/shared/ResultsListHeader';
import { findInstalledLocalPathKey, useInstalledSourceKeys } from '@features/models/ui/shared/useInstalledSources';
import { sourceLocation, useSourceNameFilter } from '@features/models/ui/shared/useSourceNameFilter';
import { IconButton } from '@platform/ui';
import { ListStack } from '@platform/ui/list/ListStack';
import { XIcon } from 'lucide-react';
import { useTranslation } from 'react-i18next';

import { InstallOptions } from './InstallOptions';

const pathOf = (result: FoundModel): string => result.path;

export const ScanResults = ({
  fp8Storage,
  inplace,
  inplaceLocked,
  onClear,
  onInstall,
  onInstallAll,
  onSetFp8Storage,
  onSetInplace,
  pendingSources,
  scan,
}: {
  fp8Storage: boolean;
  inplace: boolean;
  /** Every result is in the models folder, so each installs in place. */
  inplaceLocked?: boolean;
  onClear: () => void;
  onInstall: (path: string) => void;
  /** Bulk path: the parent queues silently and emits one summary toast. */
  onInstallAll: (paths: string[]) => void;
  onSetFp8Storage: (fp8Storage: boolean) => void;
  onSetInplace: (inplace: boolean) => void;
  pendingSources: ReadonlySet<string>;
  scan: { path: string; results: FoundModel[] };
}) => {
  const { t } = useTranslation();
  const { filter, filteredItems: filteredResults, setFilter } = useSourceNameFilter(scan.results, pathOf);
  // Live library state: `is_installed` is a scan-time snapshot, so a model installed from this list would otherwise
  // keep offering Install forever.
  const installedSourceKeys = useInstalledSourceKeys();
  // A row reached through a link matches no recorded path; the scan names its model, kept while the library has it.
  // Selecting only those keys keeps edits elsewhere in the library from re-rendering the list.
  const liveScannedKeys = useModelsSelector(
    (snapshot) =>
      new Set(
        scan.results.flatMap(({ installed_model_key: key }) => (key && snapshot.modelsByKey.has(key) ? [key] : []))
      )
  );
  const installedKeyOf = (result: FoundModel): string | null => {
    const scanned = result.installed_model_key;
    return (
      findInstalledLocalPathKey(result.path, installedSourceKeys) ??
      (scanned && liveScannedKeys.has(scanned) ? scanned : null)
    );
  };
  const isRowInstalled = (result: FoundModel) => result.is_installed || installedKeyOf(result) !== null;
  const statusOf = (result: FoundModel): InstallSourceStatus => ({
    installedModelKey: installedKeyOf(result),
    isInstalled: isRowInstalled(result),
    isPending: pendingSources.has(result.path),
  });
  const menu = useInstallSourceMenu();
  const menuResult = menu.shown ? filteredResults.find((result) => result.path === menu.shown?.source) : undefined;

  const notInstalledCount = scan.results.filter((result) => !isRowInstalled(result)).length;
  const installable = filteredResults.filter((result) => !isRowInstalled(result));

  const installAll = () => {
    onInstallAll(installable.map((result) => result.path));
  };

  if (scan.results.length === 0) {
    return (
      <HStack justify="space-between">
        <Text color="fg.subtle" fontSize="xs">
          {t('models.noModelFilesFound', { path: scan.path })}
        </Text>
        <IconButton aria-label={t('models.dismissScanResults')} size="sm" variant="ghost" onClick={onClear}>
          <Icon as={XIcon} boxSize="3" />
        </IconButton>
      </HStack>
    );
  }

  return (
    <Stack gap="1.5">
      <ResultsListHeader
        extra={
          <InstallOptions
            fp8Storage={fp8Storage}
            inplace={inplace}
            inplaceLocked={inplaceLocked}
            onSetFp8Storage={onSetFp8Storage}
            onSetInplace={onSetInplace}
          />
        }
        installAllDisabled={installable.length === 0}
        installAllLabel={t('models.installAllCount', { count: installable.length })}
        searchValue={filter}
        summary={t('models.scanSummary', {
          count: scan.results.length,
          notInstalled: notInstalledCount,
          path: scan.path,
        })}
        onClear={onClear}
        onInstallAll={installAll}
        onSearchChange={setFilter}
      />
      <ListStack dividers label={scan.path}>
        {filteredResults.map((result) => (
          <InstallPathRow
            key={result.path}
            {...statusOf(result)}
            isMenuOpen={menuResult?.path === result.path}
            location={sourceLocation(result.path, scan.path)}
            source={result.path}
            onInstall={onInstall}
            onOpenMenu={menu.open}
          />
        ))}
      </ListStack>
      <InstallSourceContextMenu
        status={menuResult ? statusOf(menuResult) : null}
        isOpen={menu.target !== null}
        target={menu.shown}
        onClose={menu.close}
        onExitComplete={menu.release}
        onInstall={() => {
          if (menuResult) {
            onInstall(menuResult.path);
          }
        }}
      />
    </Stack>
  );
};
