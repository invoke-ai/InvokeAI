/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-jsx-as-prop -- Virtual List slots. */
import type { FoundModel } from '@features/models/core/types';
import type { HFLookupState } from '@features/models/ui/uiStore';
import type { ListRowProps } from '@platform/ui/list/List';
import type { ReactNode } from 'react';

import { Checkbox, HStack, Icon, Input, Text } from '@chakra-ui/react';
import { useActiveInstallSources } from '@features/models/data/installsStore';
import { InstallSourceButton } from '@features/models/ui/shared/InstallSourceButton';
import { InstallSourceContextMenu, useInstallSourceMenu } from '@features/models/ui/shared/InstallSourceMenu';
import { findInstalledLocalPathKey, useInstalledSourceKeys } from '@features/models/ui/shared/useInstalledSources';
import { sourceFileName, sourceLocation, useSourceNameFilter } from '@features/models/ui/shared/useSourceNameFilter';
import { formatBytes } from '@platform/i18n/languages';
import { Button } from '@platform/ui/Button';
import { List } from '@platform/ui/list/List';
import { ListItem } from '@platform/ui/list/ListItem';
import { LIST_CHECK_INSET } from '@platform/ui/list/listLayout';
import { listRowsFromItems } from '@platform/ui/list/listRows';
import { CheckIcon, ClockIcon } from 'lucide-react';
import { useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

interface ImportFile {
  source: string;
  bytes?: number;
  installedModelKey: string | null;
  isInstalled: boolean;
  isPending: boolean;
}

const sourceOf = (file: ImportFile) => file.source;
const canSelect = (file: ImportFile) => !file.isInstalled && !file.isPending;

export const ImportResults = ({
  busy,
  onInstall,
  options,
  pendingSources,
  results,
}: {
  busy: boolean;
  onInstall: (sources: string[]) => void;
  options: ReactNode;
  pendingSources: ReadonlySet<string>;
  results: HFLookupState | { path: string; results: FoundModel[] };
}) => {
  const { t } = useTranslation('catalog');
  const isRepo = 'repo' in results;
  const installed = useInstalledSourceKeys();
  const active = useActiveInstallSources();
  const files = useMemo<ImportFile[]>(() => {
    const status = (source: string, scanned = false) => {
      const installedModelKey = isRepo ? (installed.get(source) ?? null) : findInstalledLocalPathKey(source, installed);
      return {
        source,
        installedModelKey,
        isInstalled: scanned || installedModelKey !== null,
        isPending: pendingSources.has(source) || active.has(source),
      };
    };
    return isRepo
      ? results.urls.map((url) => ({ ...status(url), bytes: results.sizes?.[url] }))
      : results.results.map((file) => status(file.path, file.is_installed));
  }, [active, installed, isRepo, pendingSources, results]);
  const [selected, setSelected] = useState<ReadonlySet<string>>(new Set());
  const { filter, filteredItems, setFilter } = useSourceNameFilter(files, sourceOf);
  const rows = useMemo(() => listRowsFromItems(filteredItems, sourceOf), [filteredItems]);
  const visible = useMemo(() => filteredItems.filter(canSelect), [filteredItems]);
  const chosen = useMemo(() => visible.filter((file) => selected.has(file.source)), [visible, selected]);
  const menu = useInstallSourceMenu();
  const target = menu.shown ? filteredItems.find((file) => file.source === menu.shown?.source) : undefined;
  const setChecked = (file: ImportFile, checked: boolean) => {
    const next = new Set(selected);
    if (checked) {
      next.add(file.source);
    } else {
      next.delete(file.source);
    }
    setSelected(next);
  };
  const renderFile = (file: ImportFile, row: ListRowProps) => {
    const name = sourceFileName(file.source);
    const location = sourceLocation(file.source, isRepo ? undefined : results.path);
    const selectable = canSelect(file);
    const checked = selectable && selected.has(file.source);
    return (
      <ListItem
        {...row}
        actions={
          selectable ? null : (
            <InstallSourceButton {...file} name={location ?? name} onInstall={() => onInstall([file.source])} />
          )
        }
        description={location}
        isChecked={checked}
        isMenuOpen={target === file}
        leading={
          selectable ? null : <Icon as={file.isInstalled ? CheckIcon : ClockIcon} boxSize="3" color="fg.muted" />
        }
        title={name}
        trailing={
          file.bytes === undefined ? null : (
            <Text as="span" fontSize="sm" fontVariantNumeric="tabular-nums">
              {formatBytes(file.bytes)}
            </Text>
          )
        }
        onCheckedChange={selectable ? (value) => setChecked(file, value) : undefined}
        onContextMenu={(anchor) => menu.open(file.source, anchor)}
        onPress={selectable ? () => setChecked(file, !checked) : undefined}
      />
    );
  };
  if (!isRepo && files.length === 0) {
    return (
      <Text color="fg.muted" fontSize="md" p="3">
        {t('models.noModelFilesFound', { path: results.path })}
      </Text>
    );
  }
  const summary = isRepo
    ? t('models.filesInRepo', { count: files.length, repo: results.repo })
    : t('models.scanSummary', {
        count: files.length,
        notInstalled: files.filter((file) => !file.isInstalled).length,
        path: results.path,
      });
  const count = chosen.length;
  const total =
    count && chosen.every((file) => file.bytes !== undefined)
      ? formatBytes(chosen.reduce((sum, file) => sum + file.bytes!, 0))
      : null;
  return (
    <>
      <HStack
        borderBottomWidth="1px"
        borderColor="border.subtle"
        gap="2"
        ps={LIST_CHECK_INSET}
        pe="3"
        py="2"
        wrap="wrap"
      >
        <Checkbox.Root
          checked={count === 0 ? false : count === visible.length ? true : 'indeterminate'}
          colorPalette="accent"
          disabled={busy || !visible.length}
          size="sm"
          onCheckedChange={({ checked }) => setSelected(new Set(checked ? visible.map(sourceOf) : []))}
        >
          <Checkbox.HiddenInput aria-label={t('models.importPanel.selectVisible')} />
          <Checkbox.Control />
        </Checkbox.Root>
        <Text color="fg.muted" flex="1" fontSize="md" minW="8rem" overflowWrap="anywhere">
          {summary}
        </Text>
        <Input
          aria-label={t('models.filterFiles')}
          flex="0 1 12rem"
          ms="auto"
          size="sm"
          placeholder={t('models.filterFiles')}
          value={filter}
          onChange={(event) => setFilter(event.currentTarget.value)}
        />
      </HStack>
      <List
        dividers
        emptyState={<Text color="fg.muted">{t('models.noneMatchFilters')}</Text>}
        isBusy={busy}
        label={isRepo ? results.repo : results.path}
        renderItem={renderFile}
        rows={rows}
      />
      <HStack borderTopWidth="1px" gap="3" ps={LIST_CHECK_INSET} pe="3" py="3" wrap="wrap">
        {options}
        <Button
          colorPalette="accent"
          disabled={!count}
          loading={busy}
          ms="auto"
          size="lg"
          onClick={() => onInstall(chosen.map(sourceOf))}
        >
          {isRepo ? t('models.importPanel.pull', { count }) : t('models.importPanel.selected', { count })}
          {total && ` · ${total}`}
        </Button>
      </HStack>
      <InstallSourceContextMenu
        status={target ?? null}
        isOpen={menu.target !== null}
        target={menu.shown}
        onClose={menu.close}
        onExitComplete={menu.release}
        onInstall={() => {
          if (target && canSelect(target)) {
            onInstall([target.source]);
          }
        }}
      />
    </>
  );
};
