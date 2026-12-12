import type { StarterMatch } from '@features/models/core/starters';
import type { StarterBuild, StarterCatalog, StarterModel } from '@features/models/core/types';
import type { ListContextMenuAnchor } from '@platform/ui/list/ListItem';
import type { MouseEvent } from 'react';

import { Box, Flex, Icon, Text, chakra } from '@chakra-ui/react';
import { getModelBaseLabel } from '@features/models/core/baseIdentity';
import { isReady, isRepair, missingRecord } from '@features/models/core/starters';
import { InstallSourceContextMenu, useInstallSourceMenu } from '@features/models/ui/shared/InstallSourceMenu';
import { openInstallQueue, openModelDetail, updateModelsUi } from '@features/models/ui/uiStore';
import { formatBytes } from '@platform/i18n/languages';
import { Button, IconButton } from '@platform/ui/Button';
import { CheckIcon, ChevronDownIcon, ChevronUpIcon, ChevronRightIcon } from 'lucide-react';
import { memo, useMemo, useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { StarterPlan, Verdict, type RelatedHandler } from './StarterPlan';
import { isInstalling, useStarterInstall } from './useStarterInstall';

interface ListProps {
  bySource: ReadonlyMap<string, StarterModel>;
  catalog: StarterCatalog;
  onRelated: RelatedHandler;
}
const ROW_CSS = {
  display: 'grid',
  gridTemplateColumns: 'minmax(8rem, 1.2fr) minmax(9rem, 1.95fr) minmax(4rem,.65fr) minmax(6rem,.65fr) 14rem',
  gridTemplateAreas: '"name summary family verdict actions"',
  '& > [data-list-primary]': { gridArea: 'name' },
  '& > [data-summary]': { gridArea: 'summary' },
  '& > [data-family]': { gridArea: 'family' },
  '& > [data-verdict]': { gridArea: 'verdict' },
  '& > [data-actions]': { gridArea: 'actions' },
  alignItems: 'center',
  columnGap: '3',
  rowGap: '0.5',
  px: '3',
  py: '2',
  fontSize: 'md',
  transition: 'background-color var(--wb-motion-duration-fast) ease',
  '&:hover, &:focus-within': { bg: 'bg.muted' },
  '& [data-list-primary]:hover': { color: 'accent.fg' },
  '@container (40rem <= width < 52rem)': {
    gridTemplateColumns: 'minmax(0, 1fr) minmax(5rem,.35fr) 6rem 14rem',
    gridTemplateAreas: '"name family verdict actions" "summary family verdict actions"',
  },
  '@container (31rem <= width < 40rem)': {
    gridTemplateColumns: 'minmax(0,1fr) 5.5rem 13rem',
    gridTemplateAreas: '"name family actions" "summary verdict actions"',
  },
  '@container (24rem <= width < 31rem)': {
    gridTemplateColumns: 'minmax(0,1fr) auto',
    gridTemplateAreas: '"name verdict" "summary summary" "family actions"',
    rowGap: '1',
    '& > [data-verdict]': { justifySelf: 'end' },
  },
  '@container (width < 24rem)': {
    gridTemplateColumns: 'minmax(0,1fr) auto',
    gridTemplateAreas: '"name verdict" "summary summary" "actions actions"',
    rowGap: '1',
    '& > [data-family]': { display: 'none' },
    '& > [data-actions]': { justifySelf: 'start' },
  },
} as const;
const ROOT_CSS = { containerType: 'inline-size' } as const;

const StarterItem = memo(function StarterItem({
  row,
  build: initial,
  model,
  bySource,
  catalog,
  onRelated,
  onInstall,
  active,
  current,
  onMenu,
  menuOpen,
}: StarterMatch &
  ListProps & {
    active: ReadonlySet<string>;
    current: boolean;
    onInstall: (build: StarterBuild, fp8: boolean) => void;
    onMenu: (build: StarterBuild, fp8: boolean, anchor: ListContextMenuAnchor) => void;
    menuOpen: boolean;
  }) {
  const { t } = useTranslation('catalog');
  const [expanded, setExpanded] = useState(false);
  const [source, setSource] = useState<string | null>(null);
  const [fp8, setFp8] = useState(false);
  const build = row.builds.find((candidate) => candidate.source === source) ?? initial;
  const choose = useCallback((selected: StarterBuild) => {
    setSource(selected.source);
    setFp8(false);
  }, []);
  const toggle = useCallback(() => setExpanded(!expanded), [expanded]);
  const submit = useCallback(() => onInstall(build, fp8), [onInstall, build, fp8]);
  const busy = isInstalling(build, active);
  const missingKey = missingRecord(build)?.missing_key;
  const showMissing = useCallback(() => {
    if (missingKey) {
      openModelDetail(missingKey);
    }
  }, [missingKey]);
  const available = !missingKey && build.fit !== 'unknown' && build.fit !== 'blocked' && !isReady(build);
  const installed = row.builds.filter(isReady);
  const showInstall = available && !busy;
  const name = t('models.catalog.showBuilds', { name: row.name });
  const contextMenu = useCallback(
    (event: MouseEvent<HTMLElement>) => {
      if (!current || missingKey || (!available && !isReady(build) && !busy)) {
        return;
      }
      event.preventDefault();
      const button = event.currentTarget.querySelector<HTMLElement>('[data-list-primary]');
      const rect = event.currentTarget.getBoundingClientRect();
      onMenu(build, fp8, {
        focusTarget: () => button,
        restoreFocus: () => button?.focus(),
        x: event.clientX || rect.left,
        y: event.clientY || rect.bottom,
      });
    },
    [available, busy, build, current, missingKey, onMenu, fp8]
  );
  const installLabel = missingKey
    ? t('models.missingFile')
    : [
        t(isRepair(build) ? 'models.starter.repair' : 'models.install'),
        row.builds.length > 1 ? build.label : null,
        build.download_bytes !== null ? formatBytes(build.download_bytes) : t('models.catalog.unknownSize'),
      ]
        .filter(Boolean)
        .join(' · ');
  return (
    <Box
      role="listitem"
      borderTopWidth="1px"
      borderColor="border.subtle"
      bg={expanded || menuOpen ? 'bg.subtle' : undefined}
      overflowWrap="anywhere"
    >
      <Box
        css={ROW_CSS}
        onContextMenu={contextMenu}
        data-list-row={build.source}
        data-menu-open={menuOpen || undefined}
      >
        <chakra.button
          type="button"
          data-list-primary=""
          aria-expanded={expanded}
          onClick={toggle}
          textAlign="start"
          fontWeight="600"
          fontSize="md"
          rounded="xs"
          cursor="pointer"
          focusVisibleRing="inside"
        >
          {row.name}
        </chakra.button>
        <Text data-summary="" lineClamp={2} color="fg.muted" fontSize="sm">
          {row.summary}
          {row.license && /restricted|non-commercial/i.test(row.license) ? ` · ${row.license}` : null}
        </Text>
        <Text data-family="" color="fg.muted" fontSize="sm">
          {row.scope === 'models' ? getModelBaseLabel(model.base) : row.task}
        </Text>
        <Box data-verdict="">
          {installed.length ? (
            <Text fontSize="sm">
              <Icon as={CheckIcon} color="fg.success" boxSize="3" /> {t('models.installed')} ·{' '}
              {installed.map((item) => item.label).join(', ')}
            </Text>
          ) : (
            <Verdict build={build} />
          )}
        </Box>
        <Flex data-actions="" justifySelf="end" maxW="full" fontVariantNumeric="tabular-nums">
          {showInstall || busy || missingKey ? (
            <>
              <Button
                variant="outline"
                size="md"
                borderEndRadius="0"
                minW="0"
                h="auto"
                minH="7"
                whiteSpace="normal"
                aria-label={busy ? undefined : `${installLabel} · ${row.name}`}
                disabled={!current && !busy}
                onClick={busy ? openInstallQueue : missingKey ? showMissing : submit}
              >
                {busy ? t('models.launchpad.openQueue') : installLabel}
              </Button>
              <IconButton
                variant="outline"
                size="md"
                aria-label={name}
                tooltip={name}
                aria-expanded={expanded}
                onClick={toggle}
                borderStartRadius="0"
                ms="-1px"
              >
                {expanded ? <ChevronUpIcon /> : <ChevronDownIcon />}
              </IconButton>
            </>
          ) : (
            <Button size="md" variant="outline" aria-label={name} aria-expanded={expanded} onClick={toggle}>
              {t('models.catalog.builds')}
              {expanded ? <ChevronUpIcon /> : <ChevronDownIcon />}
            </Button>
          )}
        </Flex>
      </Box>
      {expanded ? (
        <StarterPlan
          row={row}
          build={build}
          catalog={catalog}
          bySource={bySource}
          active={busy}
          current={current}
          reviewed={source === build.source}
          fp8={fp8}
          onFp8={setFp8}
          onSelect={choose}
          onInstall={submit}
          onRelated={onRelated}
        />
      ) : null}
    </Box>
  );
});

export const StarterList = ({ matches, catalog, bySource, onRelated }: ListProps & { matches: StarterMatch[] }) => {
  const { t } = useTranslation('catalog');
  const { active, install, current } = useStarterInstall(bySource);
  const [showBlocked, setShowBlocked] = useState(false);
  const { open, ...menu } = useInstallSourceMenu();
  const [menuFp8, setMenuFp8] = useState(false);
  const openMenu = useCallback(
    (build: StarterBuild, fp8: boolean, anchor: ListContextMenuAnchor) => {
      setMenuFp8(fp8);
      open(build.source, anchor);
    },
    [open]
  );
  const toggleBlocked = useCallback(() => setShowBlocked(!showBlocked), [showBlocked]);
  const submit = useCallback(
    (build: StarterBuild, fp8: boolean) => {
      if (catalog.offer?.source === build.source) {
        updateModelsUi({ firstImageOpen: true });
      }
      void install(build, fp8);
    },
    [catalog, install]
  );
  const blocked = matches.filter(({ row }) => row.builds.every((build) => build.fit === 'blocked'));
  const normal = matches.filter(({ row }) => row.builds.some((build) => build.fit !== 'blocked'));
  const menuBuild = menu.shown
    ? matches.flatMap(({ row }) => row.builds).find((build) => build.source === menu.shown?.source)
    : null;
  const installFromMenu = useCallback(() => {
    if (
      menuBuild &&
      current &&
      !missingRecord(menuBuild) &&
      menuBuild.fit !== 'blocked' &&
      menuBuild.fit !== 'unknown'
    ) {
      submit(menuBuild, menuFp8);
    }
  }, [current, menuBuild, menuFp8, submit]);
  const menuStatus = useMemo(
    () =>
      menuBuild
        ? {
            installedModelKey: isReady(menuBuild)
              ? (menuBuild.files.find((file) => file.source === menuBuild.source)?.installed_key ?? null)
              : null,
            isInstalled: isReady(menuBuild),
            isPending: isInstalling(menuBuild, active),
          }
        : null,
    [menuBuild, active]
  );
  const renderItem = ({ row, build, model }: StarterMatch) => (
    <StarterItem
      key={build.source}
      row={row}
      model={model}
      build={build}
      catalog={catalog}
      bySource={bySource}
      active={active}
      current={current}
      onRelated={onRelated}
      onInstall={submit}
      onMenu={openMenu}
      menuOpen={!!menuBuild && row.builds.includes(menuBuild)}
    />
  );
  return (
    <Box css={ROOT_CSS}>
      {!current ? (
        <Text px="3" py="2" fontSize="sm" role="status">
          {t('models.loadingModels')}
        </Text>
      ) : null}
      <Box role="list" aria-label={t('models.starterModelsList')}>
        {normal.map(renderItem)}
      </Box>
      {blocked.length ? (
        <Box borderTopWidth="1px" borderColor="border.subtle">
          <Button
            w="full"
            justifyContent="start"
            variant="ghost"
            py="2"
            h="auto"
            whiteSpace="normal"
            aria-expanded={showBlocked}
            onClick={toggleBlocked}
          >
            <Icon as={showBlocked ? ChevronDownIcon : ChevronRightIcon} boxSize="3" />
            {t('models.catalog.fold', { count: blocked.length })}
            <Text as="span" color="fg.muted" truncate>
              {blocked[0]?.row.name} · {blocked[0]?.build.reason}
            </Text>
          </Button>
          {showBlocked ? <Box role="list">{blocked.map(renderItem)}</Box> : null}
        </Box>
      ) : null}
      <InstallSourceContextMenu
        status={menuStatus}
        isOpen={current && menu.target !== null && !!menuBuild && !missingRecord(menuBuild)}
        target={menu.shown}
        onClose={menu.close}
        onExitComplete={menu.release}
        onInstall={installFromMenu}
      />
    </Box>
  );
};
