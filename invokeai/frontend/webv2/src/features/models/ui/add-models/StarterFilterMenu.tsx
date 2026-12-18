import type { StarterFilters } from '@features/models/core/starters';
import type { StarterModel, StarterRow } from '@features/models/core/types';

import { Flex, Icon, Menu, Portal, Text } from '@chakra-ui/react';
import { getModelBaseLabel } from '@features/models/core/baseIdentity';
import { Button } from '@platform/ui/Button';
import { MenuContent } from '@platform/ui/Menu';
import { ChevronDownIcon } from 'lucide-react';
import { useCallback, useMemo } from 'react';
import { useTranslation } from 'react-i18next';

const MENU_POSITION = { placement: 'bottom-end' } as const;
const Filter = ({
  label,
  options,
  value,
  onSelect,
  allowAll = true,
}: {
  label: string;
  options: Map<string, string>;
  value: string | null;
  onSelect: (id: string | null) => void;
  allowAll?: boolean;
}) => {
  const { t } = useTranslation('catalog');
  const choose = useCallback(({ value: id }: { value: string }) => onSelect(id === 'all' ? null : id), [onSelect]);
  const selected = value && options.get(value);
  return (
    <Menu.Root lazyMount unmountOnExit positioning={MENU_POSITION} onSelect={choose}>
      <Menu.Trigger asChild>
        <Button
          size="sm"
          color={allowAll && value ? 'fg' : 'fg.muted'}
          variant={allowAll && value ? 'subtle' : 'ghost'}
          minW="0"
          px="1.5"
          aria-label={allowAll && selected ? `${label} · ${selected}` : label}
        >
          <Text as="span" truncate>
            {allowAll && selected ? selected : label}
          </Text>
          <Icon as={ChevronDownIcon} boxSize="3" />
        </Button>
      </Menu.Trigger>
      <Portal>
        <Menu.Positioner>
          <MenuContent maxH="min(24rem, var(--available-height))" overflowY="auto">
            <Menu.RadioItemGroup value={value ?? 'all'}>
              {allowAll ? (
                <Menu.RadioItem value="all">
                  <Menu.ItemIndicator />
                  {t('common.all')}
                </Menu.RadioItem>
              ) : null}
              {[...options].map(([id, title]) => (
                <Menu.RadioItem key={id} value={id}>
                  <Menu.ItemIndicator />
                  {title}
                </Menu.RadioItem>
              ))}
            </Menu.RadioItemGroup>
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

export const StarterFilterMenu = ({
  rows,
  bySource,
  filters,
  onChange,
}: {
  rows: StarterRow[];
  bySource: ReadonlyMap<string, StarterModel>;
  filters: StarterFilters;
  onChange: (filters: StarterFilters) => void;
}) => {
  const { t } = useTranslation('catalog');
  const { families, tasks, licenses } = useMemo(() => {
    const families = new Map<string, string>();
    const tasks = new Map<string, string>();
    const licenses = new Map<string, string>();
    for (const row of rows) {
      const model = row.builds[0] && bySource.get(row.builds[0].source);
      if (!model) {
        continue;
      }
      for (const base of [model.base, ...(model.compatible_bases ?? [])]) {
        families.set(base, getModelBaseLabel(base));
      }
      tasks.set(row.task, row.task);
      if (row.license) {
        licenses.set(row.license, row.license);
      }
    }
    return { families, tasks, licenses };
  }, [rows, bySource]);
  const sorts = new Map([
    ['fit', t('models.catalog.bestFit')],
    ['name', t('models.sort.name')],
    ['family', t('models.catalog.family')],
    ['size', t('models.catalog.download')],
  ]);
  const family = useCallback((family: string | null) => onChange({ ...filters, family }), [onChange, filters]);
  const task = useCallback((task: string | null) => onChange({ ...filters, task }), [onChange, filters]);
  const license = useCallback((license: string | null) => onChange({ ...filters, license }), [onChange, filters]);
  const sort = useCallback(
    (sort: string | null) => onChange({ ...filters, sort: sort as StarterFilters['sort'] }),
    [onChange, filters]
  );
  return (
    <Flex wrap="wrap" align="center" minW="0" py="1" gap="0.5">
      <Filter label={t('models.catalog.family')} options={families} value={filters.family} onSelect={family} />
      <Filter label={t('models.catalog.task')} options={tasks} value={filters.task} onSelect={task} />
      <Filter label={t('models.catalog.license')} options={licenses} value={filters.license} onSelect={license} />
      <Filter
        label={t('models.catalog.sort', { sort: sorts.get(filters.sort) })}
        options={sorts}
        value={filters.sort}
        onSelect={sort}
        allowAll={false}
      />
    </Flex>
  );
};
