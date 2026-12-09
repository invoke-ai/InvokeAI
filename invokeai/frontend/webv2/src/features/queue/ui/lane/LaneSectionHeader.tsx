/* oxlint-disable react-perf/jsx-no-new-function-as-prop */
import type { QueueBatchPage, QueueHistoryFilter, QueueLaneSection } from '@features/queue/core/lane';
import type { ReactNode } from 'react';

import { Box, HStack, Icon, Menu, Portal, Stack, Text } from '@chakra-ui/react';
import { IconButton } from '@platform/ui/Button';
import { MenuContent } from '@platform/ui/Menu';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { ChevronDownIcon, ListFilterIcon, PauseIcon } from 'lucide-react';
import { useState } from 'react';
import { useTranslation } from 'react-i18next';

const SECTION_LABEL_KEYS = {
  history: 'widgets.queue.lane.section.history',
  next: 'widgets.queue.lane.section.next',
  now: 'widgets.queue.lane.section.now',
} satisfies Record<QueueLaneSection, string>;

const FILTER_LABEL_KEYS = {
  canceled: 'widgets.queue.lane.filter.canceled',
  failed: 'widgets.queue.lane.filter.failed',
} satisfies Record<QueueHistoryFilter, string>;

const FILTERED_KEYS = {
  canceled: 'widgets.queue.lane.filtered.canceled',
  failed: 'widgets.queue.lane.filtered.failed',
} satisfies Record<QueueHistoryFilter, string>;

const CHEVRON_COLLAPSED = { transform: 'rotate(-90deg)' } as const;
const TOGGLE_EXPANDED = { _hover: { bg: 'colorPalette.hoverTint/10' }, bg: 'transparent' } as const;
const MENU_POSITIONING = { placement: 'bottom-end' } as const;

export interface HistoryFilterControl {
  totals: QueueBatchPage['totals'] | null;
  value: QueueHistoryFilter | null;
  onChange: (value: QueueHistoryFilter | null) => void;
}

const FilterCount = ({ count }: { count: number | undefined }) =>
  count === undefined ? null : (
    <Text color="fg.muted" fontSize="sm" fontVariantNumeric="tabular-nums" ms="auto">
      {count}
    </Text>
  );

const FILTERED_TONES = {
  canceled: { borderColor: 'border.emphasized', color: 'fg' },
  failed: { borderColor: 'border.error', color: 'fg.error' },
} as const satisfies Record<QueueHistoryFilter, { borderColor: string; color: string }>;

/** One control throughout: it opens the filters, and once one applies, it is tinted and clears it, keeping focus. */
const HistoryFilterButton = ({ filter }: { filter: HistoryFilterControl }) => {
  const { t } = useTranslation();
  const triggerIds = useTooltipTriggerIds();
  const [isOpen, setIsOpen] = useState(false);
  const label = t(filter.value ? 'widgets.queue.lane.filter.clear' : 'widgets.queue.lane.filter.label');

  return (
    <Menu.Root
      ids={triggerIds}
      lazyMount
      open={isOpen}
      positioning={MENU_POSITIONING}
      unmountOnExit
      onOpenChange={(details) => {
        if (details.open && filter.value) {
          filter.onChange(null);
          return;
        }
        setIsOpen(details.open);
      }}
    >
      <Tooltip content={label} disabled={isOpen} ids={triggerIds} keepsRootWhenDisabled>
        <Menu.Trigger asChild>
          <IconButton
            aria-label={label}
            borderWidth="1px"
            color="fg.muted"
            size="xs"
            variant="ghost"
            {...(filter.value ? FILTERED_TONES[filter.value] : { borderColor: 'transparent' })}
          >
            <Icon as={ListFilterIcon} boxSize="3.5" />
          </IconButton>
        </Menu.Trigger>
      </Tooltip>
      <Portal>
        <Menu.Positioner>
          <MenuContent minW="10rem" py="1">
            <Menu.RadioItemGroup
              value="all"
              onValueChange={(details) =>
                filter.onChange(details.value === 'all' ? null : (details.value as QueueHistoryFilter))
              }
            >
              <Menu.RadioItem value="all">
                <Menu.ItemText fontSize="md">{t('widgets.queue.lane.filter.all')}</Menu.ItemText>
                <FilterCount count={filter.totals?.all} />
                <Menu.ItemIndicator />
              </Menu.RadioItem>
              {(['failed', 'canceled'] as const).map((value) => (
                <Menu.RadioItem key={value} value={value}>
                  <Menu.ItemText color={value === 'failed' ? 'fg.error' : undefined} fontSize="md">
                    {t(FILTER_LABEL_KEYS[value])}
                  </Menu.ItemText>
                  <FilterCount count={filter.totals?.[value]} />
                  <Menu.ItemIndicator />
                </Menu.RadioItem>
              ))}
            </Menu.RadioItemGroup>
          </MenuContent>
        </Menu.Positioner>
      </Portal>
    </Menu.Root>
  );
};

export const PausedBadge = ({ label }: { label: string }) => (
  <HStack
    borderColor="fg.warning"
    borderWidth="1px"
    color="fg.warning"
    flexShrink={1}
    gap="1"
    h="18px"
    minW="0"
    px="1.5"
    rounded="sm"
  >
    <Icon as={PauseIcon} boxSize="2.5" fill="currentColor" flexShrink={0} />
    <Text fontSize="sm" fontWeight="600" lineHeight="1" truncate>
      {label}
    </Text>
  </HStack>
);

export const LaneSectionHeader = ({
  badge,
  collapsed,
  count,
  filter,
  section,
  summary,
  onToggle,
}: {
  badge?: ReactNode;
  collapsed: boolean;
  count: number | null;
  filter?: HistoryFilterControl;
  section: QueueLaneSection;
  summary?: ReactNode;
  onToggle: (section: QueueLaneSection) => void;
}) => {
  const { t } = useTranslation();
  const filtered = filter?.value ?? null;
  const name = t(SECTION_LABEL_KEYS[section]);
  const toggleLabel = t(collapsed ? 'widgets.queue.lane.expandSection' : 'widgets.queue.lane.collapseSection', {
    section: name,
  });

  return (
    <Stack data-lane-section={section} gap="1" pb="1.5" pt="3">
      <HStack gap="1.5" minH="6">
        <Text as="h3" color="fg" flexShrink={0} fontSize="lg" fontWeight="600" lineHeight="1.2">
          {name}
        </Text>
        {filtered ? (
          <Text
            color={filtered === 'failed' ? 'fg.error' : 'fg'}
            fontSize="lg"
            fontVariantNumeric="tabular-nums"
            lineHeight="1.2"
            truncate
          >
            {t(FILTERED_KEYS[filtered], { count: filter?.totals?.[filtered] ?? 0 })}
          </Text>
        ) : count !== null ? (
          <Text color="fg.muted" fontSize="lg" fontVariantNumeric="tabular-nums" lineHeight="1.2">
            {count}
          </Text>
        ) : null}
        {badge}
        <Box flex="1" />
        {filter && !collapsed ? <HistoryFilterButton filter={filter} /> : null}
        <IconButton
          aria-expanded={!collapsed}
          aria-label={toggleLabel}
          color="fg.muted"
          data-lane-section-header={section}
          size="xs"
          tooltip={toggleLabel}
          variant="ghost"
          _expanded={TOGGLE_EXPANDED}
          onClick={() => onToggle(section)}
        >
          <Icon
            as={ChevronDownIcon}
            boxSize="3.5"
            style={collapsed ? CHEVRON_COLLAPSED : undefined}
            transition="transform var(--wb-motion-duration-fast) ease"
          />
        </IconButton>
      </HStack>
      {collapsed && summary ? summary : null}
    </Stack>
  );
};
