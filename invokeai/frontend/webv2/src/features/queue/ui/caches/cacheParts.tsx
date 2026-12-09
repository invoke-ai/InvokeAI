import type { CacheNotice } from '@features/queue/ui/modelCacheStore';
import type { ReactNode } from 'react';

import { Box, HStack, Progress, Stack, Text } from '@chakra-ui/react';

/** `children` are the section's controls, beside its title. */
export const SectionHeader = ({ children, title }: { children?: ReactNode; title: string }) => (
  <HStack gap="1.5" minH="6">
    <Text
      as="h3"
      color="fg.muted"
      flex="1"
      fontSize="xs"
      fontWeight="600"
      letterSpacing="0.07em"
      minW="0"
      textTransform="uppercase"
      truncate
    >
      {title}
    </Text>
    {children}
  </HStack>
);

export const UsageValue = ({ children, warning = false }: { children: string; warning?: boolean }) => (
  <Text
    color={warning ? 'fg.warning' : 'fg.muted'}
    flexShrink="0"
    fontSize="sm"
    fontVariantNumeric="tabular-nums"
    whiteSpace="nowrap"
  >
    {children}
  </Text>
);

/** `label` names the bar with its reading in words; the visible text beside it is not tied to the bar. */
export const Meter = ({ label, ratio, warning = false }: { label: string; ratio: number; warning?: boolean }) => (
  <Progress.Root max={1} minW="0" value={Math.min(1, Math.max(0, ratio))}>
    {/* The track is the progressbar; its default name is only the percentage. */}
    <Progress.Track aria-label={label} bg="bg.emphasized" borderRadius="full" h="1">
      <Progress.Range bg={warning ? 'fg.warning' : 'fg.subtle'} borderRadius="full" />
    </Progress.Track>
  </Progress.Root>
);

export const UsageLine = ({
  label,
  meterLabel,
  ratio,
  value,
  warning = false,
}: {
  label: string;
  meterLabel: string;
  /** Null when the limit is unknown, so there is nothing to fill. */
  ratio: number | null;
  value: string;
  warning?: boolean;
}) => (
  <Stack gap="1">
    <HStack gap="2">
      <Text flex="1" fontSize="sm" minW="0" truncate>
        {label}
      </Text>
      <UsageValue warning={warning}>{value}</UsageValue>
    </HStack>
    {ratio === null ? null : <Meter label={meterLabel} ratio={ratio} warning={warning} />}
  </Stack>
);

export const Hint = ({ children, tone = 'muted' }: { children: ReactNode; tone?: 'error' | 'muted' | 'warning' }) => (
  <Text color={tone === 'muted' ? 'fg.muted' : `fg.${tone}`} fontSize="sm">
    {children}
  </Text>
);

const NOTICE_COLOR = { error: 'fg.error', info: 'fg', warning: 'fg.warning' } as const;

/** Always mounted, so screen readers announce a result as it appears. */
export const NoticeRegion = ({ notice }: { notice: CacheNotice | null }) => (
  <Box pt={notice ? '2' : undefined} role="status">
    {notice ? (
      <Stack bg="bg.subtle" borderRadius="sm" gap="0.5" px="2" py="1.5">
        {notice.lines.map((line) => (
          <Text key={line} color={NOTICE_COLOR[notice.tone]} fontSize="sm">
            {line}
          </Text>
        ))}
      </Stack>
    ) : null}
  </Box>
);
