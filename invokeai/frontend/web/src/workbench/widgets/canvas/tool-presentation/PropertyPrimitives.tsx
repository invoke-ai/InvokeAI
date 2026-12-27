import type { ElementType, PointerEvent as ReactPointerEvent, ReactNode } from 'react';

import { Badge, chakra, Flex, Grid, Icon, Stack, Switch, Text } from '@chakra-ui/react';
import { SMALL_BUTTON_RADIUS } from '@platform/ui/Button';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { Tooltip } from '@platform/ui/Tooltip';
import { ChevronDownIcon } from 'lucide-react';
import { useCallback, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { setPropertyGroupCollapsed, usePropertyGroupCollapsed } from './propertyGroupStore';

/** Mid grays in every theme: black and white both keep at least 3.8:1 against either square. */
export const COLOR_PREVIEW_SURFACE = {
  bg: '#6b6b6b',
  bgImage: 'conic-gradient(#767676 25%, transparent 0 50%, #767676 0 75%, transparent 0)',
  bgSize: '1rem 1rem',
} as const;

const GROUP_HEADER_HOVER = { color: 'fg' } as const;

/** A row label with a tooltip only while hovered and truncated, so rows at rest mount no portal. */
export const PropertyRowLabel = ({ label, labelId }: { label: string; labelId?: string }) => {
  const [isTipShown, setIsTipShown] = useState(false);
  const showIfCut = useCallback((event: ReactPointerEvent<HTMLParagraphElement>) => {
    const element = event.currentTarget;
    setIsTipShown(element.scrollWidth > element.clientWidth);
  }, []);
  const hide = useCallback(() => setIsTipShown(false), []);
  const text = (
    <Text color="fg.muted" id={labelId} minW="0" truncate onPointerEnter={showIfCut} onPointerLeave={hide}>
      {label}
    </Text>
  );
  return isTipShown ? (
    <Tooltip content={label} open>
      {text}
    </Tooltip>
  ) : (
    text
  );
};

/** Fixed label and trailing columns around a flexible control, so sliders and numbers never wrap. */
export const PropertyControlRow = ({
  children,
  label,
  labelId,
  labelWidth = '4.5rem',
}: {
  children: ReactNode;
  label?: string;
  labelId?: string;
  labelWidth?: string;
}) => (
  <Grid
    alignItems="center"
    columnGap="2"
    gridTemplateColumns={`${labelWidth} minmax(0, 1fr) auto`}
    minH="control.md"
    w="full"
  >
    {label ? <PropertyRowLabel label={label} labelId={labelId} /> : <Text color="fg.muted" id={labelId} minW="0" />}
    {children}
  </Grid>
);

/** A labelled on/off row; the label is the switch's own, so the whole row is one click target. */
export const PropertySwitchRow = ({
  checked,
  disabled,
  label,
  onCheckedChange,
}: {
  checked: boolean;
  disabled?: boolean;
  label: string;
  onCheckedChange: (checked: boolean) => void;
}) => {
  const handleChange = useCallback(
    ({ checked: next }: { checked: boolean }) => onCheckedChange(next),
    [onCheckedChange]
  );
  return (
    <Switch.Root
      checked={checked}
      disabled={disabled}
      justifyContent="space-between"
      minH="control.md"
      w="full"
      onCheckedChange={handleChange}
    >
      <Switch.Label color="fg.muted" fontSize="md">
        {label}
      </Switch.Label>
      <Switch.HiddenInput />
      <Switch.Control>
        <Switch.Thumb />
      </Switch.Control>
    </Switch.Root>
  );
};

/** A named group of rows; collapsible ones remember the user's override per group id. */
export const PropertyGroup = ({
  children,
  collapsible,
  id,
  label,
  hideLabel = false,
}: {
  children: ReactNode;
  /** Absent means always open with a plain header. */
  collapsible?: 'open' | 'collapsed';
  id: string;
  label: string;
  hideLabel?: boolean;
}) => {
  const collapsed = usePropertyGroupCollapsed(id, collapsible === 'collapsed');
  const onToggle = useCallback(() => setPropertyGroupCollapsed(id, !collapsed), [collapsed, id]);
  const open = !collapsible || !collapsed;
  return (
    <Stack aria-label={label} gap="1" position="relative" role="group">
      {collapsible ? (
        <chakra.button
          alignItems="center"
          aria-expanded={open}
          color="fg.muted"
          display="flex"
          gap="1"
          rounded={SMALL_BUTTON_RADIUS}
          type="button"
          w="fit-content"
          _hover={GROUP_HEADER_HOVER}
          onClick={onToggle}
        >
          <Icon
            as={ChevronDownIcon}
            boxSize="3"
            transform={open ? undefined : 'rotate(-90deg)'}
            transitionDuration="fast"
            transitionProperty="transform"
          />
          <Text fontSize="md" fontWeight="600">
            {label}
          </Text>
        </chakra.button>
      ) : (
        <Text color="fg.muted" fontWeight="600" hidden={hideLabel}>
          {label}
        </Text>
      )}
      {open ? children : null}
    </Stack>
  );
};

/** A labelled choice row rendered as a full-width segmented control: up to 5 text options, or more as icons. */
export const PropertySegmentedRow = <Value extends string>({
  describedBy,
  disabled,
  label,
  onValueChange,
  options,
  value,
}: {
  describedBy?: string;
  disabled?: boolean;
  label: string;
  onValueChange: (value: Value) => void;
  options: readonly { value: Value; label: ReactNode; icon?: ElementType; disabled?: boolean }[];
  value: Value;
}) => {
  const handleChange = useCallback(
    (next: string) => {
      if (next !== value) {
        onValueChange(next as Value);
      }
    },
    [onValueChange, value]
  );
  return (
    <PropertyControlRow label={label}>
      <SegmentedControl
        aria-describedby={describedBy}
        ariaLabel={label}
        disabled={disabled}
        gridColumn="2 / -1"
        options={options}
        value={value}
        onChange={handleChange}
      />
    </PropertyControlRow>
  );
};

const CHIP_ON_HEADING_CSS = { insetEnd: '0', maxW: '60%', position: 'absolute', top: '-0.5' } as const;

/** Identify whether the form edits creation defaults or selected content; `onHeading` shares its group's title line. */
export const EditTargetChip = ({ layerName, onHeading = false }: { layerName: string | null; onHeading?: boolean }) => {
  const { t } = useTranslation();
  return (
    <Flex css={onHeading ? CHIP_ON_HEADING_CSS : undefined} justify="flex-end">
      <Badge
        colorPalette={layerName === null ? 'gray' : 'blue'}
        maxW="full"
        size="lg"
        title={layerName === null ? undefined : layerName}
        variant="surface"
      >
        <Text minW="0" truncate>
          {layerName === null
            ? t('widgets.properties.target.defaults')
            : t('widgets.properties.target.editing', { name: layerName })}
        </Text>
      </Badge>
    </Flex>
  );
};
