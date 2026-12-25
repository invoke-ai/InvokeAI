import type { ResultDestination } from '@workbench/invocationContracts';

import { SegmentGroup } from '@chakra-ui/react';
import { WidgetIcon } from '@workbench/iconResolver';
import { ROUTE_LABEL_KEYS } from '@workbench/invocation';
import { getWidgetById } from '@workbench/widgetRegistry';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

export const RoutingDestinationSegments = ({
  ariaLabel,
  disabled,
  onChange,
  options,
  size,
  value,
}: {
  ariaLabel: string;
  disabled?: boolean;
  onChange: (destination: ResultDestination) => void;
  /** The destinations the route's source can send to (`getSourceDestinations`). */
  options: readonly ResultDestination[];
  /** `xs` fits the dense Invoke card; unset keeps the dialog's working size. */
  size?: 'xs';
  value: ResultDestination | null;
}) => {
  const { t } = useTranslation();
  const handleChange = useCallback(
    (event: { value: string | null }) => {
      if (event.value) {
        onChange(event.value as ResultDestination);
      }
    },
    [onChange]
  );

  return (
    <SegmentGroup.Root
      aria-label={ariaLabel}
      disabled={disabled}
      size={size}
      value={value}
      onValueChange={handleChange}
    >
      <SegmentGroup.Indicator />
      {options.map((destination) => (
        <SegmentGroup.Item key={destination} flex="1" justifyContent="center" value={destination}>
          <SegmentGroup.ItemHiddenInput />
          <SegmentGroup.ItemText alignItems="center" display="flex" fontSize={size} gap={size === 'xs' ? '1' : '1.5'}>
            <WidgetIcon boxSize={size === 'xs' ? '3' : '3.5'} icon={getWidgetById(destination)?.manifest.icon} />
            {t(ROUTE_LABEL_KEYS[destination])}
          </SegmentGroup.ItemText>
        </SegmentGroup.Item>
      ))}
    </SegmentGroup.Root>
  );
};
