/* eslint-disable react-perf/jsx-no-new-function-as-prop */
import type { SelectTriggerProps } from '@chakra-ui/react';
import type { WeightStorage } from '@features/models/core/types';

import { Checkbox, createListCollection, HStack, Text, VisuallyHidden } from '@chakra-ui/react';
import { Select } from '@platform/ui/Select';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { useId, useMemo, type Ref } from 'react';
import { useTranslation } from 'react-i18next';

const WEIGHT_STORAGE_POSITIONING = { fitViewport: true, sameWidth: false };
const WEIGHT_STORAGE_CONTENT_PROPS = { maxW: 'var(--available-width)' };

/**
 * The legacy FP8 switch remains for loaders that still use the original storage behavior. Modern choices are offered
 * only when the backend advertises them and are checked against the identified model during install.
 */
export const WeightStorageSelect = ({
  ids,
  label,
  onChange,
  options,
  size = 'sm',
  value,
  ...triggerProps
}: {
  ids: ReturnType<typeof useTooltipTriggerIds>;
  label: string;
  onChange: (value: WeightStorage | undefined) => void;
  options: readonly string[];
  size?: 'sm' | 'lg';
  value: WeightStorage | undefined;
} & Omit<SelectTriggerProps, 'children' | 'onChange' | 'size'> & { ref?: Ref<HTMLButtonElement> }) => {
  const { t } = useTranslation();
  const collection = useMemo(
    () =>
      createListCollection({
        items: [
          { label: t('models.weightStorageNoOverride'), value: '__inherit__' },
          ...options.map((option) => ({
            label: t(`models.weightStorageOption.${option === 'fp8' ? 'legacyFp8' : option}`, {
              defaultValue: option,
            }),
            value: option,
          })),
        ],
      }),
    [options, t]
  );
  const selectValue = useMemo(() => [value ?? '__inherit__'], [value]);

  return (
    <Select
      aria-label={label}
      collection={collection}
      contentProps={WEIGHT_STORAGE_CONTENT_PROPS}
      fitContent
      flexShrink="0"
      ids={ids}
      maxW="full"
      positioning={WEIGHT_STORAGE_POSITIONING}
      size={size}
      triggerProps={triggerProps}
      value={selectValue}
      onValueChange={({ value: selected }) => {
        const next = selected[0];
        onChange(next && next !== '__inherit__' ? (next as WeightStorage) : undefined);
      }}
    />
  );
};

export const InstallOptions = ({
  fp8Storage,
  inplace,
  inplaceLockedIn = null,
  onSetFp8Storage,
  onSetInplace,
  onSetWeightStorage,
  weightStorage,
  weightStorageOptions,
}: {
  fp8Storage: boolean;
  /** Omitted, with its setter, for sources that cannot be installed in place (URLs, repos). */
  inplace?: boolean;
  /** The models folder the sources are in, which always installs in place: shown on and disabled, with the reason. */
  inplaceLockedIn?: string | null;
  onSetFp8Storage: (fp8Storage: boolean) => void;
  onSetInplace?: (inplace: boolean) => void;
  onSetWeightStorage?: (weightStorage: WeightStorage | undefined) => void;
  weightStorage?: WeightStorage;
  weightStorageOptions?: readonly string[] | null;
}) => {
  const { t } = useTranslation();
  const showInplace = inplace !== undefined && onSetInplace !== undefined;
  const inplaceLocked = inplaceLockedIn !== null;
  // A tooltip describes its trigger, the label; the focusable FP8 input needs the same text to be announced.
  const fp8StorageDescriptionId = useId();
  const inplaceLockedDescriptionId = useId();
  const weightStorageIds = useTooltipTriggerIds();

  return (
    <HStack columnGap="3" flexWrap="wrap" minW="0" rowGap="1">
      {showInplace ? (
        <Checkbox.Root
          checked={inplace || inplaceLocked}
          colorPalette="accent"
          disabled={inplaceLocked}
          flexShrink="0"
          maxW="full"
          size="sm"
          onCheckedChange={(event) => onSetInplace(event.checked === true)}
        >
          <Checkbox.HiddenInput aria-describedby={inplaceLocked ? inplaceLockedDescriptionId : undefined} />
          <Checkbox.Control />
          <Checkbox.Label fontSize="xs">{t('models.installInPlace')}</Checkbox.Label>
        </Checkbox.Root>
      ) : null}
      <Tooltip content={t('models.installFp8StorageTooltip')}>
        <Checkbox.Root
          checked={fp8Storage}
          colorPalette="accent"
          flexShrink="0"
          maxW="full"
          size="sm"
          onCheckedChange={(event) => onSetFp8Storage(event.checked === true)}
        >
          <Checkbox.HiddenInput aria-describedby={fp8StorageDescriptionId} />
          <Checkbox.Control />
          <Checkbox.Label fontSize="xs">{t('models.installFp8Storage')}</Checkbox.Label>
        </Checkbox.Root>
      </Tooltip>
      <VisuallyHidden id={fp8StorageDescriptionId}>{t('models.installFp8StorageTooltip')}</VisuallyHidden>
      {weightStorageOptions && onSetWeightStorage ? (
        <Tooltip content={t('models.installWeightStorageTooltip')} ids={weightStorageIds}>
          <WeightStorageSelect
            ids={weightStorageIds}
            label={t('models.installWeightStorage')}
            options={weightStorageOptions}
            value={weightStorage}
            onChange={onSetWeightStorage}
          />
        </Tooltip>
      ) : null}
      {showInplace && inplaceLocked ? (
        <Text
          color="fg.muted"
          flexBasis="100%"
          fontSize="xs"
          id={inplaceLockedDescriptionId}
          minW="0"
          overflowWrap="anywhere"
        >
          {t('models.installInPlaceLocked', { path: inplaceLockedIn })}
        </Text>
      ) : null}
    </HStack>
  );
};
