/* eslint-disable react-perf/jsx-no-new-function-as-prop */
import { Checkbox, HStack, Text, VisuallyHidden } from '@chakra-ui/react';
import { Tooltip } from '@platform/ui';
import { useId } from 'react';
import { useTranslation } from 'react-i18next';

/**
 * Choices applied to the next install from a source. FP8 storage is an opt-in only: identification already turns it on
 * for checkpoints whose weights are stored in FP8, so leaving the box unticked never turns that off.
 */
export const InstallOptions = ({
  fp8Storage,
  inplace,
  inplaceLockedIn = null,
  onSetFp8Storage,
  onSetInplace,
}: {
  fp8Storage: boolean;
  /** Omitted, with its setter, for sources that cannot be installed in place (URLs, repos). */
  inplace?: boolean;
  /** The models folder the sources are in, which always installs in place: shown on and disabled, with the reason. */
  inplaceLockedIn?: string | null;
  onSetFp8Storage: (fp8Storage: boolean) => void;
  onSetInplace?: (inplace: boolean) => void;
}) => {
  const { t } = useTranslation();
  const showInplace = inplace !== undefined && onSetInplace !== undefined;
  const inplaceLocked = inplaceLockedIn !== null;
  // A tooltip describes its trigger, the label; the focusable FP8 input needs the same text to be announced.
  const fp8StorageDescriptionId = useId();
  const inplaceLockedDescriptionId = useId();

  return (
    <HStack columnGap="3" flexWrap="wrap" minW="0" rowGap="1">
      {showInplace ? (
        <Checkbox.Root
          checked={inplace || inplaceLocked}
          colorPalette="accent"
          disabled={inplaceLocked}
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
          size="sm"
          onCheckedChange={(event) => onSetFp8Storage(event.checked === true)}
        >
          <Checkbox.HiddenInput aria-describedby={fp8StorageDescriptionId} />
          <Checkbox.Control />
          <Checkbox.Label fontSize="xs">{t('models.installFp8Storage')}</Checkbox.Label>
        </Checkbox.Root>
      </Tooltip>
      <VisuallyHidden id={fp8StorageDescriptionId}>{t('models.installFp8StorageTooltip')}</VisuallyHidden>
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
