import type { QuantizedCopyChoice, QuantizedCopyWeightStorage } from '@features/models/data/api';
import type { ChangeEvent, ComponentProps, FormEvent } from 'react';

import { Alert, Input, Portal, RadioGroup, Stack, Text } from '@chakra-ui/react';
import { Button, CloseButton, Field } from '@platform/ui';
import { Dialog } from '@platform/ui/Dialog';
import { useCallback, useId, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

export const SaveQuantizedCopyDialog = ({
  error,
  finalFocusEl,
  isLoading,
  isOpen,
  isPostPending,
  isPostUncertain,
  isSaving,
  name,
  onClose,
  onNameChange,
  onReloadOptions,
  onSave,
  onStorageChange,
  options,
  storage,
  validationToken,
}: {
  error: string | null;
  finalFocusEl: () => HTMLElement | null;
  isLoading: boolean;
  isOpen: boolean;
  isPostPending: boolean;
  isPostUncertain: boolean;
  isSaving: boolean;
  name: string;
  onClose: () => void;
  onNameChange: (name: string) => void;
  onReloadOptions: () => void;
  onSave: () => void;
  onStorageChange: (storage: QuantizedCopyWeightStorage) => void;
  options: readonly QuantizedCopyChoice[] | null;
  storage: QuantizedCopyWeightStorage | null;
  validationToken: number;
}) => {
  const { t } = useTranslation();
  const idPrefix = useId();
  const [submittedToken, setSubmittedToken] = useState<number | null>(null);
  const nameError =
    submittedToken === validationToken && name.trim().length === 0 ? t('models.quantizedCopyNameRequired') : undefined;
  const availableOptions = useMemo(() => options?.filter((option) => option.available) ?? [], [options]);
  const handleOpenChange = useCallback(
    (event: { open: boolean }) => {
      if (!event.open) {
        setSubmittedToken(null);
        onClose();
      }
    },
    [onClose]
  );
  const handleClose = useCallback(() => {
    setSubmittedToken(null);
    onClose();
  }, [onClose]);
  const handleSubmit = useCallback(
    (event: FormEvent<HTMLFormElement>) => {
      event.preventDefault();
      setSubmittedToken(validationToken);

      if (
        !isPostPending &&
        !isPostUncertain &&
        name.trim().length > 0 &&
        availableOptions.some((option) => option.weight_storage === storage)
      ) {
        onSave();
      }
    },
    [availableOptions, isPostPending, isPostUncertain, name, onSave, storage, validationToken]
  );
  const handleNameChange = useCallback(
    (event: ChangeEvent<HTMLInputElement>) => {
      setSubmittedToken(null);
      onNameChange(event.currentTarget.value);
    },
    [onNameChange]
  );
  const handleStorageChange = useCallback<NonNullable<ComponentProps<typeof RadioGroup.Root>['onValueChange']>>(
    (event) => {
      const choice = options?.find((option) => option.available && option.weight_storage === event.value);

      if (choice) {
        onStorageChange(choice.weight_storage);
      }
    },
    [onStorageChange, options]
  );

  return (
    <Dialog.Root finalFocusEl={finalFocusEl} open={isOpen} size="md" onOpenChange={handleOpenChange}>
      <Portal>
        <Dialog.Backdrop />
        <Dialog.Positioner>
          <Dialog.Content>
            <Dialog.Header borderBottomWidth="1px" borderColor="border.subtle">
              <Stack gap="0.5">
                <Dialog.Title>{t('models.saveQuantizedCopy')}</Dialog.Title>
                <Dialog.Description color="fg">{t('models.quantizedCopyDescription')}</Dialog.Description>
              </Stack>
            </Dialog.Header>
            <form onSubmit={handleSubmit}>
              <Dialog.Body>
                <Stack gap="4">
                  {isPostPending ? (
                    <Alert.Root role="status" status={isPostUncertain ? 'warning' : 'info'} variant="surface">
                      <Alert.Indicator />
                      <Alert.Content>
                        <Alert.Description>
                          {t(
                            isPostUncertain
                              ? 'models.quantizedCopyRequestUncertain'
                              : 'models.quantizedCopyRequestPending'
                          )}
                        </Alert.Description>
                      </Alert.Content>
                    </Alert.Root>
                  ) : null}
                  {options === null ? (
                    <Stack gap="2">
                      {isLoading ? (
                        <Text color="fg" fontSize="sm">
                          {t('common.loading')}
                        </Text>
                      ) : error ? (
                        <Alert.Root role="alert" status="error" variant="surface">
                          <Alert.Indicator />
                          <Alert.Content>
                            <Alert.Description>{error}</Alert.Description>
                          </Alert.Content>
                        </Alert.Root>
                      ) : null}
                      {!isLoading && error ? (
                        <Button alignSelf="start" size="sm" type="button" variant="outline" onClick={onReloadOptions}>
                          {t('common.retry')}
                        </Button>
                      ) : null}
                    </Stack>
                  ) : (
                    <>
                      {error ? (
                        <Alert.Root role="alert" status={isPostUncertain ? 'warning' : 'error'} variant="surface">
                          <Alert.Indicator />
                          <Alert.Content>
                            <Alert.Description>{error}</Alert.Description>
                          </Alert.Content>
                        </Alert.Root>
                      ) : null}
                      <Field error={nameError} label={t('models.quantizedCopyName')}>
                        <Input
                          aria-invalid={nameError ? true : undefined}
                          aria-required="true"
                          autoComplete="off"
                          disabled={isPostPending}
                          value={name}
                          onChange={handleNameChange}
                        />
                      </Field>
                      <Stack gap="2">
                        <Text fontSize="sm" fontWeight="600">
                          {t('models.quantizedCopyFormat')}
                        </Text>
                        {availableOptions.length === 0 ? (
                          <Text color="fg" fontSize="sm">
                            {t('models.quantizedCopyNoFormats')}
                          </Text>
                        ) : null}
                        <RadioGroup.Root
                          aria-label={t('models.quantizedCopyFormat')}
                          disabled={isPostPending}
                          value={storage ?? ''}
                          onValueChange={handleStorageChange}
                        >
                          <Stack gap="2">
                            {options.map((option) => {
                              const reason = option.available
                                ? null
                                : (option.reason ?? t('models.quantizedCopyFormatUnavailable'));
                              const reasonId = `${idPrefix}-${option.weight_storage}-reason`;

                              return (
                                <RadioGroup.Item
                                  key={option.weight_storage}
                                  alignItems="start"
                                  disabled={!option.available}
                                  value={option.weight_storage}
                                >
                                  <RadioGroup.ItemHiddenInput aria-describedby={reason ? reasonId : undefined} />
                                  <RadioGroup.ItemIndicator mt="0.5" />
                                  <Stack gap="0">
                                    <RadioGroup.ItemText>
                                      {t(`models.weightStorageOption.${option.weight_storage}`)}
                                    </RadioGroup.ItemText>
                                    {reason ? (
                                      <Text color="fg" fontSize="xs">
                                        <span id={reasonId}>{reason}</span>
                                      </Text>
                                    ) : null}
                                  </Stack>
                                </RadioGroup.Item>
                              );
                            })}
                          </Stack>
                        </RadioGroup.Root>
                      </Stack>
                    </>
                  )}
                </Stack>
              </Dialog.Body>
              <Dialog.Footer>
                <Button color="fg" type="button" variant="ghost" onClick={handleClose}>
                  {t(isPostPending || isPostUncertain ? 'models.closeQuantizedCopy' : 'common.cancel')}
                </Button>
                {options !== null ? (
                  <Button
                    disabled={
                      isLoading || isPostPending || isPostUncertain || isSaving || availableOptions.length === 0
                    }
                    loading={isSaving}
                    type="submit"
                    variant="solid"
                  >
                    {t('models.saveQuantizedCopy')}
                  </Button>
                ) : null}
              </Dialog.Footer>
            </form>
            <Dialog.CloseTrigger asChild>
              <CloseButton />
            </Dialog.CloseTrigger>
          </Dialog.Content>
        </Dialog.Positioner>
      </Portal>
    </Dialog.Root>
  );
};
