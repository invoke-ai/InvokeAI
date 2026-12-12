import { Box, Icon, Popover, Portal, Stack, Text, usePopover } from '@chakra-ui/react';
import { Button, INSET_BUTTON_PROPS, IconButton } from '@platform/ui/Button';
import { PopoverContent, PopoverTitle } from '@platform/ui/Popover';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { SearchSparklesIcon } from 'lucide-react';
import { useCallback, useId, useMemo, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { useGalleryUi, type GalleryModelInstallStep } from './GalleryUiContext';

const POSITIONING = { placement: 'bottom-end' } as const;
// The button is named by its own label, never by the popover.
type TriggerProps = Omit<ReturnType<ReturnType<typeof usePopover>['getTriggerProps']>, 'aria-labelledby'>;
// The theme's open fill skips `aria-disabled` controls, but this one opens its note while unavailable.
const BUTTON_CSS = { ...INSET_BUTTON_PROPS.css, '&[aria-expanded=true]': { bg: 'colorPalette.hoverTint/10' } };

/**
 * Switches the field to semantic search. While the index's model is missing it is unavailable but focusable, and
 * activating it opens a note on getting the model. One button serves both states, so a poll that flips them keeps focus.
 */
export const GallerySemanticSearchToggle = ({
  checked,
  missingModelName,
  onCheckedChange,
}: {
  checked: boolean;
  missingModelName: string | null;
  onCheckedChange: (checked: boolean) => void;
}) => {
  const { t } = useTranslation();
  const triggerIds = useTooltipTriggerIds();
  const reasonId = useId();
  const isUnavailable = missingModelName !== null;
  const [isNoteOpen, setIsNoteOpen] = useState(false);

  // The note belongs to the unavailable state: it closes, and stays closed, once the model arrives.
  if (!isUnavailable && isNoteOpen) {
    setIsNoteOpen(false);
  }

  const handleOpenChange = useCallback(({ open }: { open: boolean }) => setIsNoteOpen(open), []);
  const popover = usePopover({
    ids: triggerIds,
    onOpenChange: handleOpenChange,
    open: isUnavailable && isNoteOpen,
    positioning: POSITIONING,
  });
  const handleToggle = useCallback(() => onCheckedChange(!checked), [checked, onCheckedChange]);
  const reason = t('widgets.gallery.semanticSearchModelMissingTitle');
  const tooltip = useMemo(
    () =>
      isUnavailable ? (
        <Stack gap="0">
          <Text>{t('widgets.gallery.searchSemantically')}</Text>
          <Text color="fg.muted">{reason}</Text>
        </Stack>
      ) : checked ? (
        t('widgets.gallery.exitSemanticSearch')
      ) : (
        t('widgets.gallery.searchSemantically')
      ),
    [checked, isUnavailable, reason, t]
  );

  return (
    <Popover.RootProvider lazyMount unmountOnExit value={popover}>
      <Tooltip content={tooltip} ids={triggerIds}>
        <IconButton
          {...INSET_BUTTON_PROPS}
          aria-label={t('widgets.gallery.semanticSearchAriaLabel')}
          color={checked && !isUnavailable ? 'fg.warning' : 'fg.muted'}
          css={BUTTON_CSS}
          variant="ghost"
          {...(isUnavailable
            ? { ...(popover.getTriggerProps() as TriggerProps), 'aria-describedby': reasonId, 'aria-disabled': true }
            : { 'aria-pressed': checked, onClick: handleToggle })}
        >
          <Box display="inline-flex" position="relative">
            <Icon as={SearchSparklesIcon} boxSize="3.5" />
            {isUnavailable ? (
              <Box
                aria-hidden="true"
                bg="fg.warning"
                boxSize="1.5"
                insetEnd="-0.5"
                position="absolute"
                rounded="full"
                top="-0.5"
              />
            ) : null}
          </Box>
          {isUnavailable ? (
            <span hidden id={reasonId}>
              {reason}
            </span>
          ) : null}
        </IconButton>
      </Tooltip>
      {missingModelName === null ? null : (
        <Portal>
          <Popover.Positioner>
            <PopoverContent maxW="18rem" p="3">
              <SemanticSearchModelNote modelName={missingModelName} />
            </PopoverContent>
          </Popover.Positioner>
        </Portal>
      )}
    </Popover.RootProvider>
  );
};

/** Mounted only while the note is open, so the starter catalog loads on demand. */
const SemanticSearchModelNote = ({ modelName }: { modelName: string }) => {
  const { t } = useTranslation();
  const { ModelInstallStep } = useGalleryUi();
  const renderStep = useCallback(
    (step: GalleryModelInstallStep) =>
      step.kind === 'install' ? (
        <Button size="sm" variant="outline" onClick={step.open}>
          {t('widgets.gallery.semanticSearchOpenAddModels')}
        </Button>
      ) : (
        <Text color="fg.muted" fontSize="xs">
          {step.kind === 'installing'
            ? t('widgets.gallery.semanticSearchModelInstalling')
            : step.kind === 'manual'
              ? t('widgets.gallery.semanticSearchModelManual')
              : t('widgets.gallery.semanticSearchModelAskAdmin')}
        </Text>
      ),
    [t]
  );

  return (
    <Stack align="start" gap="2">
      <PopoverTitle>{t('widgets.gallery.semanticSearchModelMissingTitle')}</PopoverTitle>
      <Popover.Description color="fg.muted" fontSize="xs">
        {t('widgets.gallery.semanticSearchModelMissing', { model: modelName })}
      </Popover.Description>
      {ModelInstallStep ? <ModelInstallStep modelName={modelName}>{renderStep}</ModelInstallStep> : null}
    </Stack>
  );
};
