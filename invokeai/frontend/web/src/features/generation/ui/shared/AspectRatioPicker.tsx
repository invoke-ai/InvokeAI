/* oxlint-disable react-perf/jsx-no-new-function-as-prop, react-perf/jsx-no-new-object-as-prop, react-perf/jsx-no-jsx-as-prop */
import type {
  AspectRatioPreset,
  AspectRatioPresetDraft,
  AspectRatioPresetsPort,
  AspectRatioTerms,
} from '@features/generation/core/aspectRatioPresets';
import type { AspectRatioId } from '@features/generation/core/types';
import type { KeyboardEvent, ReactNode } from 'react';

import {
  Box,
  Grid,
  HStack,
  Icon,
  Input,
  Popover,
  Portal,
  Separator,
  Stack,
  Text,
  type TextProps,
  useFieldContext,
} from '@chakra-ui/react';
import {
  formatAspectRatio,
  formatAspectRatioTerms,
  getAspectRatioPresetRatio,
  getAspectRatioTerms,
  getAspectRatioTermsError,
  getLockedAspectRatioSettings,
  matchAspectRatio,
  MAX_ASPECT_RATIO_PRESET_LABEL_LENGTH,
  MAX_ASPECT_RATIO_PRESETS,
} from '@features/generation/core/aspectRatioPresets';
import { ASPECT_RATIO_MAP, ASPECT_RATIO_OPTIONS } from '@features/generation/core/settings';
import { Button, IconButton } from '@platform/ui/Button';
import { useFieldLabelId } from '@platform/ui/Field';
import {
  focusListRow,
  ListItem,
  ListItemEditForm,
  ListItemUndo,
  type PendingDeleteController,
  usePendingDeleteController,
  usePendingDeletes,
} from '@platform/ui/list/ListItem';
import { ListStack } from '@platform/ui/list/ListStack';
import { PopoverContent } from '@platform/ui/Popover';
import { Row } from '@platform/ui/Row';
import { Scrollable } from '@platform/ui/Scrollable';
import { ClippedTooltip, Tooltip } from '@platform/ui/Tooltip';
import { dropdownContent, dropdownGroupLabel, formControlInteraction } from '@theme/recipes';
import { ChevronDownIcon, LockIcon, LockOpenIcon, PlusIcon } from 'lucide-react';
import { useCallback, useId, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { useTranslation } from 'react-i18next';

import { AspectRatioPreview } from './AspectRatioPreview';

type ControlSize = 'md' | 'lg';

interface Size {
  width: number;
  height: number;
}

interface AspectRatioPickerCommonProps {
  disabled?: boolean;
  /** Shown on the trigger in place of the chosen ratio, e.g. the media that decides it while disabled. */
  valueText?: ReactNode;
}

export interface AspectRatioPickerFullProps extends AspectRatioPickerCommonProps {
  /** The live size: the Free thumbnail's shape and the Add ratio form's prefill. */
  currentSize: Size;
  /** The ratio the lock holds, or null while unlocked (Free). */
  lockedRatio: number | null;
  presets: AspectRatioPresetsPort;
  getSizeForRatio: (ratio: number) => Size;
  /** A ratio to lock, or null for Free. Not called for the ratio already chosen. */
  onChange: (ratio: number | null) => void;
}

/** The built-in ratio grid only: no Free and no saved ratios. */
export interface AspectRatioPickerFixedProps extends AspectRatioPickerCommonProps {
  currentSize?: never;
  lockedRatio: number;
  presets?: never;
  getSizeForRatio?: never;
  onChange: (ratio: number) => void;
}

export type AspectRatioPickerProps = AspectRatioPickerFullProps | AspectRatioPickerFixedProps;

type FormSubject = { mode: 'add' } | { mode: 'edit'; preset: AspectRatioPreset };

const POSITIONING = { placement: 'bottom-start' } as const;
const GRID_COLUMNS = 5;
// A literal of references, not a spread: a module-scope property read would make this barrel-exported module impure.
const TRIGGER_CSS = [formControlInteraction, { _expanded: { borderColor: 'accent.solid' } }];
const TILE_CSS = { flexDirection: 'column', gap: '0.5', justifyContent: 'center', px: '0.5', py: '1' } as const;

const formatSize = (size: Size): string => `${Math.round(size.width)}×${Math.round(size.height)}`;

const ClippedText = ({ children, ...props }: TextProps & { children: string }) => {
  const ref = useRef<HTMLParagraphElement>(null);
  const isClipped = useCallback(() => !!ref.current && ref.current.scrollWidth > ref.current.clientWidth, []);

  return (
    <ClippedTooltip content={children} isClipped={isClipped}>
      <Text ref={ref} as="span" minW="0" truncate {...props}>
        {children}
      </Text>
    </ClippedTooltip>
  );
};

/** No `0x10`/`1e1`, and no thousands separator: `1,000` reads as a decimal with too many places. */
const TERM_PATTERN = /^\d*(?:[.,](\d*))?$/;
/** The precision a term keeps: saved terms come back to the edit form at two decimals. */
const MAX_TERM_DECIMALS = 2;

type TermError = 'number' | 'decimals';

/** A typed term above 0, or why it is not one: blank, unreadable or 0 (`number`), or too precise (`decimals`). */
const readTerm = (value: string): number | TermError => {
  const trimmed = value.trim();
  const match = trimmed === '' ? null : TERM_PATTERN.exec(trimmed);
  const term = match ? Number(trimmed.replace(',', '.')) : Number.NaN;

  if (!match || !Number.isFinite(term) || term <= 0) {
    return 'number';
  }

  return (match[1]?.length ?? 0) > MAX_TERM_DECIMALS ? 'decimals' : term;
};

/** Puts the caret in the form's first field as it opens. */
const focusOnMount = (element: HTMLElement | null) => element?.focus();

const PresetForm = ({
  getSizeForRatio,
  initial,
  submitLabel,
  title,
  onCancel,
  onSubmit,
}: {
  getSizeForRatio: (ratio: number) => Size;
  initial: { label: string; terms: AspectRatioTerms };
  submitLabel: string;
  title: string;
  onCancel: () => void;
  onSubmit: (draft: AspectRatioPresetDraft) => void;
}) => {
  const { i18n, t } = useTranslation();
  const nameErrorId = useId();
  const termsErrorId = useId();
  const hintId = useId();
  const formatTerm = (term: number) =>
    new Intl.NumberFormat(i18n.resolvedLanguage, { maximumFractionDigits: 2, useGrouping: false }).format(term);
  const [label, setLabel] = useState(initial.label);
  const [width, setWidth] = useState(() => formatTerm(initial.terms.width));
  const [height, setHeight] = useState(() => formatTerm(initial.terms.height));
  // Errors wait for the first submit, then follow every edit.
  const [hasSubmitted, setHasSubmitted] = useState(false);
  const nameError = label.trim() === '' ? t('widgets.generate.aspectRatioNameRequired') : null;
  const widthTerm = readTerm(width);
  const heightTerm = readTerm(height);
  // Each term is checked on its own, so only the offending field is marked; the range is the pair's.
  const termsErrorKind =
    widthTerm === 'number' || heightTerm === 'number'
      ? 'number'
      : widthTerm === 'decimals' || heightTerm === 'decimals'
        ? 'decimals'
        : getAspectRatioTermsError(widthTerm, heightTerm);
  const termsError =
    termsErrorKind === 'decimals'
      ? t('widgets.generate.aspectRatioTermDecimals')
      : termsErrorKind === 'range'
        ? t('widgets.generate.aspectRatioOutOfRange')
        : termsErrorKind
          ? t('widgets.generate.aspectRatioTermsInvalid')
          : null;
  const previewRatio = termsErrorKind === null ? (widthTerm as number) / (heightTerm as number) : null;
  const showsTermsError = hasSubmitted && termsError !== null;
  // Marked only where the shown message applies: a term with another error waits until this one is fixed.
  const isTermInvalid = (term: number | TermError) =>
    showsTermsError && (term === termsErrorKind || termsErrorKind === 'range');
  const isWidthInvalid = isTermInvalid(widthTerm);
  const isHeightInvalid = isTermInvalid(heightTerm);
  const hintText =
    previewRatio === null
      ? ''
      : t('widgets.generate.aspectRatioWouldSetSize', { size: formatSize(getSizeForRatio(previewRatio)) });
  const describeTerm = (isInvalid: boolean) =>
    isInvalid ? termsErrorId : !showsTermsError && hintText ? hintId : undefined;

  const handleSubmit = (form: HTMLFormElement) => {
    setHasSubmitted(true);

    if (nameError || termsError) {
      const target = nameError
        ? '[data-field="name"]'
        : widthTerm === termsErrorKind || termsErrorKind === 'range'
          ? '[data-term="width"]'
          : '[data-term="height"]';

      form.querySelector<HTMLElement>(target)?.focus();
      return;
    }

    onSubmit({ height: heightTerm as number, label: label.trim(), width: widthTerm as number });
  };

  return (
    <ListItemEditForm label={title} submitLabel={submitLabel} onCancel={onCancel} onSubmit={handleSubmit}>
      <Stack gap="1">
        <HStack gap="2">
          {/* The row's leading mark, live: the ratio the terms make, blank while they make none. */}
          <AspectRatioPreview boxSize="5" ratio={previewRatio} />
          <Input
            ref={focusOnMount}
            aria-describedby={hasSubmitted && nameError ? nameErrorId : undefined}
            aria-invalid={(hasSubmitted && nameError !== null) || undefined}
            aria-label={t('widgets.generate.aspectRatioName')}
            autoComplete="off"
            data-field="name"
            maxLength={MAX_ASPECT_RATIO_PRESET_LABEL_LENGTH}
            placeholder={t('widgets.generate.aspectRatioName')}
            value={label}
            onChange={(event) => setLabel(event.currentTarget.value)}
          />
        </HStack>
        {hasSubmitted && nameError ? (
          <Text color="fg.error" fontSize="xs" id={nameErrorId} role="alert">
            {nameError}
          </Text>
        ) : null}
      </Stack>
      <Stack gap="1">
        <HStack alignItems="center" gap="1.5">
          <Input
            aria-describedby={describeTerm(isWidthInvalid)}
            aria-invalid={isWidthInvalid || undefined}
            aria-label={t('widgets.generate.aspectRatioWidthTerm')}
            data-term="width"
            flex="1"
            inputMode="decimal"
            minW="0"
            textAlign="end"
            value={width}
            onChange={(event) => setWidth(event.currentTarget.value)}
          />
          <Text aria-hidden color="fg.muted" fontSize="md">
            :
          </Text>
          <Input
            aria-describedby={describeTerm(isHeightInvalid)}
            aria-invalid={isHeightInvalid || undefined}
            aria-label={t('widgets.generate.aspectRatioHeightTerm')}
            data-term="height"
            flex="1"
            inputMode="decimal"
            minW="0"
            value={height}
            onChange={(event) => setHeight(event.currentTarget.value)}
          />
        </HStack>
        {showsTermsError ? (
          <Text color="fg.error" fontSize="xs" id={termsErrorId} role="alert">
            {termsError}
          </Text>
        ) : (
          // A blank line keeps its height while the terms make no ratio to describe, so errors never move the layout.
          <Text color="fg.muted" fontSize="xs" id={hintId} minH="1lh">
            {hintText}
          </Text>
        )}
      </Stack>
    </ListItemEditForm>
  );
};

const getRatioKey = (preset: AspectRatioPreset) => preset.id;

/** The account's saved ratios: chosen, edited in place, and deleted with an Undo, inside the open picker. */
const SavedRatios = ({
  currentPresetId,
  deleteController,
  getSizeForRatio,
  newTerms,
  presets,
  onChoose,
}: {
  currentPresetId: string | null;
  deleteController: PendingDeleteController<AspectRatioPreset>;
  getSizeForRatio: (ratio: number) => Size;
  /** The Add form's starting terms. */
  newTerms: AspectRatioTerms;
  presets: AspectRatioPresetsPort;
  onChoose: (preset: AspectRatioPreset) => void;
}) => {
  const { i18n, t } = useTranslation();
  const [form, setForm] = useState<FormSubject | null>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const addRef = useRef<HTMLButtonElement>(null);
  const deletes = usePendingDeletes(deleteController, { commit: (preset) => presets.remove(preset.id) });
  // A pending delete frees its place: adding then commits it first.
  const isFull = presets.isFull && !presets.presets.some((preset) => deletes.status(preset.id));
  const yourRatios = t('widgets.generate.aspectRatioYourRatios');

  /** Back to the list, focus on the row the form was for (else Add ratio): the row mounts in the same commit. */
  const closeForm = (rowKey: string | null) => {
    flushSync(() => setForm(null));

    if (rowKey === null || !focusListRow(listRef.current, rowKey)) {
      addRef.current?.focus();
    }
  };

  const submit = (subject: FormSubject, draft: AspectRatioPresetDraft) => {
    if (subject.mode === 'edit') {
      presets.update(subject.preset.id, draft);
      closeForm(subject.preset.id);
      return;
    }

    if (presets.isFull) {
      deleteController.flush();
    }

    // A full list saves nothing; focus goes to its last row instead.
    closeForm(presets.save(draft)?.id ?? presets.presets.at(-1)?.id ?? null);
  };

  const formFor = (subject: FormSubject) => (
    <PresetForm
      key={subject.mode === 'edit' ? subject.preset.id : 'add'}
      getSizeForRatio={getSizeForRatio}
      initial={
        subject.mode === 'edit'
          ? { label: subject.preset.label, terms: subject.preset }
          : { label: '', terms: newTerms }
      }
      submitLabel={subject.mode === 'edit' ? t('common.save') : t('common.add')}
      title={subject.mode === 'edit' ? t('widgets.generate.aspectRatioEdit') : t('widgets.generate.aspectRatioAdd')}
      onCancel={() => closeForm(subject.mode === 'edit' ? subject.preset.id : null)}
      onSubmit={(draft) => submit(subject, draft)}
    />
  );

  const rows = presets.presets.map((preset) => {
    if (form?.mode === 'edit' && form.preset.id === preset.id) {
      return formFor(form);
    }

    const status = deletes.status(preset.id);

    if (status) {
      return (
        <ListItemUndo
          key={preset.id}
          deletes={deletes}
          density="compact"
          itemKey={preset.id}
          leading={<AspectRatioPreview boxSize="4" ratio={getAspectRatioPresetRatio(preset)} />}
          title={preset.label}
        />
      );
    }

    const ratioText = formatAspectRatioTerms(preset, i18n.resolvedLanguage);
    const sizeText = formatSize(getSizeForRatio(getAspectRatioPresetRatio(preset)));

    return (
      <ListItem
        key={preset.id}
        density="compact"
        isActive={preset.id === currentPresetId}
        itemKey={preset.id}
        leading={<AspectRatioPreview boxSize="4" ratio={getAspectRatioPresetRatio(preset)} />}
        marksActive
        meta={ratioText}
        pressLabel={t('widgets.generate.aspectRatioPresetOption', {
          name: preset.label,
          ratio: ratioText,
          size: sizeText,
        })}
        title={preset.label}
        onDelete={(row) => deletes.remove(preset, row)}
        onEdit={() => setForm({ mode: 'edit', preset })}
        onPress={() => onChoose(preset)}
      />
    );
  });

  return (
    <>
      <HStack justifyContent="space-between">
        <GroupLabel>{yourRatios}</GroupLabel>
        {isFull ? null : (
          <Button ref={addRef} size="sm" variant="ghost" onClick={() => setForm({ mode: 'add' })}>
            <PlusIcon />
            {t('widgets.generate.aspectRatioAdd')}
          </Button>
        )}
      </HStack>
      {rows.length === 0 && form?.mode !== 'add' ? (
        <Text color="fg.subtle" fontSize="sm" pb="1" px="2">
          {t('widgets.generate.aspectRatioYourRatiosEmpty')}
        </Text>
      ) : (
        <Scrollable maxH="12rem">
          <Box ref={listRef}>
            <ListStack label={yourRatios}>
              {form?.mode === 'add' ? formFor(form) : null}
              {rows}
            </ListStack>
          </Box>
        </Scrollable>
      )}
      {isFull ? (
        <Text color="fg.subtle" fontSize="sm" pb="1" px="2">
          {t('widgets.generate.aspectRatioListFull', { count: MAX_ASPECT_RATIO_PRESETS })}
        </Text>
      ) : null}
    </>
  );
};

const GroupLabel = ({ children, id }: { children: ReactNode; id?: string }) => (
  <Text css={dropdownGroupLabel} id={id} px="2">
    {children}
  </Text>
);

/** Choosing applies at once and closes; callers own what a ratio does to the size. */
export const AspectRatioPicker = (props: AspectRatioPickerProps) => {
  const { disabled, lockedRatio, valueText: valueTextOverride } = props;
  // Like Select, an enclosing Field's label names the trigger and its disabled state applies; else a hidden label does.
  const field = useFieldContext();
  const fieldLabelId = useFieldLabelId();
  const full = props.presets ? props : null;
  const savedPresets = full?.presets.presets ?? [];
  const { i18n, t } = useTranslation();
  const locale = i18n.resolvedLanguage;
  const [isOpen, setIsOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const hiddenLabelId = useId();
  const labelId = fieldLabelId ?? hiddenLabelId;
  const valueId = useId();
  const builtInsId = useId();
  const tileRefs = useRef<(HTMLButtonElement | null)[]>([]);
  // Outlives the popover, so a delete keeps its Undo window after the picker closes.
  const ratioDeletes = usePendingDeleteController({ getKey: getRatioKey });

  const currentRatio = full
    ? full.currentSize.height > 0
      ? full.currentSize.width / full.currentSize.height
      : 1
    : (lockedRatio ?? 1);
  const match = lockedRatio === null ? null : matchAspectRatio(lockedRatio, savedPresets);
  const builtIns = ASPECT_RATIO_OPTIONS.filter((id) => full || id !== 'Free').map((id) => ({
    id,
    ratio: id === 'Free' ? null : ASPECT_RATIO_MAP[id].ratio,
  }));
  // The built-in equal to the locked ratio is current even while a saved ratio names it, so choosing either closes.
  const lockedBuiltInId = lockedRatio === null ? 'Free' : getLockedAspectRatioSettings(lockedRatio).aspectRatioId;
  const currentTileIndex =
    lockedRatio === null
      ? 0
      : lockedBuiltInId === 'Free'
        ? -1
        : builtIns.findIndex((tile) => tile.id === lockedBuiltInId);
  const currentPresetId = match?.kind === 'preset' ? match.preset.id : null;
  const [focusedTile, setFocusedTile] = useState(Math.max(currentTileIndex, 0));

  const formatPresetRatio = (preset: AspectRatioTerms) => formatAspectRatioTerms(preset, locale);
  const freeLabel = t('widgets.generate.aspectRatioFree');
  const tileLabel = (id: AspectRatioId) => (id === 'Free' ? freeLabel : id);

  const valueText =
    match?.kind === 'preset' ? (
      <>
        <ClippedText>{match.preset.label}</ClippedText>{' '}
        <Text as="span" color="fg.muted" flexShrink={0}>
          {formatPresetRatio(match.preset)}
        </Text>
      </>
    ) : (
      <Text as="span" minW="0" truncate>
        {match?.kind === 'builtin'
          ? match.id
          : lockedRatio !== null
            ? formatAspectRatio(lockedRatio, locale)
            : freeLabel}
      </Text>
    );

  const handleOpenChange = ({ open }: { open: boolean }) => {
    setIsOpen(open);

    if (open) {
      setFocusedTile(Math.max(currentTileIndex, 0));
    }
  };

  const choose = (ratio: number | null, isCurrent: boolean) => {
    if (!isCurrent) {
      // Only Free is null, and the built-ins-only grid has no Free tile.
      (props.onChange as (ratio: number | null) => void)(ratio);
    }

    setIsOpen(false);
  };

  const handleTileKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const last = builtIns.length - 1;
    const moves: Record<string, number> = {
      ArrowDown: Math.min(focusedTile + GRID_COLUMNS, last),
      ArrowLeft: Math.max(focusedTile - 1, 0),
      ArrowRight: Math.min(focusedTile + 1, last),
      ArrowUp: Math.max(focusedTile - GRID_COLUMNS, 0),
      End: last,
      Home: 0,
    };
    const next = moves[event.key];

    if (next === undefined) {
      return;
    }

    event.preventDefault();
    setFocusedTile(next);
    tileRefs.current[next]?.focus();
  };

  // The current saved ratio, else the current tile, else the first tile.
  const getInitialFocus = () =>
    containerRef.current?.querySelector<HTMLElement>('[data-list-primary][aria-current="true"]') ??
    containerRef.current?.querySelector<HTMLElement>('[data-picker-current]') ??
    tileRefs.current[0] ??
    null;

  return (
    <Popover.Root
      // The field label's `for` points at its control, so the trigger takes that id.
      ids={fieldLabelId && field ? { trigger: field.ids.control } : undefined}
      initialFocusEl={getInitialFocus}
      lazyMount
      open={isOpen}
      positioning={POSITIONING}
      unmountOnExit
      onOpenChange={handleOpenChange}
    >
      {fieldLabelId ? null : (
        <Text hidden id={hiddenLabelId}>
          {t('widgets.generate.aspectRatio')}
        </Text>
      )}
      <Popover.Trigger asChild>
        <Button
          aria-labelledby={`${labelId} ${valueId}`}
          css={TRIGGER_CSS}
          disabled={disabled || field?.disabled}
          flex="1"
          justifyContent="space-between"
          minW="0"
          px="2"
          variant="outline"
          w="full"
        >
          <HStack as="span" gap="2" id={valueId} minW="0">
            {valueTextOverride ?? (
              <>
                <AspectRatioPreview boxSize="5" ratio={lockedRatio ?? currentRatio} />
                {valueText}
              </>
            )}
          </HStack>
          <Icon as={ChevronDownIcon} aria-hidden boxSize="3" color="fg.muted" flexShrink={0} />
        </Button>
      </Popover.Trigger>
      <Portal>
        <Popover.Positioner>
          <PopoverContent
            ref={containerRef}
            aria-labelledby={labelId}
            css={dropdownContent}
            maxW="calc(100vw - 1rem)"
            p="0"
            showArrow={false}
            w="21.5rem"
          >
            <Popover.Body p="1">
              <Stack gap="1">
                <GroupLabel id={builtInsId}>{t('widgets.generate.aspectRatioBuiltIns')}</GroupLabel>
                <Grid
                  aria-labelledby={builtInsId}
                  gap="0.5"
                  role="radiogroup"
                  templateColumns={`repeat(${GRID_COLUMNS}, minmax(0, 1fr))`}
                  onKeyDown={handleTileKeyDown}
                >
                  {builtIns.map((tile, index) => {
                    const isCurrent = index === currentTileIndex;

                    return (
                      <Row key={tile.id} active={isCurrent ? 'active' : 'none'} asChild css={TILE_CSS}>
                        <button
                          ref={(element) => {
                            tileRefs.current[index] = element;
                          }}
                          aria-checked={isCurrent}
                          data-picker-current={isCurrent || undefined}
                          // Arrows move focus without choosing; Enter or Space chooses and closes.
                          role="radio"
                          tabIndex={index === focusedTile ? 0 : -1}
                          type="button"
                          onClick={() => choose(tile.ratio, isCurrent)}
                          onFocus={() => setFocusedTile(index)}
                        >
                          <AspectRatioPreview boxSize="6" ratio={tile.ratio ?? currentRatio} />
                          <Text
                            as="span"
                            color={isCurrent ? 'fg' : 'fg.muted'}
                            fontSize="xs"
                            fontVariantNumeric="tabular-nums"
                            fontWeight={isCurrent ? '600' : undefined}
                          >
                            {tileLabel(tile.id)}
                          </Text>
                        </button>
                      </Row>
                    );
                  })}
                </Grid>
                {full ? (
                  <>
                    <Separator borderColor="border.subtle" mx="-1" />
                    <SavedRatios
                      currentPresetId={currentPresetId}
                      deleteController={ratioDeletes}
                      getSizeForRatio={full.getSizeForRatio}
                      // A new ratio starts from the locked ratio (a snapped size is only close to it), else the size's.
                      newTerms={getAspectRatioTerms(lockedRatio ?? currentRatio)}
                      presets={full.presets}
                      onChoose={(preset) => choose(getAspectRatioPresetRatio(preset), preset.id === currentPresetId)}
                    />
                  </>
                ) : null}
              </Stack>
            </Popover.Body>
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};

export interface AspectRatioLockButtonProps {
  isLocked: boolean;
  /** `solid` where accent lines run into the button, so the two read as one shape. */
  lockedVariant?: 'solid' | 'subtle';
  size?: 'sm' | ControlSize;
  onToggle: () => void;
}

/** Companion lock for {@link AspectRatioPicker}: a labelled icon button, not a bare dot. */
export const AspectRatioLockButton = ({
  isLocked,
  lockedVariant = 'subtle',
  size = 'md',
  onToggle,
}: AspectRatioLockButtonProps) => {
  const { t } = useTranslation();
  const label = isLocked ? t('widgets.generate.unlockAspectRatio') : t('widgets.generate.lockAspectRatio');

  return (
    <Tooltip content={label}>
      <IconButton aria-label={label} size={size} variant={isLocked ? lockedVariant : 'outline'} onClick={onToggle}>
        {isLocked ? <LockIcon /> : <LockOpenIcon />}
      </IconButton>
    </Tooltip>
  );
};
