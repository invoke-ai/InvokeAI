import type { FeatureHintId } from '@platform/ui/hints';
import type { ReactNode } from 'react';

import {
  chakra,
  Field as ChakraField,
  HStack,
  Stack,
  Text,
  useFieldContext,
  useRecipe,
  type StackProps,
} from '@chakra-ui/react';
import { FEATURE_HINT_FIELD_PROPS, FeatureHint } from '@platform/ui/hints';
import { fieldLabelRecipe } from '@theme/recipes';
import { createContext, useContext, useMemo } from 'react';

// Field context carries a label id whether or not a label renders; raw `Field.Root` hosts render none.
const RenderedLabelIdContext = createContext<string | null>(null);

const RenderedLabelIdProvider = ({ children }: { children: ReactNode }) => {
  const field = useFieldContext();

  return <RenderedLabelIdContext value={field?.ids.label ?? null}>{children}</RenderedLabelIdContext>;
};

/** For custom controls that reference the label; an inside Field renders none (see `useInsideFieldLabel`). */
export const useFieldLabelId = (): string | null => {
  const field = useFieldContext();
  const labelId = useContext(RenderedLabelIdContext);

  return field && field.ids.label === labelId ? labelId : null;
};

export interface InsideFieldLabel {
  id: string;
  text: string;
  hint?: FeatureHintId;
}

const InsideLabelContext = createContext<InsideFieldLabel | null>(null);

const InsideLabelProvider = ({
  children,
  hint,
  text,
}: {
  children: ReactNode;
  hint: FeatureHintId | undefined;
  text: string;
}) => {
  const labelId = useFieldContext()?.ids.label;
  const value = useMemo(() => (labelId ? { hint, id: labelId, text } : null), [hint, labelId, text]);

  return <InsideLabelContext value={value}>{children}</InsideLabelContext>;
};

/** Null when the field shows its label outside, or for a raw `Field.Root` nested in an inside Field. */
export const useInsideFieldLabel = (): InsideFieldLabel | null => {
  const field = useFieldContext();
  const label = useContext(InsideLabelContext);

  return field && label && field.ids.label === label.id ? label : null;
};

/** Inset from a control's inner edge, as ScrubberField's label is, so stacked inside labels start at one x. */
export const INSIDE_LABEL_INSET = '3';

const INSIDE_LABEL_CSS = {
  ...fieldLabelRecipe.base,
  alignItems: 'center',
  display: 'flex',
  flexShrink: 0,
  // The value gives way first; only a label longer than half the box truncates.
  maxW: '50%',
  minW: '0',
} as const;

// The text truncates inside the label, so a hint after it stays at the visible end and unclipped.
const INSIDE_LABEL_TEXT_CSS = {
  minW: '0',
  overflow: 'hidden',
  textOverflow: 'ellipsis',
  whiteSpace: 'nowrap',
} as const;

/** A span in a trigger button (a `<label>` may not sit in a button); beside an input, a native label via `htmlFor`. */
export const FieldInsideLabel = ({ htmlFor, label }: { htmlFor?: string; label: InsideFieldLabel }) => {
  const truncated = <chakra.span css={INSIDE_LABEL_TEXT_CSS}>{label.text}</chakra.span>;
  const text = label.hint ? <FeatureHint hint={label.hint}>{truncated}</FeatureHint> : truncated;

  return htmlFor ? (
    <chakra.label css={INSIDE_LABEL_CSS} htmlFor={htmlFor} id={label.id}>
      {text}
    </chakra.label>
  ) : (
    <chakra.span css={INSIDE_LABEL_CSS} id={label.id}>
      {text}
    </chakra.span>
  );
};

export const FieldLabel = ({ children }: { children: ReactNode }) => {
  const recipe = useRecipe({ recipe: fieldLabelRecipe });

  return (
    <Text as="span" css={recipe()}>
      {children}
    </Text>
  );
};

interface FieldBaseProps extends Omit<StackProps, 'disabled' | 'id' | 'readOnly' | 'required' | 'title'> {
  id?: string;
  label: string;
  disabled?: boolean;
  invalid?: boolean;
  readOnly?: boolean;
  required?: boolean;
  error?: string | null;
  helpText?: string;
  hint?: FeatureHintId;
  children: ReactNode;
}

export type FieldProps = FieldBaseProps &
  (
    | {
        labelPlacement?: 'outside';
        labelEnd?: ReactNode;
        orientation?: 'horizontal' | 'vertical';
      }
    | {
        /** Only Select, Combobox and ModelSelect render it; any other child is left without an accessible name. */
        labelPlacement: 'inside';
        labelEnd?: never;
        orientation?: never;
      }
  );

export const Field = ({
  children,
  disabled,
  error,
  helpText,
  hint,
  id,
  invalid,
  label,
  labelEnd,
  labelPlacement = 'outside',
  orientation = 'vertical',
  readOnly,
  required,
  ...rest
}: FieldProps) => {
  const recipe = useRecipe({ recipe: fieldLabelRecipe });
  const isHorizontal = orientation === 'horizontal';
  const isInvalid = invalid ?? Boolean(error);
  const hintFieldProps = hint ? FEATURE_HINT_FIELD_PROPS : undefined;
  const ids = useMemo(
    () =>
      id
        ? {
            errorText: `${id}-error`,
            helperText: `${id}-help`,
            label: `${id}-label`,
          }
        : undefined,
    [id]
  );
  const message = error ? (
    <ChakraField.ErrorText color="fg.error" fontSize="xs" role="alert">
      {error}
    </ChakraField.ErrorText>
  ) : helpText ? (
    <ChakraField.HelperText color="fg.muted" fontSize="xs">
      {helpText}
    </ChakraField.HelperText>
  ) : null;

  if (labelPlacement === 'inside') {
    return (
      <ChakraField.Root
        asChild
        disabled={disabled}
        id={id}
        ids={ids}
        invalid={isInvalid}
        readOnly={readOnly}
        required={required}
        unstyled
      >
        <Stack flex="1" gap="1" minW="0" {...hintFieldProps} {...rest}>
          <InsideLabelProvider hint={hint} text={label}>
            {children}
          </InsideLabelProvider>
          {message}
        </Stack>
      </ChakraField.Root>
    );
  }

  const labelContent = (
    <ChakraField.Label css={recipe()}>
      {hint ? <FeatureHint hint={hint}>{label}</FeatureHint> : label}
    </ChakraField.Label>
  );

  // Controls beside the label, even in a popover, would take the field's control id and find its control as their own.
  const labelEndContent = labelEnd ? <ChakraField.Item value="label-end">{labelEnd}</ChakraField.Item> : null;

  if (!isHorizontal) {
    return (
      <ChakraField.Root
        asChild
        disabled={disabled}
        id={id}
        ids={ids}
        invalid={isInvalid}
        readOnly={readOnly}
        required={required}
        unstyled
      >
        <Stack flex="1" gap="1.5" minW="0" {...hintFieldProps} {...rest}>
          <HStack align="center" justify="space-between" minW="0">
            {labelContent}
            {labelEndContent}
          </HStack>
          <RenderedLabelIdProvider>{children}</RenderedLabelIdProvider>
          {message}
        </Stack>
      </ChakraField.Root>
    );
  }

  return (
    <ChakraField.Root
      asChild
      disabled={disabled}
      id={id}
      ids={ids}
      invalid={isInvalid}
      readOnly={readOnly}
      required={required}
      unstyled
    >
      <Stack align="flex-start" direction="row" flex="1" gap="1.5" minW="0" {...hintFieldProps} {...rest}>
        <HStack align="center" flexShrink="0" justify="space-between" minH="8" minW="0">
          {labelContent}
          {labelEndContent}
        </HStack>
        <Stack flex="1" gap="1.5" minW="0" w="full">
          <RenderedLabelIdProvider>{children}</RenderedLabelIdProvider>
          {message}
        </Stack>
      </Stack>
    </ChakraField.Root>
  );
};
