import { HStack, NumberInput } from '@chakra-ui/react';
import { Slider } from '@platform/ui/Slider';
import { memo, useCallback, useMemo } from 'react';

type SliderNumberFieldProps = {
  ariaLabel: string;
  value: number;
  min: number;
  max: number;
  step: number;
  disabled?: boolean;
  onChange: (value: number) => void;
};

/**
 * A slider paired with its number box. Callers own Field messaging and debouncing; parameter rows use ScrubberField.
 */
export const SliderNumberField = memo(function SliderNumberField({
  ariaLabel,
  disabled,
  max,
  min,
  onChange,
  step,
  value,
}: SliderNumberFieldProps) {
  const sliderAriaLabel = useMemo(() => [ariaLabel], [ariaLabel]);
  // Clamp only the thumb; the box keeps showing a stored value beyond the bounds.
  const sliderValue = useMemo(() => [Math.min(max, Math.max(min, value))], [max, min, value]);
  const handleSliderChange = useCallback(
    ({ value: values }: { value: number[] }) => {
      const next = values[0];

      if (typeof next === 'number' && Number.isFinite(next)) {
        onChange(next);
      }
    },
    [onChange]
  );
  const handleNumberChange = useCallback(
    ({ valueAsNumber }: NumberInput.ValueChangeDetails) => {
      if (Number.isFinite(valueAsNumber)) {
        onChange(valueAsNumber);
      }
    },
    [onChange]
  );

  return (
    <HStack gap="2" w="full">
      <Slider
        aria-label={sliderAriaLabel}
        disabled={disabled}
        flex="1"
        max={max}
        min={min}
        minW="0"
        step={step}
        value={sliderValue}
        onValueChange={handleSliderChange}
      />
      <NumberInput.Root
        disabled={disabled}
        flexShrink="0"
        max={max}
        min={min}
        step={step}
        value={String(value)}
        w="20"
        onValueChange={handleNumberChange}
      >
        <NumberInput.Input aria-label={ariaLabel} />
      </NumberInput.Root>
    </HStack>
  );
});
