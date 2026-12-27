import type { DynamicPromptsSeedBehaviour } from '@features/generation/core/dynamicPrompts';
import type { SeedInputPatch } from '@platform/ui/SeedInput';
import type { ReactNode } from 'react';

import { Box, Flex, HStack, Icon, Stack, Text } from '@chakra-ui/react';
import { getIdenticalIterationCount, planSeedSubmission, type SeedMode } from '@platform/core/seed';
import { Button } from '@platform/ui/Button';
import { Field } from '@platform/ui/Field';
import { SeedInput } from '@platform/ui/SeedInput';
import { TriangleAlertIcon } from 'lucide-react';
import { useCallback, useRef } from 'react';
import { useTranslation } from 'react-i18next';

export interface SeedFieldProps {
  label: string;
  /** Validation error for the entered seed; shown only while the seed is in use. */
  error?: string | null;
  seed: number;
  seedMode: SeedMode;
  /** Iterations the next submission runs, which sizes the stepping-mode preview. */
  batchCount: number;
  /** Concrete prompts the next submission carries; one unless dynamic prompts expand it. */
  promptCount?: number;
  seedBehaviour?: DynamicPromptsSeedBehaviour;
  onCommit: (patch: SeedInputPatch) => void;
  /** Rows under the input, such as recent seeds. */
  children?: ReactNode;
}

/**
 * The labelled seed row of Generate-shaped widgets, its sequence sized by the widget's own batch. A fixed seed over
 * several iterations is allowed but said, with the switch to Increment that varies it.
 */
export const SeedField = ({
  batchCount,
  children,
  error,
  label,
  onCommit,
  promptCount = 1,
  seed,
  seedBehaviour = 'per-iteration',
  seedMode,
}: SeedFieldProps) => {
  const { t } = useTranslation();
  const rowRef = useRef<HTMLDivElement>(null);
  const isRandom = seedMode === 'random';
  const plan =
    seedMode === 'increment' || seedMode === 'decrement'
      ? planSeedSubmission({ batchCount, promptCount, seedBehaviour, seedMode, startSeed: seed })
      : null;
  const identicalIterations = getIdenticalIterationCount({ batchCount, seedMode });
  const switchToIncrement = useCallback(() => {
    onCommit({ seedMode: 'increment' });
    // The button goes with the warning; the seed it now steps from takes focus.
    rowRef.current?.querySelector('input')?.focus();
  }, [onCommit]);

  return (
    <Field error={isRandom ? undefined : error} hint="seed" label={label}>
      <Stack ref={rowRef} gap="1" w="full">
        <SeedInput ariaLabel={label} plan={plan} seed={seed} seedMode={seedMode} onCommit={onCommit} />
        <Box aria-live="polite" role="status">
          {identicalIterations > 0 ? (
            <Flex alignItems="flex-start" columnGap="1.5" flexWrap="wrap" rowGap="1">
              <HStack alignItems="flex-start" flex="1 1 12rem" gap="1.5" minW="0">
                <Icon as={TriangleAlertIcon} boxSize="3" color="fg.warning" flexShrink={0} mt="px" />
                <Text color="fg.warning" flex="1" fontSize="xs" minW="0" textWrap="pretty">
                  {t('common.seedIdenticalIterations', { count: identicalIterations })}
                </Text>
              </HStack>
              <Button ms="auto" size="xs" variant="outline" onClick={switchToIncrement}>
                {t('common.seedUseIncrement')}
              </Button>
            </Flex>
          ) : null}
        </Box>
        {children}
      </Stack>
    </Field>
  );
};

/**
 * A section title's badge while the seed field will repeat its result, so a folded section still says so; null when it
 * will not. `seedMode` is null when the model reads no seed.
 */
export const useIdenticalIterationsStatus = (batchCount: number, seedMode: SeedMode | null): ReactNode => {
  const { t } = useTranslation();

  return seedMode && getIdenticalIterationCount({ batchCount, seedMode }) > 0 ? (
    <Flex as="span" align="center" color="fg.warning" fontSize="sm" gap="1">
      <Icon as={TriangleAlertIcon} aria-hidden boxSize="3" flexShrink={0} />
      {t('common.seedIdenticalIterationsStatus')}
    </Flex>
  ) : null;
};
