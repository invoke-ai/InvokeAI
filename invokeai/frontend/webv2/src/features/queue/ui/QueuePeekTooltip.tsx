import { Stack, Text } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { createMenuPartLoader, useMenuPart } from '@platform/ui/Menu';

import { useQueueChromeActivity } from './useQueueChromeActivity';

// The peek and its rows load on intent, off the editor's startup.
const queuePeek = createMenuPartLoader(() => import('./QueuePeek').then((module) => module.QueuePeek));

/** Pointing at or focusing a peek's trigger starts the load, so the tooltip usually opens on the full peek. */
export const loadQueuePeek = queuePeek.load;

/** Tooltip content for the queue's hover summary: the status line until the peek has loaded, then the peek. */
export const QueuePeekTooltip = () => {
  const peek = useMenuPart(queuePeek);
  const { label } = useQueueChromeActivity();

  useMountEffect(() => {
    queuePeek.load();
  });

  return peek.status === 'loaded' ? (
    <peek.part />
  ) : (
    <Stack aria-busy={peek.status === 'loading'} gap="2" minW="14rem">
      <Text fontSize="sm" fontVariantNumeric="tabular-nums" fontWeight="semibold">
        {label}
      </Text>
    </Stack>
  );
};
