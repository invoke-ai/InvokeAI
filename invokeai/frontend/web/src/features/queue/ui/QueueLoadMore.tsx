import { HStack, Spinner, Text } from '@chakra-ui/react';
import { Button } from '@platform/ui/Button';
import { useCallback } from 'react';
import { useTranslation } from 'react-i18next';

import type { QueueListLoadState } from './queueListStore';

/**
 * The end of a tab's list. Scrolling it into view loads a page; one already in view, or still in view after a page,
 * waits for its button. A failed read stops loading and offers Retry. The button stays focusable while it loads.
 */
export const QueueLoadMore = ({
  loadState,
  onLoadMore,
}: {
  loadState: QueueListLoadState;
  /** `auto` when the end scrolled into view; stable, so one observer watches the end for the list's life. */
  onLoadMore: (auto: boolean) => void;
}) => {
  const { t } = useTranslation();
  const watch = useCallback(
    (node: HTMLElement | null) => {
      if (!node) {
        return;
      }

      let wasVisible: boolean | null = null;
      const observer = new IntersectionObserver(([entry]) => {
        const isVisible = entry?.isIntersecting ?? false;

        if (isVisible && wasVisible === false) {
          onLoadMore(true);
        }
        wasVisible = isVisible;
      });

      observer.observe(node);

      return () => observer.disconnect();
    },
    [onLoadMore]
  );
  const isLoading = loadState === 'loading';
  const loadNow = useCallback(() => {
    if (!isLoading) {
      onLoadMore(false);
    }
  }, [isLoading, onLoadMore]);

  // One button through every state, so a keyboard user's focus survives a failure and its retry.
  return (
    <HStack ref={watch} gap="2" px="2">
      <Button aria-busy={isLoading} aria-disabled={isLoading} size="sm" variant="ghost" onClick={loadNow}>
        {isLoading ? <Spinner boxSize="3" /> : null}
        {loadState === 'error' ? t('common.retry') : t('widgets.queue.showMore')}
      </Button>
      <Text aria-live="polite" color="fg.error" fontSize="xs" role="status">
        {loadState === 'error' ? t('widgets.queue.loadMoreFailed') : null}
      </Text>
    </HStack>
  );
};
