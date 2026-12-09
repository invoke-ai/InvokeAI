import { Icon, Popover, Portal, Text } from '@chakra-ui/react';
import { useMountEffect } from '@platform/react/useMountEffect';
import { Button } from '@platform/ui/Button';
import { createMenuPartLoader, useMenuPart } from '@platform/ui/Menu';
import { PopoverContent } from '@platform/ui/Popover';
import { Tooltip, useTooltipTriggerIds } from '@platform/ui/Tooltip';
import { MemoryStickIcon } from 'lucide-react';
import { useCallback, useRef } from 'react';
import { useTranslation } from 'react-i18next';

import { useQueueUi } from './QueueUiContext';

const POSITIONING = { placement: 'bottom-end' } as const;
// The header is the container; a narrow one keeps only the icon.
const NARROW_HIDDEN_CSS = { '@container (width < 26rem)': { display: 'none' } } as const;

// The panel loads as its button is pointed at, focused or pressed, off the widget's first paint.
const cachePanel = createMenuPartLoader(() => import('./caches/CachePanel').then((module) => module.CachePanel));

/**
 * The server's model and invocation caches in one popover. Administrators manage both; a signed-in member reads their
 * totals. Before the session is known (single-user without the capabilities yet) the button is absent.
 */
export const QueueHeaderActions = () => {
  const { canManageInvocationCache, canManageModelCache, viewer } = useQueueUi();

  return canManageInvocationCache || canManageModelCache || viewer === 'member' ? <CachePopover /> : null;
};

const CachePopover = () => {
  const { t } = useTranslation();
  const triggerIds = useTooltipTriggerIds();
  const contentRef = useRef<HTMLDivElement>(null);
  // Focus lands on the panel, not on its first control: that unloads models.
  const getInitialFocus = useCallback(() => contentRef.current, []);
  const title = t('widgets.queue.caches.title');

  return (
    <Popover.Root ids={triggerIds} initialFocusEl={getInitialFocus} lazyMount positioning={POSITIONING} unmountOnExit>
      <Tooltip content={title} ids={triggerIds}>
        <Popover.Trigger asChild>
          <Button
            aria-label={title}
            color="fg.muted"
            gap="1.5"
            minW="8"
            px="1.5"
            size="sm"
            variant="ghost"
            onFocus={cachePanel.load}
            onPointerEnter={cachePanel.load}
          >
            <Icon as={MemoryStickIcon} boxSize="3.5" />
            <Text as="span" css={NARROW_HIDDEN_CSS} fontWeight="500">
              {t('widgets.queue.caches.button')}
            </Text>
          </Button>
        </Popover.Trigger>
      </Tooltip>
      <Portal>
        <Popover.Positioner>
          <PopoverContent ref={contentRef} aria-label={title} p="3" w="18rem">
            <LoadedCachePanel />
          </PopoverContent>
        </Popover.Positioner>
      </Portal>
    </Popover.Root>
  );
};

const LoadedCachePanel = () => {
  const { t } = useTranslation();
  const panel = useMenuPart(cachePanel);

  useMountEffect(() => {
    cachePanel.load();
  });

  return panel.status === 'loaded' ? (
    <panel.part />
  ) : (
    <Text aria-busy={panel.status === 'loading'} color="fg.muted" fontSize="sm">
      {t(panel.status === 'failed' ? 'widgets.queue.caches.unavailable' : 'widgets.queue.caches.loading')}
    </Text>
  );
};
