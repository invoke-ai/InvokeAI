import type { ComponentProps, ReactNode } from 'react';

import { HStack, Popover, Stack, Text, usePopoverContext } from '@chakra-ui/react';

import { useRegisterWidgetOverlay } from './widgetOverlays';

type PopoverContentProps = ComponentProps<typeof Popover.Content> & {
  /**
   * Every popover anchored to a trigger points at it, as menus and hover cards do. Only listboxes that sit flush under
   * their field opt out (ModelSelect's picker, as Select and Combobox do).
   */
  showArrow?: boolean;
};

/** Popover content closes with its owning widget; the theme recipe owns chrome. */
export const PopoverContent = ({ children, showArrow = true, ...props }: PopoverContentProps) => {
  const popover = usePopoverContext();
  const stale = useRegisterWidgetOverlay(popover.open, popover.setOpen);
  if (stale) {
    return null;
  }
  return (
    <Popover.Content {...props}>
      {showArrow ? (
        <Popover.Arrow>
          <Popover.ArrowTip />
        </Popover.Arrow>
      ) : null}
      {children}
    </Popover.Content>
  );
};

/** One heading style for every popover. Text takes it directly where the view can also render outside a popover. */
export const POPOVER_TITLE_STYLE = { fontSize: 'md', fontWeight: '600', lineHeight: '1rem' } as const;

export const PopoverTitle = (props: ComponentProps<typeof Popover.Title>) => (
  <Popover.Title {...POPOVER_TITLE_STYLE} {...props} />
);

const LAST_IN_HEADER = { pb: '1' } as const;

/**
 * The fixed top of a list popover, in a `Popover.Body` with `p="0"`: a `PopoverListTitle`, a `PopoverListSearch` or
 * both, over a divider that reaches both edges. Rows scroll below it in a container with `p="1"`.
 */
export const PopoverListHeader = ({ children }: { children: ReactNode }) => (
  <Stack borderBottomWidth="1px" borderColor="border.subtle" flexShrink={0} gap="0">
    {children}
  </Stack>
);

/** Its children are `size="sm"` ghost buttons: 4px from the edge, their text sits as far in as the title's 12px. */
export const PopoverListTitle = ({ children, label }: { children?: ReactNode; label: string }) => (
  <HStack justify="space-between" minH="7" pe="1" ps="3" pt="1" _last={LAST_IN_HEADER}>
    <Text {...POPOVER_TITLE_STYLE}>{label}</Text>
    {children}
  </HStack>
);

/** The search field and any notice about the list, 4px from the edges so they share the title's buttons' and rows' line. */
export const PopoverListSearch = ({ children }: { children: ReactNode }) => (
  <Stack gap="1" p="1">
    {children}
  </Stack>
);

/** The fixed bottom of a popover, for `size="sm"` ghost buttons, 4px from the edges. Goes outside a padded `Popover.Body`. */
export const PopoverFooter = ({ children }: { children: ReactNode }) => (
  <HStack borderColor="border.subtle" borderTopWidth="1px" flexShrink={0} gap="0.5" p="1">
    {children}
  </HStack>
);
