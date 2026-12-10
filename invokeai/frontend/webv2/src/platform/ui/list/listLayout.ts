/** Horizontal inset of rows and headers from the list's edge. */
export const LIST_ROW_INSET = '0.75rem';

/**
 * `row` insets rows and headers from the list's edge by LIST_ROW_INSET; `popover` by the 4px gap of a menu's items;
 * `none` runs row surfaces edge to edge, for lists whose container already pads them.
 */
export type ListInset = 'row' | 'popover' | 'none';

export const LIST_INSETS: Record<ListInset, string> = { none: '0px', popover: '0.25rem', row: LIST_ROW_INSET };

/** Start padding of the row checkbox inside the row surface; matches the `check` slot of the list item recipe. */
export const LIST_CHECK_PADDING = '0.5rem';

/** End padding of row actions inside the row surface; matches the `actions` slot of the list item recipe. */
export const LIST_ACTIONS_PADDING = '0.25rem';

/** A narrow gap between rows; a divider, when shown, sits centred in it. */
export const LIST_ROW_GAP_PX = 2;

/** Dividers stop short of the row edges so a filled row's rounded corners never meet the line. */
export const LIST_DIVIDER_INSET = '0.5rem';
