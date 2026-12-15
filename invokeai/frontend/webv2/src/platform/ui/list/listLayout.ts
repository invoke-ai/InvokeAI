/**
 * `row` insets rows and headers 4px from the list's edge, so a row's own 8px puts its text on the 12px column; `none`
 * runs row surfaces edge to edge, for lists whose container already pads them.
 */
export type ListInset = 'row' | 'none';

export const LIST_INSETS: Record<ListInset, string> = { none: '0px', row: '0.25rem' };

/** Start padding of the row checkbox inside the row surface; matches the `check` slot of the list item recipe. */
export const LIST_CHECK_PADDING = '0.5rem';

/** End padding of row actions inside the row surface; matches the `actions` slot of the list item recipe. */
export const LIST_ACTIONS_PADDING = '0.25rem';

/** A narrow gap between rows; a divider, when shown, sits centred in it. */
export const LIST_ROW_GAP_PX = 2;

/** Dividers stop short of the row edges so a filled row's rounded corners never meet the line. */
export const LIST_DIVIDER_INSET = '0.5rem';
