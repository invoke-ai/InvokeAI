/**
 * FLUX.3's bounding-box edits: elements of the source placed with boxes, written into the prompt as a box table after
 * the instruction. Boxes guide placement and scale; they are not a mask. The table is the edit form of the reference
 * implementation (github.com/black-forest-labs/flux-3-image-klein, as `invokeai/backend/flux3/layout.py` and diffusers'
 * FLUX.3 prompt upsampler port it): rows `{"id", "from", "src_bbox", "tgt_bbox", "desc"}`, boxes
 * `[y_min, x_min, y_max, x_max]` in whole numbers on a 0-1000 grid stretched over the image, origin top left.
 */

export type EditBoxRect = readonly [top: number, left: number, bottom: number, right: number];

/** keep: stays where it is. move: from `box` to `target`. change: new content at `box`. remove: what is at `box` goes. */
export type EditBoxAction = 'keep' | 'move' | 'change' | 'remove';

export interface EditBox {
  /** `box_N` here; the instruction cites the element as `<box_N>`. */
  id: string;
  action: EditBoxAction;
  /** The element's appearance: as it is for keep, move and remove, as it should be for change. */
  description: string;
  /** Where the element is in the source; for a change, where the new content goes. */
  box: EditBoxRect;
  /** Where a moved element goes; only for `move`. */
  target?: EditBoxRect;
}

/** A row of the prompt's table, as FLUX.3 reads it. */
export interface EditBoxRow {
  id: string;
  /** The source is the first image the model reads; `target` is content the edit creates. */
  from: typeof EDIT_BOX_SOURCE | typeof EDIT_BOX_NEW;
  src_bbox: EditBoxRect | null;
  tgt_bbox: EditBoxRect | null;
  desc: string;
}

export const EDIT_BOX_GRID = 1000;
const EDIT_BOX_SOURCE = 'ref_image_0';
const EDIT_BOX_NEW = 'target';
const ACTIONS: ReadonlySet<unknown> = new Set<EditBoxAction>(['keep', 'move', 'change', 'remove']);
/** The row ids the reference accepts (`ID` of its `bbox.py`). */
const ROW_ID = /^[A-Za-z][A-Za-z0-9_]*$/;
const OWN_ID = /^box_([1-9]\d*)$/;

const clampToGrid = (value: number): number => Math.min(EDIT_BOX_GRID, Math.max(0, Math.round(value)));

/** The span `[start, end]` with at least one grid step between them, which the reference requires of a box. */
const toSpan = (a: number, b: number): [number, number] => {
  const start = clampToGrid(Math.min(a, b));
  const end = clampToGrid(Math.max(a, b));

  return end > start ? [start, end] : start < EDIT_BOX_GRID ? [start, start + 1] : [start - 1, start];
};

/** A rectangle measured on something `size` large, as a box on the grid; the corners may come in either order. */
export const toEditBoxRect = (
  rect: { x1: number; y1: number; x2: number; y2: number },
  size: { width: number; height: number }
): EditBoxRect => {
  const [top, bottom] = toSpan((rect.y1 / size.height) * EDIT_BOX_GRID, (rect.y2 / size.height) * EDIT_BOX_GRID);
  const [left, right] = toSpan((rect.x1 / size.width) * EDIT_BOX_GRID, (rect.x2 / size.width) * EDIT_BOX_GRID);

  return [top, left, bottom, right];
};

/** The next free `box_N`. */
export const nextEditBoxId = (boxes: readonly Pick<EditBox, 'id'>[]): string => {
  const used = boxes.map((box) => Number(OWN_ID.exec(box.id)?.[1] ?? 0));

  return `box_${Math.max(0, ...used) + 1}`;
};

export const toEditBoxRows = (boxes: readonly EditBox[]): EditBoxRow[] =>
  boxes.map(({ action, box, description, id, target }) => ({
    id,
    from: action === 'change' ? EDIT_BOX_NEW : EDIT_BOX_SOURCE,
    src_bbox: action === 'change' ? null : box,
    tgt_bbox: action === 'remove' ? null : action === 'move' ? (target ?? box) : box,
    desc: description.trim(),
  }));

/** JSON as Python's `json.dumps(value, ensure_ascii=False)` writes it, the spacing the model was trained on. */
const toPythonJson = (value: unknown): string =>
  Array.isArray(value)
    ? `[${value.map(toPythonJson).join(', ')}]`
    : typeof value === 'object' && value !== null
      ? `{${Object.entries(value)
          .map(([key, entry]) => `${JSON.stringify(key)}: ${toPythonJson(entry)}`)
          .join(', ')}}`
      : JSON.stringify(value);

const toTable = (boxes: readonly EditBox[]): string => toPythonJson(toEditBoxRows(boxes));

/** The prompt FLUX.3 reads: the instruction, one space, then the table; the instruction alone without boxes. */
export const composeEditBoxPrompt = (instruction: string, boxes: readonly EditBox[]): string =>
  boxes.length ? `${instruction} ${toTable(boxes)}` : instruction;

/** The instruction of a prompt `composeEditBoxPrompt` wrote with these boxes; the prompt unchanged otherwise. */
export const stripEditBoxPrompt = (prompt: string, boxes: readonly EditBox[]): string => {
  const suffix = ` ${toTable(boxes)}`;

  return boxes.length && prompt.endsWith(suffix) ? prompt.slice(0, -suffix.length) : prompt;
};

/** A box the reference reads as one: whole numbers on the grid with area, and not all within 0-1 (fractions to it). */
const isRect = (value: unknown): value is EditBoxRect =>
  Array.isArray(value) &&
  value.length === 4 &&
  value.every((side) => Number.isInteger(side) && side >= 0 && side <= EDIT_BOX_GRID) &&
  value[0] < value[2] &&
  value[1] < value[3] &&
  Math.max(...value) > 1;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const hasUniqueIds = (boxes: readonly { id: string }[]): boolean =>
  new Set(boxes.map((box) => box.id)).size === boxes.length;

const copyRect = (rect: EditBoxRect): EditBoxRect => [rect[0], rect[1], rect[2], rect[3]];

/** Boxes as stored in a draft or an edit step; null for anything else. */
export const parseEditBoxes = (value: unknown): EditBox[] | null => {
  if (!Array.isArray(value)) {
    return null;
  }

  const boxes: EditBox[] = [];

  for (const candidate of value) {
    if (
      !isRecord(candidate) ||
      typeof candidate.id !== 'string' ||
      !ROW_ID.test(candidate.id) ||
      !ACTIONS.has(candidate.action) ||
      typeof candidate.description !== 'string' ||
      !isRect(candidate.box) ||
      !(candidate.target === undefined || (candidate.action === 'move' && isRect(candidate.target)))
    ) {
      return null;
    }

    boxes.push({
      action: candidate.action as EditBoxAction,
      box: copyRect(candidate.box),
      description: candidate.description,
      id: candidate.id,
      ...(candidate.target === undefined ? {} : { target: copyRect(candidate.target as EditBoxRect) }),
    });
  }

  return hasUniqueIds(boxes) ? boxes : null;
};

/** The table of a recorded step back as boxes; null when it is not one `toEditBoxRows` writes. */
export const fromEditBoxRows = (value: unknown): EditBox[] | null => {
  if (!Array.isArray(value)) {
    return null;
  }

  const boxes: EditBox[] = [];

  for (const row of value) {
    if (
      !isRecord(row) ||
      typeof row.id !== 'string' ||
      !ROW_ID.test(row.id) ||
      typeof row.desc !== 'string' ||
      !(row.src_bbox === null || isRect(row.src_bbox)) ||
      !(row.tgt_bbox === null || isRect(row.tgt_bbox))
    ) {
      return null;
    }

    const source = row.src_bbox as EditBoxRect | null;
    const target = row.tgt_bbox as EditBoxRect | null;
    const base = { description: row.desc, id: row.id };

    if (row.from === EDIT_BOX_NEW && source === null && target !== null) {
      boxes.push({ ...base, action: 'change', box: copyRect(target) });
    } else if (row.from !== EDIT_BOX_SOURCE || source === null) {
      return null;
    } else if (target === null) {
      boxes.push({ ...base, action: 'remove', box: copyRect(source) });
    } else if (source.every((side, index) => side === target[index])) {
      boxes.push({ ...base, action: 'keep', box: copyRect(source) });
    } else {
      boxes.push({ ...base, action: 'move', box: copyRect(source), target: copyRect(target) });
    }
  }

  return hasUniqueIds(boxes) ? boxes : null;
};
