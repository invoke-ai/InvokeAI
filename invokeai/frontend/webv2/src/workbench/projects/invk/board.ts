import type { ProjectBoardSnapshotBoardDTO } from '@workbench/projects/api';

import { z } from 'zod';

import { INVK_MAX_ENTRIES } from './archive';
import { InvkFormatError } from './format';

/**
 * The independently versioned board entry includes unreferenced media. Validate it strictly before uploading anything.
 *
 * Version 3 carries every board of the project: the inbox first, then the boards made inside it, and for each item
 * when the source created it, so an import can keep the gallery order. Version 2 is the same without the time; version 1
 * carried the inbox alone, as a flat item list. Both are still read, as items with no time.
 */

export type InvkMediaKind = 'image' | 'video';
export type InvkMediaCategory = 'general' | 'control' | 'mask' | 'user';

export interface InvkBoardItem {
  category: InvkMediaCategory;
  /** When the source created the item, ISO 8601 in UTC. Absent from a version 1 or 2 file. */
  createdAt?: string;
  kind: InvkMediaKind;
  name: string;
  starred: boolean;
}

export interface InvkBoard {
  /** Whether the board is archived; restored as such, since an archived board is still the user's. */
  archived: boolean;
  /** The project's inbox, which the destination mints or claims rather than creates by name. */
  isInbox: boolean;
  items: InvkBoardItem[];
  /** The board's name. For the inbox it is informational: the inbox takes the project's name. */
  name: string;
}

export interface InvkBoardSnapshot {
  version: 3;
  /** The inbox first, then the project's other boards in the order the source listed them. */
  boards: InvkBoard[];
}

/** The longest board name the backend accepts, in code points: it counts characters, not UTF-16 units. */
export const MAX_BOARD_NAME_LENGTH = 300;

const boardNameLength = (name: string): number => Array.from(name).length;

/** A name the backend would accept, cut by character so an emoji at the boundary is dropped rather than broken. */
export const clampBoardName = (name: string): string =>
  boardNameLength(name) <= MAX_BOARD_NAME_LENGTH ? name : Array.from(name).slice(0, MAX_BOARD_NAME_LENGTH).join('');

/** Names must be basenames without separators, traversal, or NUL to round-trip safely as archive paths. */
const zMediaName = z
  .string()
  .min(1)
  .refine((name) => !name.includes('/') && !name.includes('\\') && !name.includes('\0'), {
    message: 'must be a basename',
  })
  .refine((name) => name !== '.' && name !== '..', { message: 'must name a file' });

const zBoardItem = z.object({
  category: z.enum(['general', 'control', 'mask', 'user']),
  kind: z.enum(['image', 'video']),
  name: zMediaName,
  starred: z.boolean(),
});

/** The form the exporter writes: UTC, so equal moments are equal text. */
const zCreatedAt = z
  .string()
  .regex(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,9})?Z$/, 'must be an ISO 8601 UTC timestamp')
  // The server refuses a time before 1970, so no source can have one.
  .refine((value) => Date.parse(value) >= 0, { message: 'must be a real timestamp, not before 1970' });

const zBoardItemV3 = zBoardItem.extend({ createdAt: zCreatedAt });

const zBoardSnapshotV1 = z
  .object({
    // Board item count cannot exceed the archive entry capacity.
    items: z.array(zBoardItem).max(INVK_MAX_ENTRIES),
    version: z.literal(1),
  })
  // Reject unknown fields rather than silently discard future semantics.
  .strict();

const zBoardOf = <Item extends z.ZodTypeAny>(item: Item) =>
  z
    .object({
      archived: z.boolean(),
      isInbox: z.boolean(),
      items: z.array(item).max(INVK_MAX_ENTRIES),
      name: z.string().refine((name) => boardNameLength(name) <= MAX_BOARD_NAME_LENGTH, 'Board name is too long'),
    })
    .strict();

/**
 * Boards an archive may name. Each one costs the importer a create and a move, so a file must not be able to ask for an
 * unbounded number of them in a few kilobytes; no real project comes near this.
 */
export const INVK_MAX_BOARDS = 1000;

const zBoardSnapshotV2 = z
  .object({
    boards: z.array(zBoardOf(zBoardItem)).min(1).max(INVK_MAX_BOARDS),
    version: z.literal(2),
  })
  .strict();

const zBoardSnapshotV3 = z
  .object({
    boards: z.array(zBoardOf(zBoardItemV3)).min(1).max(INVK_MAX_BOARDS),
    version: z.literal(3),
  })
  .strict();

const zBoardSnapshot = z.union([zBoardSnapshotV1, zBoardSnapshotV2, zBoardSnapshotV3]);
const KNOWN_VERSIONS: ReadonlySet<number> = new Set([1, 2, 3]);

/** Sort by kind then name. Images and videos are separate namespaces, so one name can be both. */
const compareItems = (left: InvkBoardItem, right: InvkBoardItem): number =>
  left.kind.localeCompare(right.kind) || left.name.localeCompare(right.name);

/** Every item of every board, in board order. An item is on one board, so this is a set. */
export const flattenInvkBoardItems = (snapshot: InvkBoardSnapshot): InvkBoardItem[] =>
  snapshot.boards.flatMap((board) => board.items);

/** Accept arbitrary input order; emit deterministic order. */
export const parseInvkBoardSnapshot = (data: unknown): InvkBoardSnapshot => {
  const parsed = zBoardSnapshot.safeParse(data);

  if (!parsed.success) {
    const version = (data as { version?: unknown } | null)?.version;

    // A board.json this reader does not know is a newer app's, not a broken file; a known version that fails is.
    if (typeof version === 'number' && !KNOWN_VERSIONS.has(version)) {
      throw new InvkFormatError('unsupported-version', `board.json version ${String(version)} is newer than this app`);
    }

    throw new InvkFormatError('damaged', `Invalid ${'board.json'}: ${parsed.error.issues[0]?.message ?? 'malformed'}`);
  }

  const boards: InvkBoard[] =
    parsed.data.version === 1
      ? [{ archived: false, isInbox: true, items: parsed.data.items, name: '' }]
      : parsed.data.boards;

  if (boards.filter((board) => board.isInbox).length !== 1) {
    throw new InvkFormatError('damaged', 'board.json must name exactly one inbox');
  }

  if (boards.reduce((count, board) => count + board.items.length, 0) > INVK_MAX_ENTRIES) {
    throw new InvkFormatError('damaged', 'board.json names more items than an archive can hold');
  }

  const seen = new Set<string>();

  for (const board of boards) {
    for (const item of board.items) {
      const key = `${item.kind}:${item.name}`;

      if (seen.has(key)) {
        throw new InvkFormatError('damaged', `Duplicate board entry ${key}`);
      }

      seen.add(key);
    }
  }

  return {
    boards: [...boards.filter((board) => board.isInbox), ...boards.filter((board) => !board.isInbox)].map((board) => ({
      ...board,
      items: [...board.items].sort(compareItems),
    })),
    version: 3,
  };
};

/** The project's boards as the server enumerated them, with each item's time in the form `board.json` carries. */
export const toInvkBoards = (boards: readonly ProjectBoardSnapshotBoardDTO[]): InvkBoard[] =>
  boards.map((board) => ({
    archived: board.archived,
    isInbox: board.is_inbox,
    items: board.items.map((item) => ({
      category: item.category,
      createdAt: item.created_at,
      kind: item.kind,
      name: item.name,
      starred: item.starred,
    })),
    name: board.name,
  }));

/** Build the entry from a server snapshot. Sorting here is what makes exports byte-comparable. */
export const buildInvkBoardSnapshot = (boards: readonly InvkBoard[]): InvkBoardSnapshot => {
  if (boards.length > INVK_MAX_BOARDS) {
    throw new InvkFormatError(
      'too-large',
      `Project has ${String(boards.length)} boards; an archive names at most ${String(INVK_MAX_BOARDS)}`
    );
  }

  // Check what is written against what the reader accepts, so a change in the server's format fails the export rather
  // than a later import. Not an `InvkFormatError`: those say an archive is damaged, and none exists yet.
  for (const item of boards.flatMap((board) => board.items)) {
    const checked = zBoardItemV3.safeParse(item);

    if (!checked.success) {
      throw new Error(
        `The project's board item ${item.name} does not fit board.json: ${checked.error.issues[0]?.message ?? 'malformed'}`
      );
    }
  }

  return {
    boards: [...boards.filter((board) => board.isInbox), ...boards.filter((board) => !board.isInbox)].map((board) => ({
      archived: board.archived,
      isInbox: board.isInbox,
      items: [...board.items].sort(compareItems),
      name: board.name,
    })),
    version: 3,
  };
};
