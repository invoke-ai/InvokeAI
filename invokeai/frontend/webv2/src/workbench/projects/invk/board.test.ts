import { describe, expect, it } from 'vitest';

import {
  buildInvkBoardSnapshot,
  flattenInvkBoardItems,
  INVK_MAX_BOARDS,
  parseInvkBoardSnapshot,
  toInvkBoards,
  type InvkBoardItem,
} from './board';
import { InvkFormatError } from './format';

/** Malformed board enumeration must fail before restore creates resources. */

const item = (overrides: Partial<InvkBoardItem> = {}): InvkBoardItem => ({
  category: 'general',
  kind: 'image',
  name: 'a.png',
  starred: false,
  createdAt: '2026-03-04T05:06:07.123Z',
  ...overrides,
});

/** What a version 1 or 2 file holds: the same item without a time. */
const legacy = ({ createdAt: _createdAt, ...rest }: InvkBoardItem): InvkBoardItem => rest;

const inbox = (items: InvkBoardItem[], name = 'Project') => ({ archived: false, isInbox: true, items, name });
const member = (items: InvkBoardItem[], name = 'Member', archived = false) => ({
  archived,
  isInbox: false,
  items,
  name,
});

const expectRefusal = (data: unknown, reason = 'damaged'): void => {
  try {
    parseInvkBoardSnapshot(data);
    expect.unreachable('parseInvkBoardSnapshot should have thrown');
  } catch (error) {
    expect(error).toBeInstanceOf(InvkFormatError);
    expect((error as InvkFormatError).reason).toBe(reason);
  }
};

describe('parseInvkBoardSnapshot', () => {
  it('accepts every visible category of both kinds', () => {
    const items = [
      item({ category: 'general' }),
      item({ category: 'control', name: 'b.png' }),
      item({ category: 'mask', name: 'c.png' }),
      item({ category: 'user', name: 'd.png' }),
      item({ kind: 'video', name: 'e.mp4' }),
    ];

    expect(parseInvkBoardSnapshot({ boards: [inbox(items)], version: 3 }).boards[0]?.items).toHaveLength(5);
  });

  it('canonicalizes item order so exports of the same board compare equal', () => {
    const shuffled = [item({ kind: 'video', name: 'z.mp4' }), item({ name: 'b.png' }), item({ name: 'a.png' })];

    expect(
      parseInvkBoardSnapshot({ boards: [inbox(shuffled)], version: 3 }).boards[0]?.items.map((entry) => entry.name)
    ).toEqual(['a.png', 'b.png', 'z.mp4']);
  });

  it('puts the inbox first whatever order the file lists the boards in', () => {
    const parsed = parseInvkBoardSnapshot({
      boards: [member([item({ name: 'm.png' })], 'Site plan refs', true), inbox([item()])],
      version: 3,
    });

    expect(parsed.boards.map((board) => [board.name, board.isInbox, board.archived])).toEqual([
      ['Project', true, false],
      ['Site plan refs', false, true],
    ]);
    expect(flattenInvkBoardItems(parsed).map((entry) => entry.name)).toEqual(['a.png', 'm.png']);
  });

  /** Dev builds wrote version 1 with the inbox alone; it reads as a project with no other boards. */
  it('reads a version 1 entry as a lone inbox, its items without a time', () => {
    expect(parseInvkBoardSnapshot({ items: [legacy(item({ name: 'b.png' })), legacy(item())], version: 1 })).toEqual({
      boards: [{ archived: false, isInbox: true, items: [legacy(item()), legacy(item({ name: 'b.png' }))], name: '' }],
      version: 3,
    });
  });

  it('reads a version 2 entry, its items without a time', () => {
    expect(
      parseInvkBoardSnapshot({
        boards: [inbox([legacy(item())]), member([legacy(item({ name: 'm.png' }))])],
        version: 2,
      })
    ).toEqual({ boards: [inbox([legacy(item())]), member([legacy(item({ name: 'm.png' }))])], version: 3 });
  });

  it('keeps the time of a version 3 item', () => {
    expect(parseInvkBoardSnapshot({ boards: [inbox([item()])], version: 3 }).boards[0]?.items[0]?.createdAt).toBe(
      '2026-03-04T05:06:07.123Z'
    );
  });

  it('refuses a version 3 item without a time, or with one that is not a UTC timestamp', () => {
    expectRefusal({ boards: [inbox([legacy(item())])], version: 3 });

    for (const createdAt of [
      '',
      '0099-01-01T00:00:00Z',
      '1969-12-31T23:59:59Z',
      'yesterday',
      '2026-03-04',
      '2026-03-04T05:06:07',
      '2026-03-04T05:06:07+02:00',
      '2026-13-45T25:61:61Z',
    ]) {
      expectRefusal({ boards: [inbox([item({ createdAt })])], version: 3 });
    }
  });

  it('treats an image and a video of the same name as different items', () => {
    const items = [item({ name: 'twin' }), item({ kind: 'video', name: 'twin' })];

    expect(parseInvkBoardSnapshot({ boards: [inbox(items)], version: 3 }).boards[0]?.items).toHaveLength(2);
  });

  it('accepts an empty inbox', () => {
    expect(parseInvkBoardSnapshot({ boards: [inbox([])], version: 3 })).toEqual({
      boards: [inbox([])],
      version: 3,
    });
  });

  it('refuses a duplicate descriptor, on one board or across two', () => {
    expectRefusal({ boards: [inbox([item(), item()])], version: 3 });
    expectRefusal({ boards: [inbox([item()]), member([item()])], version: 3 });
  });

  it('refuses a file without exactly one inbox', () => {
    expectRefusal({ boards: [member([])], version: 3 });
    expectRefusal({ boards: [inbox([]), inbox([])], version: 3 });
    expectRefusal({ boards: [], version: 3 });
  });

  /** The server allows a blank board name, so an export can carry one; refusing it would break the round-trip. */
  it('keeps a blank name on a board other than the inbox', () => {
    expect(parseInvkBoardSnapshot({ boards: [inbox([]), member([], '  ')], version: 3 }).boards[1]?.name).toBe('  ');
  });

  it('caps the items of all boards together, not each board alone', () => {
    const items = (count: number, prefix: string) =>
      Array.from({ length: count }, (_, index) => item({ name: `${prefix}${String(index)}.png` }));

    expect(
      parseInvkBoardSnapshot({ boards: [inbox(items(10_000, 'a')), member(items(10_000, 'b'))], version: 3 }).boards
    ).toHaveLength(2);
    expectRefusal({ boards: [inbox(items(10_001, 'a')), member(items(10_000, 'b'))], version: 3 });
  });

  /** A name with a separator would either escape `images/` or fail to round-trip through the ZIP. */
  it.each(['dir/a.png', 'dir\\a.png', '..', '.', '', 'a\0b.png'])('refuses the unsafe name %o', (name) => {
    expectRefusal({ boards: [inbox([item({ name })])], version: 3 });
  });

  it('refuses a category the gallery does not show', () => {
    // `other` is the canvas's private category — it is never board membership.
    expectRefusal({ boards: [inbox([item({ category: 'other' as never })])], version: 3 });
  });

  /** The server allows 300 characters, which can be 600 UTF-16 units; a name it accepted must round-trip. */
  it('measures a board name in characters', () => {
    expect(
      parseInvkBoardSnapshot({ boards: [inbox([]), member([], '😀'.repeat(300))], version: 3 }).boards[1]?.name
    ).toBe('😀'.repeat(300));
    expectRefusal({ boards: [inbox([]), member([], '😀'.repeat(301))], version: 3 });
  });

  /** A few kilobytes must not be able to ask the importer for an unbounded number of creates and moves. */
  it('caps how many boards a file may name', () => {
    const members = (count: number) =>
      Array.from({ length: count }, (_, index) => member([], `Board ${String(index)}`));

    expect(
      parseInvkBoardSnapshot({ boards: [inbox([]), ...members(INVK_MAX_BOARDS - 1)], version: 3 }).boards
    ).toHaveLength(INVK_MAX_BOARDS);
    expectRefusal({ boards: [inbox([]), ...members(INVK_MAX_BOARDS)], version: 3 });
  });

  it('refuses an unknown kind, a malformed known version, and an unknown key', () => {
    expectRefusal({ boards: [inbox([item({ kind: 'audio' as never })])], version: 3 });
    expectRefusal({ items: [], version: 3 });
    expectRefusal({ boards: [inbox([])], extra: true, version: 3 });
    expectRefusal({ boards: [{ ...inbox([]), extra: true }], version: 3 });
  });

  it('tells a newer version apart from a damaged file', () => {
    expectRefusal({ boards: [inbox([])], version: 4 }, 'unsupported-version');
    expectRefusal({ version: 'two' });
  });

  it('refuses a descriptor missing its starred flag', () => {
    expectRefusal({
      boards: [
        { archived: false, isInbox: true, items: [{ category: 'general', kind: 'image', name: 'a.png' }], name: 'P' },
      ],
      version: 3,
    });
  });
});

describe('toInvkBoards', () => {
  it('carries the server record of each item, its creation time included', () => {
    expect(
      toInvkBoards([
        {
          archived: true,
          board_id: 'b1',
          is_inbox: false,
          items: [
            {
              category: 'mask',
              created_at: '2026-03-04T05:06:07.123000Z',
              kind: 'video',
              name: 'v.mp4',
              starred: true,
            },
          ],
          name: 'Old',
        },
      ])
    ).toEqual([
      {
        archived: true,
        isInbox: false,
        items: [
          item({
            category: 'mask',
            createdAt: '2026-03-04T05:06:07.123000Z',
            kind: 'video',
            name: 'v.mp4',
            starred: true,
          }),
        ],
        name: 'Old',
      },
    ]);
  });
});

describe('buildInvkBoardSnapshot', () => {
  it('refuses an item without the time the source created it, which a version 3 file requires', () => {
    expect(() => buildInvkBoardSnapshot([inbox([legacy(item())])])).toThrowError(/does not fit board\.json/u);
  });

  it('refuses a time it would write in a form the reader refuses, without calling the file damaged', () => {
    for (const createdAt of ['2026-03-04 05:06:07.123', '1969-12-31T23:59:59Z', 'soon']) {
      expect(() => buildInvkBoardSnapshot([inbox([item({ createdAt })])])).toThrowError(/does not fit board\.json/u);
      expect(() => buildInvkBoardSnapshot([inbox([item({ createdAt })])])).not.toThrowError(InvkFormatError);
    }
  });

  it('writes the times the server answers with, whatever fraction digits they carry, and reads them back', () => {
    const snapshot = buildInvkBoardSnapshot([
      inbox([
        item({ createdAt: '2020-05-06T08:00:00Z' }),
        item({ createdAt: '2020-05-06T08:00:00.123000Z', name: 'b.png' }),
        item({ createdAt: '2020-05-06T08:00:05.1Z', name: 'c.png' }),
      ]),
    ]);

    expect(parseInvkBoardSnapshot(JSON.parse(JSON.stringify(snapshot)))).toEqual(snapshot);
  });

  it('refuses to write more boards than a reader accepts', () => {
    const boards = [
      inbox([]),
      ...Array.from({ length: INVK_MAX_BOARDS }, (_, index) => member([], `B${String(index)}`)),
    ];

    expect(() => buildInvkBoardSnapshot(boards)).toThrowError(expect.objectContaining({ reason: 'too-large' }));
  });

  it('sorts items, leads with the inbox and stamps the file version, without touching the input', () => {
    const items = [item({ name: 'b.png' }), item({ name: 'a.png' })];
    const snapshot = buildInvkBoardSnapshot([member([item({ name: 'm.png' })]), inbox(items)]);

    expect(snapshot).toEqual({
      boards: [inbox([item({ name: 'a.png' }), item({ name: 'b.png' })]), member([item({ name: 'm.png' })])],
      version: 3,
    });
    expect(items[0]!.name).toBe('b.png');
  });

  it('round-trips through the parser', () => {
    const snapshot = buildInvkBoardSnapshot([
      inbox([item({ kind: 'video', name: 'v.mp4', starred: true }), item()]),
      member([item({ name: 'm.png' })], 'Old', true),
    ]);

    expect(parseInvkBoardSnapshot(JSON.parse(JSON.stringify(snapshot)))).toEqual(snapshot);
  });
});
