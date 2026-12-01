import { describe, expect, it } from 'vitest';

import type { GalleryBoard, GalleryBoardAction, GalleryBoardMembers, GalleryPerson } from './types';

import { getGallerySharingView } from './boardSharing';

const person = (userId: string, isActive = true): GalleryPerson => ({
  displayName: userId,
  email: null,
  isActive,
  userId,
});

const boardWith = (actions: GalleryBoardAction[]): GalleryBoard =>
  ({
    access: { actions, adminOverride: false, generalAccess: 'restricted', role: null },
    id: 'board-1',
    kind: 'board',
  }) as unknown as GalleryBoard;

const members: GalleryBoardMembers = {
  members: [
    { person: person('me'), role: 'editor' },
    { person: person('gus', false), role: 'viewer' },
  ],
  owner: person('ana'),
};

const rowsOf = (view: ReturnType<typeof getGallerySharingView>) =>
  view.rows.map((row) => [row.person.userId, row.role, row.isSelf, row.canChangeRole, row.canRemove]);

describe('getGallerySharingView', () => {
  it('lets a manager change active members, only remove deactivated ones, and never edit the owner', () => {
    const view = getGallerySharingView(boardWith(['read', 'manage_members', 'transfer']), members, 'admin');

    expect(rowsOf(view)).toEqual([
      ['ana', 'owner', false, false, false],
      ['me', 'editor', false, true, true],
      ['gus', 'viewer', false, false, true],
    ]);
    expect(view).toMatchObject({ canLeave: false, canTransfer: true, transferKeepsOwner: true });
    expect(view.excludedIds).toEqual(['ana', 'me', 'gus']);
    // Members may take the board; its owner cannot.
    expect(view.transferExcludedIds).toEqual(['ana']);
  });

  it('shows a member the list without controls and lets them leave', () => {
    const view = getGallerySharingView(boardWith(['read', 'rename']), members, 'me');

    expect(rowsOf(view)).toEqual([
      ['ana', 'owner', false, false, false],
      ['me', 'editor', true, false, false],
      ['gus', 'viewer', false, false, false],
    ]);
    expect(view).toMatchObject({ canLeave: true, canTransfer: false });
  });

  it('offers no leaving to someone who reaches the board only through general access', () => {
    expect(getGallerySharingView(boardWith(['read']), members, 'stranger').canLeave).toBe(false);
  });

  it('keeps no previous owner on a transfer when that account is gone or is the server’s own', () => {
    const board = boardWith(['read', 'manage_members', 'transfer']);

    expect(getGallerySharingView(board, { ...members, owner: null }, 'admin').transferKeepsOwner).toBe(false);
    expect(getGallerySharingView(board, { ...members, owner: person('system') }, 'admin').transferKeepsOwner).toBe(
      false
    );
  });
});
