import type { GalleryBoard, GalleryBoardMembers, GalleryBoardRole, GalleryPerson } from './types';

import { canOnBoard } from './boardAccess';

/** The server's internal account: it owns boards from before accounts existed, and is never a member. */
const SYSTEM_ACCOUNT_ID = 'system';

export interface GallerySharingRow {
  person: GalleryPerson;
  role: GalleryBoardRole;
  isSelf: boolean;
  canChangeRole: boolean;
  canRemove: boolean;
}

export interface GallerySharingView {
  /** The owner first, then each member. */
  rows: GallerySharingRow[];
  canTransfer: boolean;
  /** A direct member without the right to manage members may still remove themselves. */
  canLeave: boolean;
  /** Who adding someone cannot reach: they already have a row. */
  excludedIds: string[];
  /** Who a transfer cannot reach: members may take the board, its owner cannot. */
  transferExcludedIds: string[];
  /** A transfer keeps the previous owner as an editor, unless that account is gone or is the server's own. */
  transferKeepsOwner: boolean;
}

/** What the share dialog offers the caller, from the server's actions; never from role names. */
export const getGallerySharingView = (
  board: GalleryBoard,
  members: GalleryBoardMembers,
  selfId: string | null
): GallerySharingView => {
  const canManage = canOnBoard(board, 'manage_members');
  const owner = members.owner;
  const rows: GallerySharingRow[] = [
    ...(owner
      ? [
          {
            canChangeRole: false,
            canRemove: false,
            isSelf: owner.userId === selfId,
            person: owner,
            role: 'owner' as const,
          },
        ]
      : []),
    ...members.members.map(({ person, role }) => ({
      // A deactivated account can only be removed: the server refuses to give it a role.
      canChangeRole: canManage && person.isActive,
      canRemove: canManage,
      isSelf: person.userId === selfId,
      person,
      role,
    })),
  ];

  return {
    canLeave: !canManage && members.members.some(({ person }) => person.userId === selfId),
    canTransfer: canOnBoard(board, 'transfer'),
    excludedIds: rows.map((row) => row.person.userId),
    rows,
    transferExcludedIds: owner ? [owner.userId] : [],
    transferKeepsOwner: owner !== null && owner.userId !== SYSTEM_ACCOUNT_ID,
  };
};
