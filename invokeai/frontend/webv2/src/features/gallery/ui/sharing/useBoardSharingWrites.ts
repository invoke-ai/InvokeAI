import type { GalleryBoardMembers, GalleryMemberRole, GalleryPerson } from '@features/gallery/core/types';
import type { TFunction } from 'i18next';

import { removeGalleryBoardMember, setGalleryBoardMember, transferGalleryBoard } from '@features/gallery/data/backend';
import { galleryKeys } from '@features/gallery/data/queries';
import { invalidateGalleryBoardMembers, patchGalleryBoardMembersCache } from '@features/gallery/data/queryCache';
import { useGalleryWidget } from '@features/gallery/ui/GalleryWidgetContext';
import {
  assertAccountScopeCurrent,
  captureAccountScope,
  isAccountScopeCurrent,
} from '@platform/state/accountLifecycle';
import { ApiError, getApiErrorCode } from '@platform/transport/http';
import { useQueryClient } from '@tanstack/react-query';
import { useMemo } from 'react';
import { useTranslation } from 'react-i18next';

import { getRoleLabelKey } from './roleOptions';

/** The refusals a person's own state explains; a refused or missing board is the listing's to explain. */
const describePersonRefusal = (error: unknown, name: string, t: TFunction): string | null => {
  if (!(error instanceof ApiError)) {
    return null;
  }
  // A missing board answers 404 too, without this code.
  if (error.status === 404 && getApiErrorCode(error) === 'user_not_found') {
    return t('widgets.gallery.sharing.error.userNotFound');
  }
  if (error.status !== 409) {
    return null;
  }
  switch (getApiErrorCode(error)) {
    case 'member_is_owner':
      return t('widgets.gallery.sharing.error.memberIsOwner', { name });
    case 'user_inactive':
      return t('widgets.gallery.sharing.error.userInactive', { name });
    case 'board_is_inbox':
      return t('widgets.gallery.sharing.error.boardIsInbox');
    default:
      return null;
  }
};

export interface BoardSharingWrites {
  /** Adds the person, or changes their role. */
  setMember(person: GalleryPerson, role: GalleryMemberRole): Promise<void>;
  removeMember(person: GalleryPerson): Promise<void>;
  /** Resolves whether the caller left. */
  leave(selfId: string): Promise<boolean>;
  /** Resolves whether the board changed hands. */
  transfer(person: GalleryPerson): Promise<boolean>;
}

/**
 * Every change applies at once: the member list shows it before the server answers and takes it back if refused.
 * `onError` receives what to tell the user in the dialog, or null to clear it; a refused or missing board goes through
 * the gallery's board error handling instead, which refreshes the listing the dialog reads. `onSuccess` receives what
 * to announce once the server took a change.
 */
export const useBoardSharingWrites = (
  boardId: string,
  onError: (message: string | null) => void,
  onSuccess: (message: string) => void
): BoardSharingWrites => {
  const { t } = useTranslation();
  const queryClient = useQueryClient();
  const { actions } = useGalleryWidget();

  return useMemo(() => {
    const report = (error: unknown, name: string) => {
      void invalidateGalleryBoardMembers(queryClient, boardId);
      const message = describePersonRefusal(error, name, t);

      if (message !== null) {
        onError(message);
      } else if (error instanceof ApiError && (error.status === 403 || error.status === 404)) {
        actions.reportBoardError(boardId, error);
      } else {
        onError(t('widgets.gallery.sharing.error.failed'));
      }
    };

    const write = async (person: GalleryPerson, role: GalleryMemberRole | null) => {
      const owner = captureAccountScope();
      onError(null);
      const wasMember = queryClient
        .getQueryData<GalleryBoardMembers>(galleryKeys.boardMembers(owner, boardId))
        ?.members.some((member) => member.person.userId === person.userId);
      const name = person.displayName;
      const roleLabel = role === null ? '' : t(getRoleLabelKey(role));
      const success =
        role === null
          ? t('widgets.gallery.sharing.announce.removed', { name })
          : wasMember
            ? t('widgets.gallery.sharing.announce.roleChanged', { name, role: roleLabel })
            : t('widgets.gallery.sharing.announce.added', { name, role: roleLabel });
      const rollback = await patchGalleryBoardMembersCache(
        queryClient,
        boardId,
        person.userId,
        role === null ? null : { person, role }
      );

      try {
        if (role === null) {
          await removeGalleryBoardMember(boardId, person.userId, owner.signal);
          assertAccountScopeCurrent(owner);
        } else {
          const saved = await setGalleryBoardMember(boardId, person.userId, role, owner.signal);
          assertAccountScopeCurrent(owner);
          await patchGalleryBoardMembersCache(queryClient, boardId, person.userId, saved);
        }
        onSuccess(success);
      } catch (error: unknown) {
        if (isAccountScopeCurrent(owner)) {
          rollback();
          report(error, person.displayName);
        }
      }
    };

    return {
      leave: async (selfId) => {
        const owner = captureAccountScope();
        onError(null);

        try {
          await removeGalleryBoardMember(boardId, selfId, owner.signal);
          assertAccountScopeCurrent(owner);
          actions.refresh();
          return true;
        } catch (error: unknown) {
          if (isAccountScopeCurrent(owner)) {
            report(error, '');
          }
          return false;
        }
      },
      removeMember: (person) => write(person, null),
      setMember: (person, role) => write(person, role),
      transfer: async (person) => {
        const owner = captureAccountScope();
        onError(null);

        try {
          await transferGalleryBoard(boardId, person.userId, owner.signal);
          assertAccountScopeCurrent(owner);
          actions.refresh();
          void invalidateGalleryBoardMembers(queryClient, boardId, owner);
          return true;
        } catch (error: unknown) {
          if (isAccountScopeCurrent(owner)) {
            report(error, person.displayName);
          }
          return false;
        }
      },
    };
  }, [actions, boardId, onError, onSuccess, queryClient, t]);
};
