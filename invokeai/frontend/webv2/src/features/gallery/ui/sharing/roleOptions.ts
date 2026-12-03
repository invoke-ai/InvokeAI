import type { GalleryMemberRole } from '@features/gallery/core/types';

export const ROLE_OPTIONS = [
  {
    hintKey: 'widgets.gallery.boardAccess.viewer',
    labelKey: 'widgets.gallery.sharing.role.viewer',
    value: 'viewer',
  },
  {
    hintKey: 'widgets.gallery.boardAccess.contributor',
    labelKey: 'widgets.gallery.sharing.role.contributor',
    value: 'contributor',
  },
  {
    hintKey: 'widgets.gallery.boardAccess.editor',
    labelKey: 'widgets.gallery.sharing.role.editor',
    value: 'editor',
  },
] as const satisfies readonly { hintKey: string; labelKey: string; value: GalleryMemberRole }[];

export const getRoleLabelKey = (role: GalleryMemberRole): string =>
  ROLE_OPTIONS.find((option) => option.value === role)!.labelKey;
