export interface GeneratedImageContract {
  /** Board the backend saved the image to, when known. */
  boardId?: string;
  /** Backend creation timestamp, when known; `queuedAt` is the (earlier)
   * submission instant, so ordering must prefer this field. */
  createdAt?: string;
  height: number;
  imageName: string;
  imageUrl: string;
  queuedAt: string;
  sourceQueueItemId: string;
  thumbnailUrl: string;
  width: number;
}

/** A video a local run produced, as routed back from the queue. */
export interface GeneratedVideoContract {
  /** Board the backend holds the video on; unset when uncategorized. */
  boardId?: string;
  category: GalleryImage['imageCategory'];
  /** Backend creation timestamp, when known. */
  createdAt?: string;
  durationSeconds: number;
  fps?: number;
  height: number;
  isIntermediate: boolean;
  mediaOrigin?: string;
  queuedAt: string;
  sourceQueueItemId: string;
  thumbnailUrl: string;
  videoName: string;
  videoUrl: string;
  width: number;
}

export type GalleryView = 'images' | 'assets';

/** What the gallery needs to know about a project to group its boards: the id boards carry, and a name. */
export interface GalleryProjectRef {
  id: string;
  name: string;
}

export type GalleryOrderDir = 'ASC' | 'DESC';

export type GalleryBoardOrderBy = 'created_at' | 'board_name';

export type GalleryBoardKind = 'board' | 'uncategorized' | 'date';

export interface GalleryBoard {
  id: string;
  name: string;
  kind: GalleryBoardKind;
  imageCount: number;
  assetCount: number;
  /** Videos on the board, counted separately from `imageCount` by the backend. */
  videoCount: number;
  /** Asset-category (non-'general') videos on the board; uploaded videos are assets. */
  assetVideoCount: number;
  archived: boolean;
  coverImageName?: string | null;
  /** Set instead of `coverImageName` when the board's most recent item is a video. */
  coverVideoName?: string | null;
  coverThumbnailUrl?: string;
  /** ISO creation timestamp; absent for uncategorized and date virtual boards. */
  createdAt?: string | null;
  ownerName?: string | null;
  /**
   * The board's project; null is the Library. Members are ordinary boards; only the inbox is managed through it.
   */
  projectId: string | null;
  /** Its project's inbox: named after the project and only renamed, archived, moved or deleted through it. */
  isInbox: boolean;
  /** What the caller may do with a real board, as the server says. Absent for virtual boards. */
  access?: GalleryBoardAccess;
}

/** A caller's role on a board; each allows everything the ones before it allow. */
export type GalleryBoardRole = 'viewer' | 'contributor' | 'editor' | 'owner';

/** The role every other account gets on a board. */
export type GalleryGeneralAccess = 'restricted' | 'viewer' | 'contributor';

/** What a caller can do to a board as a whole. */
export type GalleryBoardAction =
  | 'read'
  | 'add_media'
  | 'manage_items'
  | 'rename'
  | 'set_cover'
  | 'archive'
  | 'set_general_access'
  | 'move'
  | 'delete'
  | 'manage_members'
  | 'transfer';

/** A role given to one person; the owner's is not one. */
export type GalleryMemberRole = Exclude<GalleryBoardRole, 'owner'>;

/** Another account as the server shows it to the caller; `email` only where the caller may see it. */
export interface GalleryPerson {
  userId: string;
  displayName: string;
  email: string | null;
  isActive: boolean;
}

export interface GalleryBoardMember {
  person: GalleryPerson;
  role: GalleryMemberRole;
}

/** Who a board belongs to (null once that account is deleted) and whom it is shared with, earliest first. */
export interface GalleryBoardMembers {
  owner: GalleryPerson | null;
  members: GalleryBoardMember[];
}

export interface GalleryBoardAccess {
  /** The caller's own role, for display; null when only admin rights give access. Gate on `actions`. */
  role: GalleryBoardRole | null;
  /** The board actions the caller may take. An array, not a set, so query caches share it structurally. */
  actions: readonly GalleryBoardAction[];
  /** Admin rights give the caller more than `role` does. */
  adminOverride: boolean;
  generalAccess: GalleryGeneralAccess;
}

export interface GalleryImage extends GeneratedImageContract {
  boardId: string;
  imageCategory: 'general' | 'control' | 'mask' | 'user' | 'other';
  starred: boolean;
  /** Whether the image embeds the workflow that made it. Image records say; the mixed-media items listing does not, so grid images leave it unset. */
  hasWorkflow?: boolean;
}

export type GalleryMediaMetadata = Record<string, unknown>;

export type GalleryImageMetadata = GalleryMediaMetadata;

/**
 * Per-name outcome of a bulk delete. The backend deletes each name independently, so a request can partly succeed and
 * callers must evict only what actually went away.
 */
export interface GalleryDeletionResult {
  deletedImageNames: string[];
  failedImageNames: string[];
}

/**
 * Authoritative outcome of deleting a board. Deleting the board with its contents reports deleted/failed media;
 * retaining its contents reports the removed board relationships instead.
 */
export interface GalleryBoardDeletionResult {
  boardId: string;
  deletedBoardImageNames: string[];
  deletedBoardVideoNames: string[];
  deletedImageNames: string[];
  deletedVideoNames: string[];
  failedImageNames: string[];
  failedVideoNames: string[];
}

export interface GalleryImagesPage {
  images: GalleryImage[];
  total: number;
}
