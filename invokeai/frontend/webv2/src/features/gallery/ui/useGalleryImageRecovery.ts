import {
  getGalleryImageNameFromUrl,
  getGalleryImageRecoveryRevision,
  getRecoveredGalleryImageUrl,
  isGalleryImageMissing,
  reportGalleryImageFailure,
  subscribeGalleryImageMissing,
  subscribeGalleryImageRecovery,
} from '@features/gallery/data/imageRecovery';
import { ImageOffIcon } from 'lucide-react';
import { createElement, useCallback, useMemo, useState, useSyncExternalStore, type CSSProperties } from 'react';
import { useTranslation } from 'react-i18next';

interface ImageRecoveryState {
  /** The recovery revision current when the image failed; null once a later one reloaded it. */
  failedAt: number | null;
  /** The recovery revision in the image's URL. */
  revision: number;
  url: string;
}

/** Whether the server says the image's file is gone; null names no image. Shared by every surface showing it. */
export const useIsGalleryImageMissing = (imageName: string | null): boolean => {
  const getIsMissing = useCallback(() => isGalleryImageMissing(imageName), [imageName]);
  const subscribe = useCallback(
    (listener: () => void) => subscribeGalleryImageMissing(listener, imageName),
    [imageName]
  );

  return useSyncExternalStore(subscribe, getIsMissing, getIsMissing);
};

/**
 * The `src` for an image element showing the gallery image at `url`, and its `onError`. A failed image reloads once
 * when the shared probe sees the server serve images again (an image move answers 409 until it ends). The state belongs
 * to `url` alone: an element handed another image, as index-keyed slots are, starts from its plain URL. `isMissing` is
 * true once the server answered 410 for the image (any of its URLs): the image's record exists, its file does not.
 */
export const useGalleryImageRecovery = (url: string): { isMissing: boolean; onError: () => void; src: string } => {
  const recoveryRevision = useSyncExternalStore(
    subscribeGalleryImageRecovery,
    getGalleryImageRecoveryRevision,
    getGalleryImageRecoveryRevision
  );
  const imageName = useMemo(() => getGalleryImageNameFromUrl(url), [url]);
  const isMissing = useIsGalleryImageMissing(imageName);
  const [state, setState] = useState<ImageRecoveryState | null>(null);
  const own = state?.url === url ? state : null;
  let revision = own?.revision ?? 0;

  if (own && own.failedAt !== null && recoveryRevision > own.failedAt) {
    // Pin the reload to the revision that recovered it, so later recoveries of other images leave this one alone.
    revision = recoveryRevision;
    setState({ failedAt: null, revision, url });
  }

  const src = useMemo(() => getRecoveredGalleryImageUrl(url, revision), [revision, url]);
  const onError = useCallback(() => {
    setState({ failedAt: getGalleryImageRecoveryRevision(), revision, url });
    reportGalleryImageFailure(url, revision);
  }, [revision, url]);

  return { isMissing, onError, src };
};

const MISSING_STAND_IN_STYLE = {
  alignItems: 'center',
  background: 'var(--chakra-colors-bg-muted)',
  color: 'var(--chakra-colors-fg-muted)',
  display: 'flex',
  height: '100%',
  justifyContent: 'center',
  width: '100%',
} as const;

/**
 * A compact, non-interactive thumbnail for surfaces outside the grid (filmstrip, deletion dialog, recent outputs). It
 * reports failures to the shared recovery probe and shows an icon in place of an image whose file the server says is
 * gone. An empty `alt` marks the thumbnail decorative; its stand-in is then hidden from assistive technology too.
 * Kept in this module, without JSX, so the Launchpad and the editor load no module they did not already load.
 */
export const GalleryThumbnailImage = ({
  alt,
  loading,
  style,
  url,
}: {
  alt: string;
  loading?: 'eager' | 'lazy';
  style?: CSSProperties;
  url: string;
}) => {
  const { t } = useTranslation();
  const { isMissing, onError, src } = useGalleryImageRecovery(url);

  if (isMissing) {
    return createElement(
      'div',
      alt === ''
        ? { 'aria-hidden': true, style: MISSING_STAND_IN_STYLE }
        : {
            'aria-label': t('widgets.gallery.missingFile.labelled', { label: alt }),
            role: 'img',
            style: MISSING_STAND_IN_STYLE,
          },
      createElement(ImageOffIcon, { 'aria-hidden': true, size: 16 })
    );
  }

  return createElement('img', { alt, draggable: false, loading, onError, src, style });
};
