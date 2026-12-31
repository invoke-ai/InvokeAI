import type { AccountScope } from '@platform/state/accountLifecycle';

import { captureAccountScope, isAccountScopeCurrent } from '@platform/state/accountLifecycle';
import { absolutizeApiUrl } from '@platform/transport/http';

/** Gathers a screen's failures into one probe. */
const GALLERY_IMAGE_PROBE_FIRST_DELAY_MS = 2_000;
/** 409 mid-move, or down restarting; the last delay repeats. */
const GALLERY_IMAGE_PROBE_BUSY_DELAYS_MS: readonly number[] = [15_000, 30_000];
/** Requests in flight once the server has answered definitively; until then one, as a move answers every URL alike. */
const GALLERY_IMAGE_PROBE_CONCURRENCY = 4;

interface ImageRecoveryProbe {
  /** Oldest first, each with its failed load's recovery revision (0: plain URL). */
  readonly failed: Map<string, number>;
  /** Since the last success; picks the next wait. */
  busyAnswers: number;
  inFlight: boolean;
  /** The server's last answer was definitive (not a wait), so the failed URLs can be classified in parallel. */
  isResponsive: boolean;
  readonly owner: AccountScope;
  timer: ReturnType<typeof setTimeout> | null;
  visibilityListener: (() => void) | null;
}

// This module is loaded by both routes (it is in `ROUTE_SHARED_MODULES`), so it must not import the gallery's
// `core/imagePaths` and `data/imageUrls`: those sit in the lazy backend chunk, which would then load at startup. The
// recovery test pins these two against them.
const IMAGE_MEDIA_URL = /\/api\/v1\/images\/i\/([^/?#]+)\/(?:thumbnail|full)(?:[?#]|$)/;

/** The image a thumbnail or full-image URL (a recovery or refresh query included) belongs to; null for any other URL. */
export const getGalleryImageNameFromUrl = (url: string): string | null => {
  const encodedName = IMAGE_MEDIA_URL.exec(url)?.[1];

  try {
    return encodedName ? decodeURIComponent(encodedName) : null;
  } catch {
    return null;
  }
};

const getFullImageUrl = (name: string): string => absolutizeApiUrl(`/api/v1/images/i/${encodeURIComponent(name)}/full`);

let probe: ImageRecoveryProbe | null = null;
let recoveryRevision = 0;
const recoveryListeners = new Set<() => void>();
/**
 * Images the server answered 410 for, in one account's lifetime. Keyed by name: a tile's thumbnail and the Preview's
 * full image are different URLs of one missing file.
 */
const missingNames = new Set<string>();
let missingOwner: AccountScope | null = null;
const missingListeners = new Set<() => void>();
/** How many mounted components read each name: only those are worth asking about again. */
const missingReaders = new Map<string, number>();
let missingVisibilityListener: (() => void) | null = null;
let isRecheckingMissing = false;

/**
 * The server has the image's record but not its file. Stays so until a later answer says otherwise: the tab becoming
 * visible again, or a deletion started from the placeholder, asks again.
 */
export const isGalleryImageMissing = (name: string | null): boolean =>
  name !== null && missingOwner !== null && isAccountScopeCurrent(missingOwner) && missingNames.has(name);

/**
 * Subscribes to changes of the missing marks for one image. A name with no subscriber left is dropped at the next
 * re-check instead of being asked about for the rest of the account's lifetime.
 */
export const subscribeGalleryImageMissing = (listener: () => void, name: string | null = null): (() => void) => {
  missingListeners.add(listener);
  if (name !== null) {
    missingReaders.set(name, (missingReaders.get(name) ?? 0) + 1);
  }

  return () => {
    missingListeners.delete(listener);
    if (name !== null) {
      const remaining = (missingReaders.get(name) ?? 1) - 1;

      if (remaining > 0) {
        missingReaders.set(name, remaining);
      } else {
        missingReaders.delete(name);
      }
    }
  };
};

const notifyMissing = (): void => missingListeners.forEach((listener) => listener());

const forgetMissingOwner = (owner: AccountScope): void => {
  if (missingOwner !== owner) {
    return;
  }
  missingOwner = null;
  missingNames.clear();
  if (missingVisibilityListener !== null) {
    document.removeEventListener('visibilitychange', missingVisibilityListener);
    missingVisibilityListener = null;
  }
  notifyMissing();
};

const clearMissing = (name: string): void => {
  if (missingNames.delete(name)) {
    notifyMissing();
  }
};

const markMissing = (owner: AccountScope, name: string): void => {
  if (missingOwner !== owner) {
    forgetMissingOwner(missingOwner ?? owner);
    missingOwner = owner;
    owner.signal.addEventListener('abort', () => forgetMissingOwner(owner), { once: true });
    // A remounted drive heals without a reload: asked again whenever the tab comes back.
    missingVisibilityListener = () => {
      if (document.visibilityState === 'visible') {
        void recheckMissing(owner);
      }
    };
    document.addEventListener('visibilitychange', missingVisibilityListener);
  }
  if (!missingNames.has(name)) {
    missingNames.add(name);
    notifyMissing();
  }
};

const recheckMissing = async (owner: AccountScope): Promise<void> => {
  if (isRecheckingMissing) {
    return;
  }
  isRecheckingMissing = true;
  try {
    // Marks nothing renders any more (scrolled away, another board) are forgotten: a screen that shows them again
    // finds them out afresh, and a tab hidden and shown many times never asks about every name it ever saw.
    const names = [...missingNames].filter((name) => {
      if (missingReaders.has(name)) {
        return true;
      }
      missingNames.delete(name);
      return false;
    });
    const isCurrent = () => missingOwner === owner && isAccountScopeCurrent(owner);
    for (let start = 0; start < names.length && isCurrent(); start += GALLERY_IMAGE_PROBE_CONCURRENCY) {
      const waits = await Promise.all(
        names.slice(start, start + GALLERY_IMAGE_PROBE_CONCURRENCY).map(async (name) => {
          const answer = await readAnswer(getFullImageUrl(name), owner.signal, 'HEAD');

          if (answer !== 'wait' && answer !== 'missing' && isCurrent()) {
            clearMissing(name);
          }
          return answer === 'wait';
        })
      );

      if (waits.includes(true)) {
        // A move or restart (409, 5xx, no answer) says nothing about the file: keep the marks rather than flicker
        // placeholders into broken tiles, and ask again when the tab is next shown.
        break;
      }
    }
  } finally {
    isRecheckingMissing = false;
  }
};

/**
 * Asks the server about the image's original once more, before something irreversible is done to a record shown as
 * missing. Only `missing` (410) says it still is. A definitive answer other than 410 clears the mark, so the image
 * reloads; a wait answer (busy, down, timeout) keeps it. The caller must not delete either way: `available` when the file
 * is served again, `unknown` when the server is busy, down or does not know the image, the account changed, or
 * `timeoutMs` ran out.
 */
export const confirmGalleryImageStillMissing = async (
  name: string,
  timeoutMs?: number
): Promise<'available' | 'missing' | 'unknown'> => {
  const owner = captureAccountScope();
  const controller = new AbortController();
  const abort = () => controller.abort();
  const timer = timeoutMs === undefined ? null : setTimeout(abort, timeoutMs);

  owner.signal.addEventListener('abort', abort, { once: true });
  const answer = await readAnswer(getFullImageUrl(name), controller.signal, 'HEAD').finally(() => {
    if (timer !== null) {
      clearTimeout(timer);
    }
    owner.signal.removeEventListener('abort', abort);
  });

  if (!isAccountScopeCurrent(owner)) {
    return 'unknown';
  }
  if (answer === 'missing') {
    markMissing(owner, name);
    return 'missing';
  }
  if (answer === 'wait') {
    // A busy or hung server (409, 5xx, no answer, timeout) says nothing about the file: keep the mark, as the
    // visibility re-check does, so the placeholder does not turn into a stuck broken thumbnail.
    return 'unknown';
  }
  clearMissing(name);
  return answer === 'served' ? 'available' : 'unknown';
};

/** Images that failed before the latest rise reload. */
export const getGalleryImageRecoveryRevision = (): number => recoveryRevision;

export const subscribeGalleryImageRecovery = (listener: () => void): (() => void) => {
  recoveryListeners.add(listener);
  return () => recoveryListeners.delete(listener);
};

export const getRecoveredGalleryImageUrl = (url: string, revision: number): string => {
  if (revision === 0) {
    return url;
  }

  const recoveredUrl = new URL(url, window.location.href);
  recoveredUrl.searchParams.set('gallery_image_recovery', String(revision));
  return recoveredUrl.toString();
};

const clearWait = (current: ImageRecoveryProbe): void => {
  if (current.timer !== null) {
    clearTimeout(current.timer);
    current.timer = null;
  }
  if (current.visibilityListener !== null) {
    document.removeEventListener('visibilitychange', current.visibilityListener);
    current.visibilityListener = null;
  }
};

const dropProbe = (current: ImageRecoveryProbe): void => {
  clearWait(current);
  if (probe === current) {
    probe = null;
  }
};

const schedule = (current: ImageRecoveryProbe, delayMs: number): void => {
  current.timer = setTimeout(() => {
    current.timer = null;
    // Paused while hidden; runs as soon as the tab is shown.
    if (document.visibilityState === 'hidden') {
      current.visibilityListener = () => {
        if (document.visibilityState !== 'hidden') {
          clearWait(current);
          void runProbe(current);
        }
      };
      document.addEventListener('visibilitychange', current.visibilityListener);
      return;
    }
    void runProbe(current);
  }, delayMs);
};

/** A move holds the files, or the server is restarting. */
const WAITING_STATUSES = new Set([409, 502, 503, 504]);

/** `missing`: 410, the record's file is gone. `other` will not change by waiting: refused, or a page in place of the image. */
const readAnswer = async (
  url: string,
  signal: AbortSignal,
  method: 'GET' | 'HEAD' = 'GET'
): Promise<'missing' | 'other' | 'served' | 'wait'> => {
  let response: Response;

  try {
    response = await fetch(url, { cache: 'no-store', method, signal });
  } catch {
    // No answer: a restarting server refuses connections. An owner abort lands here too; its probe is already dropped.
    return 'wait';
  }

  void response.body?.cancel().catch(() => undefined);
  if (WAITING_STATUSES.has(response.status)) {
    return 'wait';
  }
  if (response.status === 410) {
    return 'missing';
  }
  // A proxy's fallback or sign-in page is not the image served again.
  return response.ok && response.headers.get('content-type')?.startsWith('image/') ? 'served' : 'other';
};

const runProbe = async (current: ImageRecoveryProbe): Promise<void> => {
  const batch = [...current.failed].slice(0, current.isResponsive ? GALLERY_IMAGE_PROBE_CONCURRENCY : 1);

  if (batch.length === 0) {
    return;
  }

  current.inFlight = true;
  const answers = await Promise.all(batch.map(([url]) => readAnswer(url, current.owner.signal)));
  current.inFlight = false;

  if (probe !== current) {
    return;
  }

  let isRecovered = false;
  let isWaiting = false;

  for (const [index, [url, failedRevision]] of batch.entries()) {
    const answer = answers[index];

    if (answer === 'wait') {
      // Nothing announces a move's end to this tab; this failure was the server's, so the next success reloads it.
      current.failed.set(url, 0);
      isWaiting = true;
    } else if (answer === 'missing') {
      const name = getGalleryImageNameFromUrl(url);

      if (name !== null) {
        markMissing(current.owner, name);
      }
      current.failed.delete(url);
    } else {
      // Failed again after the server served it: broken, not waiting.
      isRecovered ||= answer === 'served' && (failedRevision === 0 || failedRevision < recoveryRevision);
      current.failed.delete(url);
    }
  }

  if (isRecovered) {
    current.failed.clear();
    current.busyAnswers = 0;
    current.isResponsive = false;
    recoveryRevision += 1;
    recoveryListeners.forEach((listener) => listener());
    return;
  }

  if (isWaiting) {
    const delays = GALLERY_IMAGE_PROBE_BUSY_DELAYS_MS;
    current.busyAnswers += 1;
    current.isResponsive = false;
    schedule(current, delays[Math.min(current.busyAnswers, delays.length) - 1] ?? 0);
    return;
  }

  // Every definitive answer (410, 404, a page, a non-fresh success) shows the server is not mid-move: the next round
  // follows at once. Once the failed map drains, a later failure starts one at a time again.
  if (current.failed.size > 0) {
    current.isResponsive = true;
    schedule(current, 0);
  } else {
    current.isResponsive = false;
  }
};

/**
 * An element cannot see why it failed, and during an image move the server answers 409 for minutes. One probe per
 * account asks with a request that sees the status; a success raises the revision so every failed image reloads once.
 */
export const reportGalleryImageFailure = (
  url: string,
  revision: number,
  owner: AccountScope = captureAccountScope()
): void => {
  if (!isAccountScopeCurrent(owner) || /^(?:blob|data):/i.test(url)) {
    return;
  }

  if (probe?.owner !== owner) {
    const created: ImageRecoveryProbe = {
      busyAnswers: 0,
      failed: new Map(),
      inFlight: false,
      isResponsive: false,
      owner,
      timer: null,
      visibilityListener: null,
    };
    owner.signal.addEventListener('abort', () => dropProbe(created), { once: true });
    probe = created;
  }

  // Elements sharing a URL may carry different revisions; a fresh failure among them must still recover.
  const reported = probe.failed.get(url);
  probe.failed.set(url, reported === undefined ? revision : Math.min(reported, revision));

  if (probe.timer === null && probe.visibilityListener === null && !probe.inFlight) {
    schedule(probe, GALLERY_IMAGE_PROBE_FIRST_DELAY_MS);
  }
};
