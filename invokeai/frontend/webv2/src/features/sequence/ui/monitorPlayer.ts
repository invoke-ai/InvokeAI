import type { TimelineStore } from '@features/sequence/core/timelineStore';

import { contentEnd } from '@features/sequence/core/document';
import { lastFrame, type MonitorSource, monitorFrame, nextPictureChange } from '@features/sequence/core/monitor';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { frameTicks } from '@features/sequence/core/timelineGesture';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';

export interface MonitorElements {
  image: HTMLImageElement;
  pictures: readonly [HTMLVideoElement, HTMLVideoElement];
  sound: HTMLAudioElement;
}

export interface MonitorMedia {
  imageUrl: (imageName: string) => string;
  videoUrl: (videoName: string) => Promise<string | null>;
}

export interface MonitorState {
  /** A source that will not play; the clock runs on over it as over black. */
  notice: string | null;
  playing: boolean;
  /** The browser refused to start sound without a click; the picture plays on. */
  soundBlocked: boolean;
}

/** One media element and the source it holds: `offset` is source ticks minus sequence ticks while it plays. */
interface Slot {
  /** Waiting for the frame its last assignment seeks to. */
  awaiting: boolean;
  /** The key it was last sought forward for, lagging the clock: once per key, as a seek's own delay can exceed it. */
  corrected: string | null;
  el: HTMLMediaElement;
  /** The seek generation it failed in, null while it plays; a later user seek retries it once. */
  failedIn: number | null;
  key: string | null;
  /** Its time at the last animation frame, to tell a stalled element from a playing one. */
  lastTime: number;
  name: string | null;
  offset: number;
  /** A seek asked for while one runs; the latest wins. */
  pending: number | null;
  /** Asked to play since it was last assigned or paused, so a refused play() is not retried every frame. */
  playRequested: boolean;
  /** The frame its last assignment seeks to is decoded, so it can be shown without a held or stale frame. */
  ready: boolean;
  /** Seconds its latest seek asked for; a `seeked` that lands elsewhere is an older seek's. */
  target: number;
}

/** The next source loads this long before its cut. */
const PRELOAD_TICKS = 2 * TICKS_PER_SECOND;
/** The prototype's lead: a preloaded element started this many frames early shows the cut frame on the cut. */
const LEAD_FRAMES = 2;
/** The clock waits this long for a source that is not ready at its cut, then plays on over black. */
const MAX_WAIT_MS = 1000;
/** A seek lands within this of its target (seconds). */
const SEEK_TOLERANCE = 0.02;

const toTicks = (seconds: number) => seconds * TICKS_PER_SECOND;

/**
 * Plays the timeline's content into two picture elements (one shown, one loading the next source) and one sound
 * element. While playing it drives the store's playhead each animation frame; while paused it follows the playhead.
 */
export const createMonitorPlayer = (store: TimelineStore, media: MonitorMedia) => {
  const ui = createExternalStoreCore<MonitorState>({ notice: null, playing: false, soundBlocked: false });
  const urls = new Map<string, string>();
  /** Videos whose lookup failed, by the seek generation it failed in. */
  const missing = new Map<string, number>();
  const resolving = new Set<string>();
  /** Counts the user's seeks: a source that failed is retried once per seek, not every frame. */
  let seekGeneration = 0;
  let refresh = () => {};
  let controls: { pause: () => void; play: () => void } | null = null;

  /** The URL of a video; null when it cannot be had; undefined while it is looked up (refreshes when known). */
  const urlOf = (videoName: string): string | null | undefined => {
    const url = urls.get(videoName);
    if (url !== undefined) {
      return url;
    }
    if (missing.get(videoName) === seekGeneration) {
      return null;
    }
    if (!resolving.has(videoName)) {
      resolving.add(videoName);
      void media
        .videoUrl(videoName)
        .catch(() => null)
        .then((found) => {
          resolving.delete(videoName);
          if (found) {
            urls.set(videoName, found);
          } else {
            missing.set(videoName, seekGeneration);
          }
          refresh();
        });
    }
    return undefined;
  };

  const attach = ({ image, pictures, sound }: MonitorElements) => {
    const listeners = new AbortController();
    const { signal } = listeners;
    let visible: Slot | 'image' | null = null;
    /** Paused: the slot to show once its frame is decoded. */
    let stillSlot: Slot | null = null;
    const show = (shown: Slot | 'image' | null) => {
      visible = shown;
      for (const held of slots) {
        held.el.style.visibility = held === shown ? 'visible' : 'hidden';
      }
      image.style.visibility = shown === 'image' ? 'visible' : 'hidden';
    };
    const markReady = (held: Slot) => {
      held.awaiting = false;
      held.ready = true;
      if (!ui.getSnapshot().playing && stillSlot === held) {
        show(held);
      }
    };
    const slot = (el: HTMLMediaElement): Slot => {
      const held: Slot = {
        awaiting: false,
        corrected: null,
        el,
        failedIn: null,
        key: null,
        lastTime: -1,
        name: null,
        offset: 0,
        pending: null,
        playRequested: false,
        ready: false,
        target: 0,
      };
      el.muted = el !== sound;
      el.addEventListener(
        'error',
        () => {
          if (held.name !== null) {
            held.failedIn = seekGeneration;
            refresh();
          }
        },
        { signal }
      );
      el.addEventListener(
        'seeked',
        () => {
          if (held.pending !== null) {
            el.currentTime = held.target = held.pending;
            held.pending = null;
          } else if (held.awaiting && !el.seeking && Math.abs(el.currentTime - held.target) < SEEK_TOLERANCE) {
            markReady(held);
          }
        },
        { signal }
      );
      // A new source read from its start decodes its first frame without a seek.
      el.addEventListener(
        'loadeddata',
        () => {
          if (held.awaiting && !el.seeking && held.pending === null) {
            markReady(held);
          }
        },
        { signal }
      );
      return held;
    };
    const slots = [slot(pictures[0]), slot(pictures[1])] as const;
    const audio = slot(sound);
    const failed = (held: Slot) => held.failedIn !== null;
    /** The still wanted, and the one the element holds once decoded; the old one stays up until then. */
    let imageName: string | null = null;
    let imageLoaded: string | null = null;
    /** The seek generation the wanted still failed in; a later user seek retries it once. */
    let imageFailedIn: number | null = null;
    const decoded = new Map<string, Promise<boolean>>();
    /** Stills whose decode failed, by seek generation: asked again (preloading each frame) only after a user seek. */
    const undecodable = new Map<string, number>();
    const decode = (name: string) => {
      if (undecodable.get(name) === seekGeneration) {
        return Promise.resolve(false);
      }
      if (!decoded.has(name)) {
        const loader = new Image();
        loader.src = media.imageUrl(name);
        const done = loader.decode().then(
          () => true,
          () => false
        );
        decoded.set(name, done);
        void done.then((ok) => {
          if (!ok) {
            decoded.delete(name);
            undecodable.set(name, seekGeneration);
          }
        });
      }
      return decoded.get(name)!;
    };
    let frameRequest = 0;
    let anchor = { now: 0, t: 0 };
    let driven = -1;
    /** Playing: the clock holds at `at` while the source `key` is not ready at its cut. */
    let wait: { at: number; key: string; since: number } | null = null;
    let gaveUp: string | null = null;
    let upcoming: { at: number | null; doc: unknown; from: number; media: unknown } | null = null;

    const halt = (held: Slot) => {
      held.el.pause();
      held.playRequested = false;
    };
    const seek = (held: Slot, ticks: number) => {
      const seconds = ticks / TICKS_PER_SECOND;
      if (held.el.seeking) {
        held.pending = seconds;
      } else {
        held.el.currentTime = held.target = seconds;
      }
    };
    /**
     * Points `held`, paused, at `source` at sequence tick `t`, read from `seekTo` (source ticks); false while its URL
     * is still being looked up.
     */
    const assign = (held: Slot, source: MonitorSource, t: number, seekTo = source.at): boolean => {
      const url = urlOf(source.videoName);
      if (url === undefined) {
        return false;
      }
      halt(held);
      const retry = held.failedIn !== null && held.failedIn !== seekGeneration;
      if (held.name !== source.videoName || retry) {
        held.name = source.videoName;
        held.failedIn = url === null ? seekGeneration : null;
        if (url === null) {
          held.el.removeAttribute('src');
        } else {
          held.el.src = url;
        }
      }
      held.key = source.key;
      held.offset = source.at - t;
      held.pending = null;
      held.ready = false;
      held.corrected = null;
      held.awaiting = true;
      seek(held, seekTo);
      return true;
    };
    const start = (held: Slot) => {
      // An ended element holds its last frame, as the render does past a source's end; play() would rewind it.
      if (held.playRequested || held.el.ended || failed(held)) {
        return;
      }
      held.playRequested = true;
      void held.el.play().catch((error: unknown) => {
        if (held === audio && error instanceof DOMException && error.name === 'NotAllowedError') {
          ui.patchSnapshot({ soundBlocked: true });
        }
      });
    };
    const showImage = (name: string) => {
      if (imageName !== name || (imageFailedIn !== null && imageFailedIn !== seekGeneration)) {
        imageName = name;
        imageFailedIn = null;
        void decode(name).then((ok) => {
          if (imageName !== name) {
            return;
          }
          imageFailedIn = ok ? null : seekGeneration;
          if (ok) {
            image.src = media.imageUrl(name);
            imageLoaded = name;
          }
          refresh();
        });
      }
      if (imageLoaded === name) {
        show('image');
      } else if (imageFailedIn !== null) {
        show(null);
      }
    };
    const notify = (shown: Slot | 'image' | null, heard: Slot | null) => {
      const picture =
        shown === 'image' ? (imageFailedIn !== null ? imageName : null) : shown && failed(shown) ? shown.name : null;
      ui.patchSnapshot({ notice: picture ?? (heard && failed(heard) ? heard.name : null) });
    };

    /** Paused: show the frame at the playhead; a new source shows black until its frame is decoded. */
    const still = () => {
      const { document, mediaTicks, playhead } = store.getSnapshot();
      const { picture } = monitorFrame(document, playhead, mediaTicks);
      [...slots, audio].forEach(halt);
      stillSlot = null;
      let shown: Slot | 'image' | null = null;
      if (picture?.kind === 'video') {
        // A slot already holding the video only seeks, the shown one first; loading a new source is slower.
        const held =
          [visible, ...slots].find(
            (candidate): candidate is Slot =>
              candidate !== null && candidate !== 'image' && candidate.name === picture.videoName
          ) ?? slots.find((candidate) => candidate !== visible)!;
        const same = held.key === picture.key;
        const wasReady = held.ready;
        if (!assign(held, picture, playhead)) {
          show(null);
        } else if (failed(held)) {
          shown = held;
          show(null);
        } else {
          shown = held;
          stillSlot = held;
          // The same source holds its decoded frame through the seek, and one still loading keeps the old picture
          // up; another source shows black until its frame is decoded.
          if (visible !== held && (!same || wasReady)) {
            show(same ? held : null);
          }
        }
      } else if (picture) {
        showImage(picture.imageName);
        shown = 'image';
      } else {
        show(null);
      }
      notify(shown, null);
    };

    const nextChange = (t: number): number | null => {
      const { document, mediaTicks } = store.getSnapshot();
      const fresh =
        upcoming &&
        upcoming.doc === document &&
        upcoming.media === mediaTicks &&
        upcoming.from <= t &&
        (upcoming.at === null || t < upcoming.at);
      if (!fresh) {
        upcoming = { at: nextPictureChange(document, t, mediaTicks), doc: document, from: t, media: mediaTicks };
      }
      return upcoming!.at;
    };

    /**
     * Playing: what shows and sounds at `t`, and the next picture preloaded ahead of its cut. Returns the key of a
     * picture source that is due but not ready, so the clock holds for it.
     */
    const present = (t: number): string | null => {
      const { document, mediaTicks } = store.getSnapshot();
      const frame = frameTicks(document);
      const { picture, sound: heard } = monitorFrame(document, t, mediaTicks);
      let target: Slot | null = null;
      let due: string | null = null;
      if (picture?.kind === 'video') {
        // A slot already holding the source, the decoded one first.
        let held =
          slots.find((candidate) => candidate.key === picture.key && candidate.ready) ??
          slots.find((candidate) => candidate.key === picture.key);
        if (!held) {
          const idle = slots.find((candidate) => candidate !== visible)!;
          held = assign(idle, picture, t) ? idle : undefined;
        }
        target = held ?? null;
        if (held && failed(held)) {
          show(null);
        } else if (held && (held.ready || visible === held)) {
          start(held);
          show(held);
        } else if (gaveUp === picture.key) {
          if (held) {
            start(held);
          }
          show(null);
        } else {
          // The old picture holds until the new one's frame is decoded, and the clock with it.
          due = picture.key;
        }
      } else if (picture) {
        showImage(picture.imageName);
      } else {
        show(null);
      }

      const next = nextChange(t);
      const coming =
        next !== null && next - t < PRELOAD_TICKS ? monitorFrame(document, next, mediaTicks).picture : null;
      let comingKey: string | null = null;
      // The slot already loading the next source keeps it, even where a gap left nothing on show.
      const idle =
        slots.find((candidate) => candidate !== target && coming !== null && candidate.key === coming.key) ??
        slots.find((candidate) => candidate !== target && candidate !== visible);
      if (coming?.kind === 'video' && next !== null && idle && target?.key !== coming.key) {
        comingKey = coming.key;
        // Read from a little before the cut, so the frame on the cut is the cut's own; never before its in-point.
        const seekTo = Math.max(coming.from, coming.at - LEAD_FRAMES * frame);
        if (idle.key !== coming.key) {
          assign(idle, coming, next, seekTo);
        }
        if (seekTo < coming.at && next - t <= coming.at - seekTo) {
          start(idle);
        }
      }
      if (coming?.kind === 'image') {
        void decode(coming.imageName);
      }
      for (const held of slots) {
        if (held !== target && (comingKey === null || held.key !== comingKey)) {
          halt(held);
        }
      }

      if (!heard || due) {
        halt(audio);
      } else if (audio.key !== heard.key) {
        if (assign(audio, heard, t)) {
          start(audio);
        }
      } else {
        const drift = Math.abs(toTicks(audio.el.currentTime) - heard.at);
        // Past the end of its sound (shorter than the clip) there is nothing to seek to.
        const audible = !audio.el.ended && heard.at < toTicks(audio.el.duration);
        if (audible && !audio.el.seeking && audio.el.readyState >= 2 && drift > LEAD_FRAMES * frame) {
          seek(audio, heard.at);
        }
        start(audio);
      }
      notify(picture?.kind === 'image' ? 'image' : target, heard ? audio : null);
      return due;
    };

    const drive = (t: number) => {
      driven = Math.max(0, Math.round(t));
      store.setPlayhead(t);
    };

    const tick = (now: number) => {
      frameRequest = requestAnimationFrame(tick);
      const { document, mediaTicks } = store.getSnapshot();
      const frame = frameTicks(document);
      // An animation frame can be stamped before the anchor's performance.now().
      let t = anchor.t + toTicks(Math.max(0, now - anchor.now) / 1000);
      // During a clip its element is the clock while it plays on. In a gap, on a still, or while it stalls, the frame
      // clock is; an element lagging it is sought to it once.
      const shown = visible === 'image' ? null : visible;
      if (!wait && shown?.key && !failed(shown) && !shown.el.paused && !shown.el.seeking && shown.el.readyState >= 2) {
        const fromElement = toTicks(shown.el.currentTime) - shown.offset;
        const advanced = shown.el.currentTime !== shown.lastTime;
        shown.lastTime = shown.el.currentTime;
        if (monitorFrame(document, fromElement, mediaTicks).picture?.key === shown.key) {
          if (fromElement < t - LEAD_FRAMES * frame && shown.corrected !== shown.key) {
            shown.corrected = shown.key;
            seek(shown, t + shown.offset);
          } else if (advanced) {
            // Still lagging after its one correction, it drives; the clock holds (never steps back) until it catches up.
            t = fromElement;
          }
        }
      }
      if (wait) {
        if (now - wait.since < MAX_WAIT_MS) {
          t = wait.at;
        } else {
          gaveUp = wait.key;
        }
      } else {
        // Playback never steps back; only a user seek moves the anchor back.
        t = Math.max(t, anchor.t);
      }
      anchor = { now, t };
      const end = contentEnd(document);
      if (t >= end) {
        // On the last frame, or where the playhead already is within it: it never steps back.
        drive(Math.min(Math.max(driven, lastFrame(document)), end));
        pause(false);
        return;
      }
      drive(t);
      const due = present(t);
      if (!due) {
        wait = null;
      } else if (wait?.key !== due) {
        // The wait counts from when the clock first held, whatever the due source becomes meanwhile.
        if (!wait && visible && visible !== 'image' && visible.key !== null) {
          // The outgoing picture holds its last frame, not one past its out-point.
          halt(visible);
          seek(visible, t - frame + visible.offset);
        }
        wait = { at: wait?.at ?? t, key: due, since: wait?.since ?? now };
      }
    };

    /** A seek or a new play may leave a slot lagging again, with the same key: it gets its one correction again. */
    const rearmCorrection = () => slots.forEach((held) => (held.corrected = null));
    const play = () => {
      const { document, playhead } = store.getSnapshot();
      const stop = lastFrame(document);
      if (ui.getSnapshot().playing || contentEnd(document) === 0) {
        return;
      }
      const t = playhead >= stop ? 0 : playhead;
      // This click lets sound start, so a refused sound element is asked again.
      ui.patchSnapshot({ playing: true, soundBlocked: false });
      rearmCorrection();
      wait = null;
      gaveUp = null;
      drive(t);
      anchor = { now: performance.now(), t };
      present(t);
      frameRequest = requestAnimationFrame(tick);
    };
    const pause = (onGrid = true) => {
      if (!ui.getSnapshot().playing) {
        return;
      }
      cancelAnimationFrame(frameRequest);
      ui.patchSnapshot({ playing: false });
      wait = null;
      if (onGrid) {
        // Stops on the frame it shows, so frame steps and edits start from the sequence's grid.
        const { document, playhead } = store.getSnapshot();
        const frame = frameTicks(document);
        store.setPlayhead(Math.floor(playhead / frame) * frame);
      }
      still();
    };

    let seen = store.getSnapshot();
    const unsubscribe = store.subscribe(() => {
      const state = store.getSnapshot();
      const moved = state.playhead !== seen.playhead;
      const changed = moved || state.document !== seen.document || state.mediaTicks !== seen.mediaTicks;
      seen = state;
      const playing = ui.getSnapshot().playing;
      const userSeek = moved && (!playing || state.playhead !== driven);
      if (userSeek) {
        seekGeneration += 1;
        rearmCorrection();
      }
      if (!playing) {
        if (changed) {
          still();
        }
      } else if (userSeek) {
        // A seek while playing: the clock jumps there, every element reloads its source and the clock waits for it.
        anchor = { now: performance.now(), t: state.playhead };
        wait = null;
        gaveUp = null;
        [...slots, audio].forEach((held) => (held.key = null));
      }
    });
    // A hidden tab stops animation frames, which would freeze the clock under playing media.
    image.ownerDocument.addEventListener(
      'visibilitychange',
      () => {
        if (image.ownerDocument.visibilityState === 'hidden') {
          pause();
        }
      },
      { signal }
    );
    refresh = () => (ui.getSnapshot().playing ? undefined : still());
    controls = { pause, play };
    show(null);
    still();

    return () => {
      cancelAnimationFrame(frameRequest);
      unsubscribe();
      listeners.abort();
      refresh = () => {};
      controls = null;
      ui.patchSnapshot({ notice: null, playing: false, soundBlocked: false });
      for (const held of [...slots, audio]) {
        held.el.pause();
        held.el.removeAttribute('src');
        held.el.load();
      }
      image.removeAttribute('src');
    };
  };

  return {
    attach,
    getSnapshot: ui.getSnapshot,
    pause: () => controls?.pause(),
    play: () => controls?.play(),
    subscribe: ui.subscribe,
    toggle: () => (ui.getSnapshot().playing ? controls?.pause() : controls?.play()),
  };
};

export type MonitorPlayer = ReturnType<typeof createMonitorPlayer>;
