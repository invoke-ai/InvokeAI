import { contentEnd } from '@features/sequence/core/document';
import {
  lastFrame,
  type MonitorFrame,
  monitorFrame,
  type MonitorSource,
  nextLoopChange,
  playRange,
  stagedTakes,
} from '@features/sequence/core/monitor';
import { TICKS_PER_SECOND } from '@features/sequence/core/ticks';
import { frameTicks } from '@features/sequence/core/timelineGesture';
import { monitoredDocument, type TimelineStore } from '@features/sequence/core/timelineStore';
import { createExternalStoreCore } from '@platform/state/externalStoreCore';

export interface MonitorElements {
  image: HTMLImageElement;
  pictures: readonly [HTMLVideoElement, HTMLVideoElement];
  sound: HTMLAudioElement;
}

export interface MonitorMedia {
  imageUrl: (imageName: string) => string;
  /** Also tells the store the video's length and whether it has sound. Quiet: a failure is this player's notice. */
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
  /** How long its last seek took (seconds): a seek while playing lands that far behind the clock. */
  seekCost: number;
  /** When its running seek started (performance.now()); NaN for one issued before its metadata loaded, which is not timed. */
  seekSince: number;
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
/**
 * Sound further than this from the clock (seconds) is sought to it. Above the ~80 ms an audio element's clock reads
 * behind its picture, within the ~125 ms late sound stays in sync to the eye.
 */
const SOUND_DRIFT = 0.12;
/** After its first correction per key, sound is re-synced at most this often (ms), so drift never builds a seek loop. */
const SOUND_RESYNC_MS = 2000;
/** A sound correction aims at most this far (seconds) past the clock, whatever its last seek cost. */
const MAX_SOUND_AIM = 0.5;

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
  /** Counts the user's seeks, plays and take highlights: a source that failed is retried once per each, not every frame. */
  let seekGeneration = 0;
  let refresh = () => {};
  const monitored = () => monitoredDocument(store.getSnapshot());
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
            store.markUnplayable(videoName);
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
        seekCost: 0,
        seekSince: 0,
        target: 0,
      };
      el.muted = el !== sound;
      el.addEventListener(
        'error',
        () => {
          if (held.name !== null) {
            held.failedIn = seekGeneration;
            // The sound element also refuses a video without sound, whose picture plays.
            if (held !== audio) {
              store.markUnplayable(held.name);
            }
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
            held.seekSince = el.readyState >= HTMLMediaElement.HAVE_METADATA ? performance.now() : Number.NaN;
            return;
          }
          if (!Number.isNaN(held.seekSince)) {
            held.seekCost = (performance.now() - held.seekSince) / 1000;
          }
          if (held.awaiting && !el.seeking && Math.abs(el.currentTime - held.target) < SEEK_TOLERANCE) {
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
    let upcoming: {
      doc: unknown;
      from: number;
      media: unknown;
      next: ReturnType<typeof nextLoopChange>;
      range: unknown;
    } | null = null;
    /**
     * Counts loop wraps; keys carry it, so the pass after a wrap is a new source to every slot even when it replays
     * the same clip, and is preloaded like the far side of a cut.
     */
    let lap = 0;
    /** The source a hidden slot is preloading, or null. */
    let preloading: string | null = null;
    const lapped = <S extends MonitorSource>(source: S, pass: number): S => ({
      ...source,
      key: `${pass}/${source.key}`,
    });
    const frameAt = (t: number, pass = lap): MonitorFrame => {
      const { picture, sound } = monitorFrame(monitored(), t, store.getSnapshot().mediaTicks);
      return {
        picture: picture?.kind === 'video' ? lapped(picture, pass) : picture,
        sound: sound && lapped(sound, pass),
      };
    };
    /** The range playback repeats, or null when it plays through. */
    const looping = () => (store.getSnapshot().loop ? playRange(monitored()) : null);

    /**
     * Where unlooped playback stops short of the content's end: at out, unless it started or was sought past it. A
     * preview stops where its take does, also if an edit then adds content after it.
     */
    let stopAt: number | null = null;
    const aimStop = (t: number, margin = 0) => {
      const document = monitored();
      const range = playRange(document);
      const isPreview = !!store.getSnapshot().audition?.document;
      stopAt = range && (isPreview || (range.end < contentEnd(document) && range.end - t > margin)) ? range.end : null;
    };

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
        // A seek before the metadata loads waits for the load, which a seek while playing does not.
        held.seekSince = held.el.readyState >= HTMLMediaElement.HAVE_METADATA ? performance.now() : Number.NaN;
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
        held.seekCost = 0;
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
      const { playhead } = store.getSnapshot();
      const { picture } = frameAt(playhead);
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

    const nextChange = (t: number) => {
      const document = monitored();
      const { mediaTicks } = store.getSnapshot();
      const range = looping();
      const fresh =
        upcoming &&
        upcoming.doc === document &&
        upcoming.media === mediaTicks &&
        upcoming.range === `${range?.start}:${range?.end}` &&
        upcoming.from <= t &&
        (upcoming.next === null || t < upcoming.next.at);
      if (!fresh) {
        upcoming = {
          doc: document,
          from: t,
          media: mediaTicks,
          next: nextLoopChange(document, t, range, mediaTicks),
          range: `${range?.start}:${range?.end}`,
        };
      }
      return upcoming!.next;
    };

    /**
     * Playing: what shows and sounds at `t`, and the next picture preloaded ahead of its cut. Returns the key of a
     * picture source that is due but not ready, so the clock holds for it.
     */
    const present = (t: number): string | null => {
      const frame = frameTicks(monitored());
      const { picture, sound: heard } = frameAt(t);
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
        next !== null && next.at - t < PRELOAD_TICKS ? frameAt(next.shows, lap + Number(next.wraps)).picture : null;
      let comingKey: string | null = null;
      // The slot already loading the next source keeps it, even where a gap left nothing on show.
      const idle =
        slots.find((candidate) => candidate !== target && coming !== null && candidate.key === coming.key) ??
        slots.find((candidate) => candidate !== target && candidate !== visible);
      if (coming?.kind === 'video' && next !== null && idle && target?.key !== coming.key) {
        comingKey = coming.key;
        // Read from a little before the cut, so the frame on the cut is the cut's own; never before its in-point.
        const seekTo = Math.max(coming.from, coming.at - LEAD_FRAMES * frame);
        // The same mapping can be wanted from another point, as when the in mark moves while looping.
        if (idle.key !== coming.key || (idle.pending ?? idle.target) !== seekTo / TICKS_PER_SECOND) {
          assign(idle, coming, next.shows, seekTo);
        }
        if (seekTo < coming.at && next.at - t <= coming.at - seekTo) {
          start(idle);
        }
      }
      preloading = comingKey;
      if (coming?.kind === 'image') {
        void decode(coming.imageName);
      }
      for (const held of slots) {
        if (held !== target && (comingKey === null || held.key !== comingKey)) {
          halt(held);
        }
      }

      if (heard) {
        audio.el.volume = heard.volume;
      }
      if (!heard) {
        // The clock runs on without it, so the same sound coming back is sought anew.
        halt(audio);
        audio.key = null;
      } else if (due) {
        halt(audio);
      } else if (audio.key !== heard.key) {
        if (assign(audio, heard, t)) {
          start(audio);
        }
      } else {
        const drift = Math.abs(toTicks(audio.el.currentTime) - heard.at);
        // Past the end of its sound (shorter than the clip) there is nothing to seek to.
        const audible = !audio.el.ended && heard.at < toTicks(audio.el.duration);
        // A seek in a long-GOP file takes hundreds of ms and lands that far behind, so it is aimed where the clock will
        // be when it lands; past the first per key, corrections are spaced out so they never chain into a seek loop.
        // A paused element (sound refused) is not re-sought; it would only seek every resync.
        if (
          audible &&
          !audio.el.paused &&
          !audio.el.seeking &&
          audio.el.readyState >= 2 &&
          drift > toTicks(SOUND_DRIFT) &&
          (audio.corrected !== audio.key || performance.now() - audio.seekSince > SOUND_RESYNC_MS)
        ) {
          audio.corrected = audio.key;
          // Capped and kept before its end: an aim past the end would end the element, silent for the rest of the clip.
          const aim = heard.at + toTicks(Math.min(audio.seekCost, MAX_SOUND_AIM));
          seek(audio, Math.min(aim, toTicks(audio.el.duration) - frame));
        }
        start(audio);
      }
      notify(picture?.kind === 'image' ? 'image' : target, heard ? audio : null);
      return due;
    };

    const drive = (t: number) => {
      // Floored: rounded, a tick just short of a take's end would leave its extent, which ends its preview.
      driven = Math.max(0, Math.floor(t));
      store.setPlayhead(driven, true);
    };

    const tick = (now: number) => {
      frameRequest = requestAnimationFrame(tick);
      const document = monitored();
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
        if (frameAt(fromElement).picture?.key === shown.key) {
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
      const range = looping();
      // Where the outgoing picture's last frame is, which a wrap does not continue from.
      let outgoingAt = t;
      if (range && t >= range.end) {
        // The wrap is a cut to the range's start: the next lap's sources, preloaded ahead of it, take over.
        lap += 1;
        outgoingAt = range.end;
        t = range.start;
        wait = null;
        gaveUp = null;
        rearmCorrection();
      }
      anchor = { now, t };
      if (!range && stopAt !== null && t >= stopAt) {
        drive(lastFrame(document, stopAt));
        pause();
        return;
      }
      const end = contentEnd(document);
      if (t >= end) {
        // On the last frame, or where the playhead already is within it: it never steps back, nor onto
        // the end, where there is no picture.
        drive(Math.min(Math.max(driven, lastFrame(document)), end - 1));
        pause(false);
        return;
      }
      drive(t);
      // Moving the playhead can end a preview, and playback with it.
      if (!ui.getSnapshot().playing) {
        return;
      }
      const due = present(t);
      if (!due) {
        wait = null;
      } else if (wait?.key !== due) {
        // The wait counts from when the clock first held, whatever the due source becomes meanwhile.
        if (!wait && visible && visible !== 'image' && visible.key !== null) {
          // The outgoing picture holds its last frame, not one past its out-point.
          halt(visible);
          seek(visible, outgoingAt - frame + visible.offset);
        }
        wait = { at: wait?.at ?? t, key: due, since: wait?.since ?? now };
      }
    };

    /** A seek or a new play may leave a slot lagging again, with the same key: it gets its one correction again. */
    const rearmCorrection = () => [...slots, audio].forEach((held) => (held.corrected = null));
    /** Every element takes its source again, and the clock waits for it: what each holds is at another time. */
    const reload = () => [...slots, audio].forEach((held) => (held.key = null));
    const play = () => {
      const document = monitored();
      const { playhead } = store.getSnapshot();
      const range = playRange(document);
      if (ui.getSnapshot().playing || !range) {
        return;
      }
      // From the playhead inside the range; from its start outside it, or on its last frame, where playback stops.
      const t = playhead >= range.start && playhead < lastFrame(document, range.end) ? playhead : range.start;
      // This click lets sound start, so a refused sound element is asked again.
      ui.patchSnapshot({ playing: true, soundBlocked: false });
      rearmCorrection();
      seekGeneration += 1;
      [...slots, audio].filter(failed).forEach((held) => (held.key = null));
      lookUpTakes(true);
      if (t !== playhead) {
        reload();
      }
      wait = null;
      gaveUp = null;
      aimStop(t);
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
        const frame = frameTicks(monitored());
        store.setPlayhead(Math.floor(store.getSnapshot().playhead / frame) * frame, true);
      }
      still();
    };

    // Ahead of their cut, and under another track's picture too, as their sound plays there: `videoUrl` reports it.
    const lookUpTakes = (retries: boolean) => {
      const { chosenTakes, document, mediaSound } = store.getSnapshot();
      for (const { videoName } of stagedTakes(document, chosenTakes)) {
        if (mediaSound[videoName] !== null) {
          urlOf(videoName);
        } else if (retries) {
          // Looked up anew even when its URL is known: only the lookup takes the mark off.
          urls.delete(videoName);
          urlOf(videoName);
        }
      }
    };
    lookUpTakes(true);
    let seen = store.getSnapshot();
    const unsubscribe = store.subscribe(() => {
      const state = store.getSnapshot();
      const [before, document] = [monitoredDocument(seen), monitoredDocument(state)];
      const auditionStarts = !seen.audition?.document && !!state.audition?.document;
      const auditionEnds = !!seen.audition?.document && !state.audition?.document;
      const moved = state.playhead !== seen.playhead;
      const marked = document.inOut !== before.inOut;
      const changed = moved || document !== before || state.mediaTicks !== seen.mediaTicks;
      const highlighted = state.chosenTakes !== seen.chosenTakes;
      if (highlighted || state.document !== seen.document) {
        seekGeneration += Number(highlighted);
        lookUpTakes(highlighted);
      }
      seen = state;
      const playing = ui.getSnapshot().playing;
      const userSeek = auditionStarts || (moved && (!playing || state.playhead !== driven));
      if (userSeek) {
        seekGeneration += 1;
        rearmCorrection();
      }
      if (auditionStarts) {
        cancelAnimationFrame(frameRequest);
        ui.patchSnapshot({ playing: false });
        reload();
        play();
      } else if (auditionEnds && playing) {
        pause();
      } else if (!playing) {
        if (changed) {
          still();
        }
      } else if (userSeek) {
        // A seek while playing: the clock jumps there, every element reloads its source and the clock waits for it.
        anchor = { now: performance.now(), t: state.playhead };
        wait = null;
        gaveUp = null;
        aimStop(state.playhead);
        reload();
      } else {
        if (document !== before) {
          // A hidden slot is at another time than the clock, so a take highlighted again must not play on from there;
          // the next picture and the one the clock waits for are where they should be.
          slots
            .filter((held) => held !== visible && held.key !== preloading && held.key !== wait?.key)
            .forEach((held) => (held.key = null));
        }
        if (marked) {
          // Out marked at the playhead ends with the frame on show: playback goes on rather than stop under the key.
          aimStop(state.playhead, frameTicks(document));
        }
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
