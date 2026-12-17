import type { BlendingType, Clip, Region, Transition } from '@features/sequence/core/document';
import type { FrameRate } from '@features/sequence/core/ticks';
import type { ChangeEvent, KeyboardEvent } from 'react';

import { Stack, Text, Textarea } from '@chakra-ui/react';
import { BLENDING_TYPES, isBlending } from '@features/sequence/core/document';
import {
  GAIN_DB_RANGE,
  setClipSound,
  setRegionEdge,
  setRegionPrompt,
  setTransitionDuration,
  setTransitionType,
  soundBlend,
  soundClipOf,
  transitionDurationBounds,
} from '@features/sequence/core/edits';
import { formatTimecode } from '@features/sequence/core/timelineScale';
import { Field } from '@platform/ui/Field';
import { ScrubberField, type ScrubberScale } from '@platform/ui/ScrubberField';
import { SegmentedControl } from '@platform/ui/SegmentedControl';
import { useCallback, useMemo, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';

import { TimecodeField } from './EdgeFields';
import { useTimeline, useTimelineEdit, useTimelineStore } from './TimelineContext';

/** Edits the selected clip's sound, transition or region beside the monitor. */
export const TimelineInspector = () => {
  const { t } = useTranslation();
  const shown = useTimeline((state) => state.inspector);
  const fps = useTimeline((state) => state.document.format?.fps ?? null);
  const selected = useTimeline(({ document: doc, selectedId }) => {
    const clip = doc.clips.find((candidate) => candidate.id === selectedId);
    if (clip) {
      const sound = soundClipOf(doc, clip);
      return { blend: sound && soundBlend(doc, sound), clip, kind: 'clip' as const, sound };
    }
    const transition = doc.transitions.find((candidate) => candidate.id === selectedId);
    const from = doc.clips.find((candidate) => candidate.id === transition?.fromClipId);
    const to = doc.clips.find((candidate) => candidate.id === transition?.toClipId);
    if (transition && from && to) {
      return { kind: 'transition' as const, transition };
    }
    const region = doc.regions.find((candidate) => candidate.id === selectedId);
    return region ? { kind: 'region' as const, region } : null;
  });
  if (!shown || !selected || !fps) {
    return null;
  }
  return (
    <Stack
      aria-label={t(`widgets.timeline.inspector.${selected.kind}`)}
      borderColor="border.subtle"
      borderLeftWidth="1px"
      flex="none"
      gap="3"
      overflowY="auto"
      p="3"
      role="group"
      w="64"
    >
      <Text fontSize="lg" fontWeight="semibold">
        {t(`widgets.timeline.inspector.${selected.kind}`)}
      </Text>
      {selected.kind === 'clip' ? (
        <ClipSound
          key={selected.clip.id}
          blend={selected.blend}
          clip={selected.clip}
          fps={fps}
          sound={selected.sound}
        />
      ) : selected.kind === 'transition' ? (
        <TransitionFields key={selected.transition.id} fps={fps} transition={selected.transition} />
      ) : (
        <RegionFields key={selected.region.id} fps={fps} region={selected.region} />
      )}
    </Stack>
  );
};

type FadeTarget = { id: string; fade: 'fadeIn' | 'fadeOut' };

/** Gain (dB) to track position: 0 dB two thirds along, about as many dB per pixel either side of it, -60..-12 dB squeezed. */
const GAIN_POINTS: readonly (readonly [number, number])[] = [
  [GAIN_DB_RANGE.min, 0],
  [-12, 0.4],
  [0, 2 / 3],
  [GAIN_DB_RANGE.max, 1],
];
/** Straight between the points; the end segments run on past them, so a drag beyond either end keeps increasing. */
const piecewise = (x: number, from: 0 | 1): number => {
  const to = 1 - from;
  const above = GAIN_POINTS.findIndex((point) => x < point[from]);
  const index = above === -1 ? GAIN_POINTS.length - 2 : Math.max(0, above - 1);
  const [a, b] = [GAIN_POINTS.at(index)!, GAIN_POINTS.at(index + 1)!];
  return a[to] + ((x - a[from]) / (b[from] - a[from])) * (b[to] - a[to]);
};
const GAIN_SCALE: ScrubberScale = { fromTrack: (track) => piecewise(track, 1), toTrack: (db) => piecewise(db, 0) };

const ClipSound = ({
  blend,
  clip,
  fps,
  sound,
}: {
  blend: ReturnType<typeof soundBlend> | undefined;
  clip: Clip;
  fps: FrameRate;
  sound: Clip | undefined;
}) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  // A drag shows its value as it goes and becomes one edit when it ends.
  const [draftGain, setDraftGain] = useState<number | null>(null);
  const commitGain = useCallback(
    (gainDb: number) => {
      setDraftGain(null);
      edit((doc) => setClipSound(doc, clip.id, { gainDb }));
    },
    [clip.id, edit]
  );
  const commitFade = useCallback(
    ({ fade, id }: FadeTarget, at: number) => edit((doc) => setClipSound(doc, id, { [fade]: at })),
    [edit]
  );
  const formatGain = useCallback((value: number) => t('widgets.timeline.inspector.gainValue', { value }), [t]);
  const soundId = sound?.id ?? '';
  const fadeTargets = useMemo(
    () => ({ fadeIn: { fade: 'fadeIn', id: soundId }, fadeOut: { fade: 'fadeOut', id: soundId } }) as const,
    [soundId]
  );

  if (!sound) {
    return (
      <Text color="fg.muted" fontSize="sm">
        {t('widgets.timeline.inspector.noSound')}
      </Text>
    );
  }
  return (
    <>
      {sound !== clip ? (
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.timeline.inspector.linkedSound')}
        </Text>
      ) : null}
      <ScrubberField
        defaultValue={0}
        formatValue={formatGain}
        label={t('widgets.timeline.inspector.gain')}
        max={GAIN_DB_RANGE.max}
        min={GAIN_DB_RANGE.min}
        scale={GAIN_SCALE}
        step={0.5}
        value={draftGain ?? sound.gainDb ?? 0}
        onChange={setDraftGain}
        onChangeEnd={commitGain}
      />
      {(['fadeIn', 'fadeOut'] as const).map((fade) => (
        <Field
          key={fade}
          helpText={blend?.[fade] === undefined ? undefined : t('widgets.timeline.inspector.fadeByTransition')}
          label={t(`widgets.timeline.inspector.${fade}`)}
        >
          <TimecodeField
            disabled={blend?.[fade] !== undefined}
            fps={fps}
            label={t(`widgets.timeline.inspector.${fade}`)}
            target={fadeTargets[fade]}
            ticks={blend?.[fade] ?? sound[fade] ?? 0}
            onCommit={commitFade}
          />
        </Field>
      ))}
    </>
  );
};

const TransitionFields = ({ fps, transition }: { fps: FrameRate; transition: Transition }) => {
  const { t } = useTranslation();
  const edit = useTimelineEdit();
  const typeOptions = useMemo(
    () => BLENDING_TYPES.map((value) => ({ label: t(`widgets.timeline.transitionTypes.${value}`), value })),
    [t]
  );
  const setType = useCallback(
    (type: string) => edit((doc) => setTransitionType(doc, transition.id, type as BlendingType)),
    [edit, transition.id]
  );
  const target = useMemo(() => ({ id: transition.id }), [transition.id]);
  const commitDuration = useCallback(
    ({ id }: { id: string }, at: number) =>
      edit((doc) => {
        // Typed past either end, the duration stops there, as a dragged region edge does.
        const bounds = transitionDurationBounds(doc, id);
        return setTransitionDuration(doc, id, bounds ? Math.min(bounds.max, Math.max(bounds.min, at)) : at);
      }),
    [edit]
  );

  if (!isBlending(transition)) {
    return (
      <>
        <Text fontSize="sm">{t(`widgets.timeline.transitionTypes.${transition.type}`)}</Text>
        <Text color="fg.muted" fontSize="sm">
          {t('widgets.timeline.inspector.generatedDuration', { duration: formatTimecode(transition.duration, fps) })}
        </Text>
      </>
    );
  }
  return (
    <>
      <Field label={t('widgets.timeline.inspector.type')}>
        <SegmentedControl
          ariaLabel={t('widgets.timeline.inspector.type')}
          options={typeOptions}
          value={transition.type}
          onChange={setType}
        />
      </Field>
      <Field label={t('widgets.timeline.inspector.duration')}>
        <TimecodeField
          fps={fps}
          label={t('widgets.timeline.inspector.duration')}
          target={target}
          ticks={transition.duration}
          onCommit={commitDuration}
        />
      </Field>
    </>
  );
};

type RegionEdge = { id: string; edge: 'start' | 'end' };

const RegionFields = ({ fps, region }: { fps: FrameRate; region: Region }) => {
  const { t } = useTranslation();
  const store = useTimelineStore();
  const edit = useTimelineEdit();
  const commitEdge = useCallback(
    ({ edge, id }: RegionEdge, at: number) => edit((doc) => setRegionEdge(doc, id, edge, at)),
    [edit]
  );
  // Typed text shows over the saved prompt until it is committed: on blur, or when the field goes with the selection.
  // The typed text with what commits it, taken as it is typed, so the ref below never changes and runs only on unmount.
  const [draft, setDraft] = useState<string | null>(null);
  const pending = useRef<{ commit: () => void; loads: number } | null>(null);
  const regionId = region.id;
  const changePrompt = useCallback(
    (event: ChangeEvent<HTMLTextAreaElement>) => {
      const prompt = event.currentTarget.value.trim();
      // An unchanged prompt makes no edit: the store leaves history alone.
      pending.current = {
        commit: () => edit((doc) => setRegionPrompt(doc, regionId, prompt)),
        loads: store.getSnapshot().loads,
      };
      setDraft(event.currentTarget.value);
    },
    [edit, regionId, store]
  );
  // Gone with the selection, the field commits; gone with a loaded document, the text was for the one replaced.
  const promptRef = useCallback(
    (_textarea: HTMLTextAreaElement) => () => {
      const typed = pending.current;
      pending.current = null;
      if (typed && typed.loads === store.getSnapshot().loads) {
        typed.commit();
      }
    },
    [store]
  );
  const blurPrompt = useCallback(() => {
    pending.current?.commit();
    pending.current = null;
    setDraft(null);
  }, []);
  const handlePromptKeyDown = useCallback((event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === 'Escape') {
      event.stopPropagation();
      pending.current = null;
      setDraft(null);
      event.currentTarget.blur();
    }
  }, []);
  const edges = { end: region.start + region.duration, start: region.start };
  const targets = useMemo(
    () => ({ end: { edge: 'end', id: region.id }, start: { edge: 'start', id: region.id } }) as const,
    [region.id]
  );

  return (
    <>
      {(['start', 'end'] as const).map((edge) => (
        <Field key={edge} label={t(`widgets.timeline.inspector.${edge}`)}>
          <TimecodeField
            fps={fps}
            label={t(`widgets.timeline.inspector.${edge}`)}
            target={targets[edge]}
            ticks={edges[edge]}
            onCommit={commitEdge}
          />
        </Field>
      ))}
      <Field helpText={t('widgets.timeline.region.promptHint')} label={t('widgets.timeline.region.promptTitle')}>
        <Textarea
          ref={promptRef}
          rows={4}
          value={draft ?? region.prompt}
          onBlur={blurPrompt}
          onChange={changePrompt}
          onKeyDown={handlePromptKeyDown}
        />
      </Field>
    </>
  );
};
